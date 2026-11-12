"""Least-privilege checks, run inside each pipeline step container.

Each container holds only its own credentials, so this proves what that step
can and cannot do against the live RustFS and MLflow servers:

    docker compose --env-file .env -f infra/docker-compose.yml run --rm <step> pytest tests/test_access.py

tests/run_access_tests.sh runs it for every step, and for the recorder (the
write-only identity that stores run records; not a step, same harness). EXPECTED
below is the specification (Phase 2 brief, plus the approved registry step and
recorder); the policies in infra/iam/policies/ and the MLflow grants in
infra/scripts/init_mlflow_users.py implement it. Skipped outside those containers.
"""
import base64
import json
import os
import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.access_probes import (  # created by run_access_tests.sh, removed afterwards
    CORRECTION_PROBE_PREFIX,
    MAILBOX_PROBES,
    PROBE_KEY,
    RUN_RECORD_PROBE_KEY,
    RUN_RECORD_PROBE_PREFIX,
)
from tools.run_record import RUNS_PREFIX
from tools.storage import AlreadyExistsError, put_new

STEP = os.environ.get("PIPELINE_STEP")
pytestmark = pytest.mark.skipif(not STEP, reason="runs inside a pipeline step container only")

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts", "interface"]
# Bucket permissions per step: r = list + read objects, w = write objects. Absent = nothing.
# The interface bucket is open to nobody as a whole: see the mailbox tests below.
EXPECTED = {
    "data": {"raw-data": "rw", "processed-data": "rw"},
    "training": {"processed-data": "r"},
    "qa": {"processed-data": "r", "models": "r", "reports": "w"},
    "registry": {"reports": "r", "models": "rw"},
    "release": {"models": "r", "reports": "w"},
    "recorder": {},  # only reports/runs/, write-only: see the run-record tests below
    "relay": {},     # only the interface's mailbox, by prefix: see the mailbox tests below
}
# Listing restricted to one prefix (policy condition on s3:prefix). The registry
# reads QA reports by exact key and may list only qa/, never the bucket root or
# runs/: a Deny on runs/ alone would still let "" or "r" reveal run-record keys.
LIST_PREFIX = {("registry", "reports"): "qa/"}
# MLflow grants per identity and experiment (infra/scripts/init_mlflow_users.py). The server's
# default permission is NO_PERMISSIONS (infra/mlflow/basic_auth.ini): an experiment absent here is
# closed to that identity, reading included. An identity absent here is not on MLflow's network.
MLFLOW_GRANTS = {
    "training": {"access-tests": "EDIT", "credit-default": "EDIT", "agentic-pipeline": "EDIT"},
    "registry": {"access-tests": "READ", "credit-default": "READ", "agentic-pipeline": "READ"},
    "recorder": {"pipeline-audit": "EDIT"},
}
MLFLOW_EXPERIMENTS = ["Default", "smoke-tests", "access-tests", "credit-default", "agentic-pipeline", "pipeline-audit"]
# Where an EDIT grant is proven by creating a run (tagged access_test); credit-default keeps the
# old direction's runs, so there an EDIT grant is checked by reading only.
WRITE_PROBES = {"access-tests", "agentic-pipeline", "pipeline-audit"}
GRAPH_STEPS = {"data", "training", "qa", "registry", "release"}  # mount the graph-state volume

MLFLOW_URL = "http://mlflow:5000"


def mode(bucket: str) -> str:
    return EXPECTED[STEP].get(bucket, "")


def assert_denied(call, *args, **kwargs):
    with pytest.raises(ClientError) as exc:
        call(*args, **kwargs)
    assert exc.value.response["Error"]["Code"] == "AccessDenied", exc.value.response["Error"]


@pytest.fixture(scope="module")
def s3():
    from tools.storage import s3_client

    return s3_client()


# --- credentials ---------------------------------------------------------------

def test_step_holds_only_its_own_storage_identity():
    assert os.environ["S3_ACCESS_KEY"] == f"pipeline-{STEP}"
    # No root or MLflow-server keys, and nothing a library could pick up implicitly.
    for name in ("RUSTFS_ACCESS_KEY", "RUSTFS_SECRET_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert name not in os.environ, f"{name} must not be set in the {STEP} container"


# --- buckets -------------------------------------------------------------------

@pytest.mark.parametrize("bucket", BUCKETS)
def test_read(s3, bucket):
    if "r" in mode(bucket):
        assert s3.get_object(Bucket=bucket, Key=PROBE_KEY)["Body"].read()
        allowed = LIST_PREFIX.get((STEP, bucket))
        if allowed is None:
            s3.list_objects_v2(Bucket=bucket, MaxKeys=1)
        else:
            s3.list_objects_v2(Bucket=bucket, Prefix=allowed, MaxKeys=1)
            assert_denied(s3.list_objects_v2, Bucket=bucket, MaxKeys=1)
    else:
        assert_denied(s3.get_object, Bucket=bucket, Key=PROBE_KEY)
        assert_denied(s3.list_objects_v2, Bucket=bucket, MaxKeys=1)


@pytest.mark.parametrize("bucket", BUCKETS)
def test_write(s3, bucket):
    # Fixed key per step: reruns overwrite it instead of creating new objects.
    key = f"_access-probe/written-by-{STEP}.txt"
    if "w" in mode(bucket):
        s3.put_object(Bucket=bucket, Key=key, Body=f"written by {STEP}\n".encode())
    else:
        assert_denied(s3.put_object, Bucket=bucket, Key=key, Body=b"must be denied")


def test_write_once_is_enforced_by_the_server(s3):
    # Conditional writes (If-None-Match): a second write to the same key is refused
    # even for an identity that cannot read the key (the recorder, qa, release).
    # Run records, registry facts and corrections rely on it.
    if STEP == "recorder":
        key, bucket = f"{RUN_RECORD_PROBE_PREFIX}write-once.json", "reports"
    elif STEP == "relay":
        key, bucket = "state/_access-probe/write-once-relay.json", "interface"
    else:
        writable = [b for b in BUCKETS if "w" in mode(b)]
        if not writable:
            pytest.skip(f"{STEP} writes no bucket")
        key, bucket = f"_access-probe/write-once-{STEP}.txt", writable[0]
    put_new(s3, bucket, key, b"first")
    with pytest.raises(AlreadyExistsError):
        put_new(s3, bucket, key, b"second")


@pytest.mark.parametrize("bucket", BUCKETS)
def test_no_delete_anywhere(s3, bucket):
    # Writers append, they never delete: the history of versioned buckets stays intact.
    assert_denied(s3.delete_object, Bucket=bucket, Key=PROBE_KEY)


def test_bucket_listing_shows_only_readable_buckets(s3):
    # RustFS (like MinIO) filters ListBuckets to the buckets the identity may list
    # without a condition, instead of denying it: no other bucket name is disclosed
    # (registry: reports, listable only under qa/, is not shown). An identity that
    # may list no bucket at all (the recorder) is denied outright.
    expected = {b for b in BUCKETS if "r" in mode(b) and (STEP, b) not in LIST_PREFIX}
    if not expected:
        try:  # the relay may list two prefixes of one bucket: RustFS may answer with no bucket
            listed = {b["Name"] for b in s3.list_buckets()["Buckets"]}
        except ClientError as e:
            assert e.response["Error"]["Code"] == "AccessDenied"
            return
        assert listed == set()
        return
    listed = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    assert listed == expected


def test_no_bucket_administration(s3):
    assert_denied(s3.create_bucket, Bucket=f"created-by-{STEP}")
    # Status=Enabled keeps this harmless even if it were wrongly allowed.
    assert_denied(
        s3.put_bucket_versioning,
        Bucket="processed-data",
        VersioningConfiguration={"Status": "Enabled"},
    )


# --- study reference data --------------------------------------------------------

# processed-data/reference/ holds the canonical table and the fixed holdout
# (written by experiments/prepare_datasets.py, kept at tag classic-final). Only QA may read it.
REFERENCE_READERS = {"qa"}
HOLDOUT_KEY = "reference/holdout.parquet"


def test_reference_data_readable_only_by_qa(s3):
    if STEP in REFERENCE_READERS:
        try:
            s3.head_object(Bucket="processed-data", Key=HOLDOUT_KEY)
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                pytest.skip("no holdout in this store (written by the Block B setup script, tag classic-final)")
            raise
        assert s3.get_object(Bucket="processed-data", Key=HOLDOUT_KEY, Range="bytes=0-3")["Body"].read() == b"PAR1"
    else:
        assert_denied(s3.get_object, Bucket="processed-data", Key=HOLDOUT_KEY)


def test_nobody_writes_reference_data(s3):
    # A wrongly allowed write would land on this throwaway key, never on the holdout.
    assert_denied(s3.put_object, Bucket="processed-data", Key=f"reference/denied-write-{STEP}.txt", Body=b"x")


# --- run records ---------------------------------------------------------------

# reports/runs/ holds the run records (tools/run_record.py). Only the recorder writes
# there, and no identity can read or list it, the recorder included: no step (and no
# agent running in a step, later) can see or alter the full record of a run. Every
# step policy carries an explicit Deny on the prefix, so a broader grant elsewhere
# (qa and release write reports/*, registry reads it) cannot reopen it.
RUN_RECORD_WRITERS = {"recorder"}


def test_run_records_cannot_be_read(s3):
    assert_denied(s3.get_object, Bucket="reports", Key=RUN_RECORD_PROBE_KEY)


@pytest.mark.parametrize("prefix", ["", "r", RUNS_PREFIX, RUN_RECORD_PROBE_PREFIX])
def test_run_records_cannot_be_listed(s3, prefix):
    assert_denied(s3.list_objects_v2, Bucket="reports", Prefix=prefix)
    assert_denied(s3.list_object_versions, Bucket="reports", Prefix=prefix)


def test_run_records_written_only_by_recorder(s3):
    key = f"{RUN_RECORD_PROBE_PREFIX}written-by-{STEP}.json"
    if STEP in RUN_RECORD_WRITERS:
        s3.put_object(Bucket="reports", Key=key, Body=b"{}")
    else:
        assert_denied(s3.put_object, Bucket="reports", Key=key, Body=b"must be denied")


# --- the interface's mailbox (Block M, tools/mailbox.py) ---------------------------------------

# Who may read which mailbox object: the relay reads upload requests, decision items and run
# states (it publishes the states); the data step reads only the uploaded file (it ingests it).
# approval-ui (tests/test_access_ui.py) reads states and writes uploads and decisions.
MAILBOX_READS = {"relay": {"upload_request", "decision", "state"}, "data": {"upload_data"}}
MAILBOX_LISTS = {"relay": ["uploads/", "decisions/"]}


@pytest.mark.parametrize("probe", sorted(MAILBOX_PROBES))
def test_mailbox_reads(s3, probe):
    if probe in MAILBOX_READS.get(STEP, set()):
        assert s3.get_object(Bucket="interface", Key=MAILBOX_PROBES[probe])["Body"].read()
    else:
        assert_denied(s3.get_object, Bucket="interface", Key=MAILBOX_PROBES[probe])


@pytest.mark.parametrize("prefix", ["uploads/", "decisions/", "state/", ""])
def test_mailbox_listing(s3, prefix):
    if prefix in MAILBOX_LISTS.get(STEP, []):
        s3.list_objects_v2(Bucket="interface", Prefix=prefix, MaxKeys=1)
    else:
        assert_denied(s3.list_objects_v2, Bucket="interface", Prefix=prefix, MaxKeys=1)


@pytest.mark.parametrize("prefix", ["uploads/", "decisions/", "state/"])
def test_mailbox_writes(s3, prefix):
    # Only the relay writes, and only run states: no identity of the pipeline can forge an
    # upload or a person's decision.
    key = f"{prefix}_access-probe/written-by-{STEP}.json"
    if STEP == "relay" and prefix == "state/":
        s3.put_object(Bucket="interface", Key=key, Body=b"{}")
    else:
        assert_denied(s3.put_object, Bucket="interface", Key=key, Body=b"must be denied")


# --- registry corrections ----------------------------------------------------------

def test_only_setup_writes_approval_corrections(s3):
    # A recorded approval is corrected by the operator (setup credentials), never by a
    # pipeline identity: the registry may write models/* except correction keys.
    key = f"{CORRECTION_PROBE_PREFIX}approval_correction.json"
    assert_denied(s3.put_object, Bucket="models", Key=key, Body=b"{}")


# --- blinding ------------------------------------------------------------------

# Which upload is which scenario is experimenter knowledge (experiments/datasets.yaml,
# manifests, scenarios.md). experiments/ is kept out of the image, and steps get no mount of it.
SCENARIO_MAPPING = ["experiments", "experiments/datasets.yaml", "experiments/manifests", "experiments/scenarios.md"]


@pytest.mark.parametrize("path", SCENARIO_MAPPING)
def test_scenario_mapping_not_in_step_container(path):
    from pathlib import Path

    assert not (Path("/app") / path).exists(), f"{path} is visible in the {STEP} container"


# --- MLflow --------------------------------------------------------------------

def mlflow_get(path: str, auth: tuple[str, str] | None = None) -> int:
    req = urllib.request.Request(MLFLOW_URL + path)
    if auth:
        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
        req.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_mlflow_access():
    access = MLFLOW_GRANTS.get(STEP)
    if access is None:
        assert "MLFLOW_TRACKING_PASSWORD" not in os.environ
        # Not attached to MLflow's network: the name does not even resolve.
        with pytest.raises(urllib.error.URLError):
            mlflow_get("/health")
        return

    assert os.environ["MLFLOW_TRACKING_USERNAME"] == STEP
    assert mlflow_get("/api/2.0/mlflow/experiments/search?max_results=1") == 401  # no credentials
    creds = (os.environ["MLFLOW_TRACKING_USERNAME"], os.environ["MLFLOW_TRACKING_PASSWORD"])
    assert mlflow_get("/api/2.0/mlflow/experiments/search?max_results=1", creds) == 200


def denied(exc) -> bool:
    return "PERMISSION_DENIED" in str(exc) or "403" in str(exc)


@pytest.mark.parametrize("experiment", MLFLOW_EXPERIMENTS)
def test_mlflow_experiment_grants(experiment):
    """Each identity reads only the experiments granted to it, and writes only where it holds
    EDIT; with no grant, even the experiment's existence is hidden."""
    if STEP not in MLFLOW_GRANTS:
        pytest.skip("no MLflow user")
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(MLFLOW_URL)
    grant = MLFLOW_GRANTS[STEP].get(experiment)
    if grant is None:
        with pytest.raises(MlflowException) as exc:
            client.get_experiment_by_name(experiment)
        assert denied(exc.value), str(exc.value)
        return
    found = client.get_experiment_by_name(experiment)
    assert found is not None, "run `docker compose up` so mlflow-init creates it"
    if grant == "EDIT":
        if experiment in WRITE_PROBES:
            run = client.create_run(found.experiment_id, run_name=f"access-test-{STEP}", tags={"access_test": "1"})
            client.set_terminated(run.info.run_id)
    else:
        with pytest.raises(MlflowException) as exc:
            client.create_run(found.experiment_id, run_name=f"access-test-{STEP}")
        assert denied(exc.value), str(exc.value)


def test_graph_state_volume():
    """The paused runs' checkpoints (/state, pipeline/flow.py): a volume the five steps
    share and may write, which the recorder never sees."""
    if STEP in GRAPH_STEPS:
        assert os.path.ismount("/state") and os.environ["GRAPH_DB"] == "/state/graph.sqlite"
        probe = f"/state/.access-probe-{STEP}"
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
    else:
        assert not os.path.ismount("/state") and "GRAPH_DB" not in os.environ


# --- Ollama --------------------------------------------------------------------

def test_ollama_reachable():
    if STEP in ("recorder", "relay"):
        assert "OLLAMA_URL" not in os.environ
        pytest.skip(f"the {STEP} never calls the LLM and gets no OLLAMA_URL")
    # Phase 1 decision: pipeline code reaches Ollama from containers only.
    with urllib.request.urlopen(os.environ["OLLAMA_URL"] + "/api/version", timeout=5) as r:
        assert json.load(r)["version"]


# --- Kubernetes ----------------------------------------------------------------

# Only release may change the cluster (Block F). It alone holds a credential (a token of
# the release ServiceAccount, written to .env by infra/k8s/setup_cluster.py) and a
# cluster client (kubectl, in the release image only). The API server is reachable
# from every container; without that token every request is refused.
CLUSTER_STEPS = {"release"}
KUBE_API = "https://kubernetes.docker.internal:6443"
SERVING_NAMESPACE = "model-serving"
KUBE_VARS = ("KUBE_API_SERVER", "KUBE_CA_DATA", "KUBE_TOKEN")


def test_cluster_credentials_and_client_only_in_release():
    if STEP in CLUSTER_STEPS:
        assert all(os.environ.get(k) for k in KUBE_VARS), "empty: run python3 infra/k8s/setup_cluster.py"
        assert shutil.which("kubectl"), "the release image must contain kubectl"
    else:
        assert not any(k in os.environ for k in KUBE_VARS + ("KUBECONFIG",))
        assert shutil.which("kubectl") is None, f"kubectl is installed in the {STEP} image"
        assert not (Path.home() / ".kube").exists()


@pytest.mark.parametrize("path", [
    f"/apis/apps/v1/namespaces/{SERVING_NAMESPACE}/deployments",
    f"/api/v1/namespaces/{SERVING_NAMESPACE}/pods",
    "/api/v1/namespaces/kube-system/secrets",
    "/api/v1/nodes",
])
def test_cluster_refuses_requests_without_a_token(path):
    # What any step could try: the API server answers, but an anonymous request is refused.
    # No CA outside release, and only the status code matters here, so the certificate
    # is not verified.
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(KUBE_API + path, context=context, timeout=5)
    assert exc.value.code in (401, 403)


def kubectl_as_release(*args: str) -> subprocess.CompletedProcess:
    from tools.release import KubectlCluster

    cluster = KubectlCluster(SERVING_NAMESPACE)
    return subprocess.run(["kubectl", "--kubeconfig", cluster.kubeconfig, *args], capture_output=True, text=True,
                          timeout=30)


# What the release Role grants (infra/k8s/release-rbac.yaml), and what it must not, as
# `kubectl auth can-i` arguments. Subresources go through --subresource: "pods/exec" would
# be read as TYPE/NAME, i.e. a pod named "exec".
RELEASE_ALLOWED = [
    *[f"{verb} deployments/{name}" for verb in ("get", "patch") for n in (1, 2, 3)
      for name in (f"model-api-{n}", f"model-api-{n}-canary")],
    "create deployments", "get replicasets", "list replicasets", "get pods", "list pods",
    "get pods --subresource=proxy", "create pods --subresource=proxy",
    "get services --subresource=proxy", "create services --subresource=proxy",
]
RELEASE_DENIED = [
    "delete deployments/model-api-1", "deletecollection deployments", "list deployments", "watch deployments",
    "get deployments/other", "patch deployments/other", "patch deployments/model-api-1 --subresource=scale",
    "delete replicasets", "delete pods", "create pods", "create pods --subresource=exec",
    "create pods --subresource=attach", "create pods --subresource=portforward", "get pods --subresource=log",
    "get secrets", "list secrets", "create services", *[f"{verb} services/model-api-{n}" for verb in ("patch", "delete") for n in (1, 2, 3)],
    "create configmaps", "create roles", "create rolebindings", "patch roles/release",
    "patch resourcequotas/serving-quota", "create serviceaccounts --subresource=token", "patch namespaces",
]
OTHER_NAMESPACES = ["list pods -n default", "create deployments -n default", "get secrets -n kube-system",
                    "list deployments -n kube-system"]
CLUSTER_SCOPED = ["list nodes", "list namespaces", "create namespaces", "create clusterrolebindings",
                  "list persistentvolumes"]

release_only = pytest.mark.skipif(STEP not in CLUSTER_STEPS, reason="the release identity only")


def release_token_namespace() -> str | None:
    """The namespace written inside the release token (its payload, read here, never printed)."""
    payload = os.environ.get("KUBE_TOKEN", "").split(".")
    if len(payload) != 3:
        return None
    claims = json.loads(base64.urlsafe_b64decode(payload[1] + "=" * (-len(payload[1]) % 4)))
    return claims.get("kubernetes.io/serviceaccount/namespace")


# The code names a namespace the operator creates (infra/k8s/setup_cluster.py). Until the operator has
# run that, .env holds the old namespace's token and these questions have no meaning. The condition
# is the token itself, so after the setup every one of them runs and none can be skipped by accident.
release_in_namespace = pytest.mark.skipif(
    STEP in CLUSTER_STEPS and release_token_namespace() != SERVING_NAMESPACE,
    reason=f"the release token is not for {SERVING_NAMESPACE} yet: run python3 infra/k8s/setup_cluster.py")


def can_i(question: str) -> str:
    args = question.split()
    scope = [] if "-n" in args else ["-n", SERVING_NAMESPACE]
    return kubectl_as_release("auth", "can-i", *args, *scope).stdout.strip()


@release_only
@release_in_namespace
def test_release_token_is_the_release_service_account():
    res = kubectl_as_release("auth", "whoami", "-o", "jsonpath={.status.userInfo.username}")
    assert res.returncode == 0, res.stderr
    assert res.stdout == f"system:serviceaccount:{SERVING_NAMESPACE}:release"


@release_only
@release_in_namespace
@pytest.mark.parametrize("question", RELEASE_ALLOWED)
def test_release_role_allows(question):
    assert can_i(question) == "yes", f"release cannot: {question}"


@release_only
@release_in_namespace
@pytest.mark.parametrize("question", RELEASE_DENIED + OTHER_NAMESPACES + CLUSTER_SCOPED)
def test_release_role_denies(question):
    assert can_i(question) == "no", f"release may: {question}"


@release_only
@release_in_namespace
def test_release_real_requests_follow_the_role():
    # Allowed: read its own Deployment by name. Refused: another namespace, and listing
    # Deployments (it may read only the two serving Deployments, by name).
    res = kubectl_as_release("get", "deployment", "model-api-1", "-n", SERVING_NAMESPACE, "--ignore-not-found")
    assert res.returncode == 0, res.stderr
    for args in (("get", "pods", "-n", "kube-system"), ("get", "deployments", "-n", SERVING_NAMESPACE)):
        res = kubectl_as_release(*args)
        assert res.returncode != 0 and "Forbidden" in res.stderr, args
