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
import urllib.error
import urllib.request

import pytest
from botocore.exceptions import ClientError

from tests.access_probes import (  # created by run_access_tests.sh, removed afterwards
    CORRECTION_PROBE_PREFIX,
    PROBE_KEY,
    RUN_RECORD_PROBE_KEY,
    RUN_RECORD_PROBE_PREFIX,
)
from tools.run_record import RUNS_PREFIX
from tools.storage import AlreadyExistsError, put_new

STEP = os.environ.get("PIPELINE_STEP")
pytestmark = pytest.mark.skipif(not STEP, reason="runs inside a pipeline step container only")

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts"]
# Bucket permissions per step: r = list + read objects, w = write objects. Absent = nothing.
EXPECTED = {
    "data": {"raw-data": "rw", "processed-data": "rw"},
    "training": {"processed-data": "r"},
    "qa": {"processed-data": "r", "models": "r", "reports": "w"},
    "registry": {"reports": "r", "models": "rw"},
    "release": {"models": "r", "reports": "w"},
    "recorder": {},  # only reports/runs/, write-only: see the run-record tests below
}
# Listing restricted to one prefix (policy condition on s3:prefix). The registry
# reads QA reports by exact key and may list only qa/, never the bucket root or
# runs/: a Deny on runs/ alone would still let "" or "r" reveal run-record keys.
LIST_PREFIX = {("registry", "reports"): "qa/"}
# MLflow access per step. Absent = not on MLflow's network and no MLflow user.
MLFLOW_ACCESS = {"training": "write", "registry": "read"}

MLFLOW_URL = "http://mlflow:5000"
ACCESS_TEST_EXPERIMENT = "access-tests"  # created by mlflow-init, training has EDIT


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
        assert_denied(s3.list_buckets)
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
# (experiments/prepare_datasets.py). Setup writes it; only QA may read it.
REFERENCE_READERS = {"qa"}
HOLDOUT_KEY = "reference/holdout.parquet"


def test_reference_data_readable_only_by_qa(s3):
    if STEP in REFERENCE_READERS:
        try:
            s3.head_object(Bucket="processed-data", Key=HOLDOUT_KEY)
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                pytest.skip("holdout not created yet: run experiments.prepare_datasets")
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


# --- registry corrections ----------------------------------------------------------

def test_only_setup_writes_approval_corrections(s3):
    # A recorded approval is corrected by the operator (setup credentials), never by a
    # pipeline identity: the registry may write models/* except correction keys.
    key = f"{CORRECTION_PROBE_PREFIX}approval_correction.json"
    assert_denied(s3.put_object, Bucket="models", Key=key, Body=b"{}")


# --- blinding ------------------------------------------------------------------

# Which upload is which scenario is experimenter knowledge (experiments/datasets.yaml,
# manifests, scenarios.md). It is kept out of the image, and steps get no mount of it.
SCENARIO_MAPPING = ["experiments/datasets.yaml", "experiments/manifests", "experiments/scenarios.md"]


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
    access = MLFLOW_ACCESS.get(STEP)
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

    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(MLFLOW_URL)
    experiment = client.get_experiment_by_name(ACCESS_TEST_EXPERIMENT)
    assert experiment is not None, "run `docker compose up` so mlflow-init creates it"
    if access == "write":
        run = client.create_run(experiment.experiment_id, run_name=f"access-test-{STEP}")
        client.log_param(run.info.run_id, "step", STEP)
        client.set_terminated(run.info.run_id)
    else:
        with pytest.raises(MlflowException) as exc:
            client.create_run(experiment.experiment_id, run_name=f"access-test-{STEP}")
        assert "PERMISSION_DENIED" in str(exc.value) or "403" in str(exc.value), str(exc.value)


# --- Ollama --------------------------------------------------------------------

def test_ollama_reachable():
    if STEP == "recorder":
        pytest.skip("the recorder never calls the LLM and gets no OLLAMA_URL")
    # Phase 1 decision: pipeline code reaches Ollama from containers only.
    with urllib.request.urlopen(os.environ["OLLAMA_URL"] + "/api/version", timeout=5) as r:
        assert json.load(r)["version"]
