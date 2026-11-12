"""Least-privilege checks of the interface's identity (approval-ui), run inside its container
against the live servers by tests/run_access_tests.sh:

    docker compose --env-file .env -f infra/docker-compose.yml --profile ui run --rm --no-deps -T approval-ui \
        pytest -q tests/test_access_ui.py

Specification (Block M, replacing Block H's): it reads the runs' state the watcher publishes
(interface/state/) and writes, once each, uploads and decision items (interface/uploads/,
interface/decisions/). It reads no upload, no decision, no data, no model, no report; it lists
nothing; it deletes nothing. No MLflow, no cluster, no Docker. Its chat calls Ollama directly.
infra/iam/policies/approval-ui.json implements it. Writes are probed only under the probe
folders (tests/access_probes.py). Skipped elsewhere.
"""
import json
import os
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.access_probes import (
    CORRECTION_PROBE_PREFIX,
    DEPLOYMENT_PROBE_PREFIX,
    MAILBOX_PROBES,
    PROBE_KEY,
    QA_PROBE_PREFIX,
    RUN_RECORD_PROBE_KEY,
    RUN_RECORD_PROBE_PREFIX,
)
from tools.registry import PRODUCTION_KEY
from tools.storage import AlreadyExistsError, put_new

IDENTITY = "approval-ui"
pytestmark = pytest.mark.skipif(os.environ.get("MLOPS_IDENTITY") != IDENTITY,
                                reason="runs inside the interface's container only")

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts", "interface"]
CANDIDATE = CORRECTION_PROBE_PREFIX  # models/candidates/_access-probe/: a candidate's folder


def assert_denied(call, *args, **kwargs):
    with pytest.raises(ClientError) as exc:
        call(*args, **kwargs)
    assert exc.value.response["Error"]["Code"] == "AccessDenied", exc.value.response["Error"]


@pytest.fixture(scope="module")
def s3():
    from tools.storage import s3_client

    return s3_client()


# --- credentials and clients -------------------------------------------------------------------

def test_holds_only_its_own_identity():
    assert os.environ["S3_ACCESS_KEY"] == IDENTITY
    for name in ("RUSTFS_ACCESS_KEY", "RUSTFS_SECRET_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                 "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "KUBE_TOKEN", "KUBE_CA_DATA",
                 "KUBECONFIG", "DISCORD_WEBHOOK_URL", "PIPELINE_STEP", "GRAPH_DB"):
        assert name not in os.environ, f"{name} must not be set in the interface"
    assert shutil.which("kubectl") is None


def test_no_docker_and_no_graph_state():
    # It cannot start a container or read a run's checkpoint: the watcher does both.
    assert shutil.which("docker") is None
    for path in ("/var/run/docker.sock", "/run/docker.sock"):
        assert not os.path.exists(path)
    # /state is an empty folder of the image (the steps' mount point): nothing is mounted on it
    assert not os.path.ismount("/state") and not os.path.exists("/state/graph.sqlite")


# --- the mailbox -----------------------------------------------------------------------------

def test_reads_the_run_state(s3):
    assert s3.get_object(Bucket="interface", Key=MAILBOX_PROBES["state"])["Body"].read()


@pytest.mark.parametrize("probe", ["upload_data", "upload_request", "decision"])
def test_reads_no_upload_and_no_decision(s3, probe):
    # What it wrote, it cannot read back (or read what another person wrote).
    assert_denied(s3.get_object, Bucket="interface", Key=MAILBOX_PROBES[probe])


@pytest.mark.parametrize("prefix", ["uploads/", "decisions/"])
def test_writes_uploads_and_decisions_once(s3, prefix):
    key = f"{prefix}_access-probe/written-by-approval-ui.json"
    try:
        put_new(s3, "interface", key, b'{"probe": "interface"}')
    except AlreadyExistsError:
        pass  # left by an earlier run whose cleanup did not finish: still proves the write once
    with pytest.raises(AlreadyExistsError):
        put_new(s3, "interface", key, b'{"probe": "second write"}')


def test_cannot_write_the_run_state(s3):
    # The state is the watcher's account of the runs: the interface cannot forge it.
    assert_denied(s3.put_object, Bucket="interface", Key="state/_access-probe/written-by-approval-ui.json",
                  Body=b"must be denied")


@pytest.mark.parametrize("prefix", ["", "uploads/", "decisions/", "state/"])
def test_lists_nothing_in_the_mailbox(s3, prefix):
    assert_denied(s3.list_objects_v2, Bucket="interface", Prefix=prefix, MaxKeys=1)


# --- everything else -----------------------------------------------------------------------------

@pytest.mark.parametrize("bucket, key", [
    ("reports", RUN_RECORD_PROBE_KEY),
    ("reports", QA_PROBE_PREFIX + "evaluation.json"),
    ("reports", DEPLOYMENT_PROBE_PREFIX + "report.json"),
    ("reports", PROBE_KEY),
    ("models", CANDIDATE + "metadata.json"),
    ("models", CANDIDATE + "gate_decision.json"),
    ("models", CANDIDATE + "model.skops"),
    ("models", PRODUCTION_KEY),
    ("raw-data", PROBE_KEY),
    ("processed-data", PROBE_KEY),
    ("processed-data", "reference/holdout.parquet"),
    ("mlflow-artifacts", PROBE_KEY),
    ("interface", PROBE_KEY),
])
def test_reads_nothing_else(s3, bucket, key):
    assert_denied(s3.get_object, Bucket=bucket, Key=key)


@pytest.mark.parametrize("bucket, key", [
    ("reports", RUN_RECORD_PROBE_PREFIX + "approval.json"),  # the Block H approval path is gone
    ("reports", RUN_RECORD_PROBE_PREFIX + "run_record.json"),
    ("reports", QA_PROBE_PREFIX + "written-by-approval-ui.json"),
    ("models", CANDIDATE + "approval.json"),
    ("models", CANDIDATE + "metadata.json"),
    ("models", "_access-probe/written-by-approval-ui.txt"),
    ("raw-data", "_access-probe/written-by-approval-ui.txt"),
    ("processed-data", "_access-probe/written-by-approval-ui.txt"),
    ("mlflow-artifacts", "_access-probe/written-by-approval-ui.txt"),
    ("interface", "_access-probe/written-by-approval-ui.txt"),
])
def test_writes_nothing_else(s3, bucket, key):
    assert_denied(s3.put_object, Bucket=bucket, Key=key, Body=b"must be denied")


def test_production_pointer_is_out_of_reach(s3):
    # A conditional write: even if it were wrongly allowed, it could not replace the pointer.
    assert_denied(s3.put_object, Bucket="models", Key=PRODUCTION_KEY, Body=b"x", IfNoneMatch="*")


def test_lists_no_bucket(s3):
    for bucket in BUCKETS:
        assert_denied(s3.list_objects_v2, Bucket=bucket, MaxKeys=1)
    try:
        listed = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    except ClientError as e:
        assert e.response["Error"]["Code"] == "AccessDenied"
        return
    assert listed == set()


@pytest.mark.parametrize("bucket", BUCKETS)
def test_deletes_nothing(s3, bucket):
    assert_denied(s3.delete_object, Bucket=bucket, Key=PROBE_KEY)


def test_no_bucket_administration(s3):
    assert_denied(s3.create_bucket, Bucket="created-by-approval-ui")
    assert_denied(s3.put_bucket_versioning, Bucket="interface", VersioningConfiguration={"Status": "Suspended"})


# --- other services --------------------------------------------------------------------------

def test_mlflow_is_not_reachable():
    # Not on MLflow's network: the name does not even resolve.
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen("http://mlflow:5000/health", timeout=5)


def test_cluster_refuses_it():
    # No token and no client; the API server answers anonymous requests with 401 or 403.
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen("https://kubernetes.docker.internal:6443/apis/apps/v1/namespaces/model-serving/"
                               "deployments", timeout=5, context=context)
    assert exc.value.code in (401, 403)


def test_ollama_reachable_for_the_chat():
    with urllib.request.urlopen(os.environ["OLLAMA_URL"] + "/api/version", timeout=5) as r:
        assert json.load(r)["version"]


@pytest.mark.parametrize("path", ["experiments", "experiments/datasets.yaml", "experiments/manifests",
                                  "experiments/scenarios.md"])
def test_scenario_mapping_not_visible(path):
    assert not (Path("/app") / path).exists()


# --- the page itself ---------------------------------------------------------------------------

RENDER = """
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("/app/approval_ui/app.py", default_timeout=60)
at.run()
assert not at.exception, [e.message for e in at.exception]
assert at.title[0].value == "Runs", at.title[0].value
print(len(at.markdown))
"""


def test_page_renders_from_the_image_with_live_state():
    # As the server runs it: from another directory, with the image's environment only,
    # reading the live state with this identity (no click, so nothing is written).
    res = subprocess.run([sys.executable, "-c", RENDER], cwd="/tmp", capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
