"""Least-privilege checks of the approval interface's identity (approval-ui), run inside
its container against the live servers by tests/run_access_tests.sh:

    docker compose --env-file .env -f infra/docker-compose.yml --profile ui run --rm --no-deps -T approval-ui \
        pytest -q tests/test_access_ui.py

Specification (Block H): it reads what it displays (run records, QA reports, deployment
reports, registry facts; never a model file or any data) and writes nothing except the
approval path (the two approval.json files and models/production.json, as
tools/approval.py does). No MLflow, no cluster, no delete. infra/iam/policies/approval-ui.json
implements it. Writes are probed only under the probe folders (tests/access_probes.py),
and production.json only with a conditional write that cannot succeed. Skipped elsewhere.
"""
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
    PROBE_KEY,
    QA_PROBE_PREFIX,
    RUN_RECORD_PROBE_KEY,
    RUN_RECORD_PROBE_PREFIX,
)
from tools.registry import PRODUCTION_KEY
from tools.storage import AlreadyExistsError, put_new

IDENTITY = "approval-ui"
pytestmark = pytest.mark.skipif(os.environ.get("MLOPS_IDENTITY") != IDENTITY,
                                reason="runs inside the approval interface's container only")

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts"]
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
                 "KUBECONFIG", "DISCORD_WEBHOOK_URL", "PIPELINE_STEP"):
        assert name not in os.environ, f"{name} must not be set in the approval interface"
    assert shutil.which("kubectl") is None


# --- reads -----------------------------------------------------------------------------------

@pytest.mark.parametrize("bucket, key", [
    ("reports", RUN_RECORD_PROBE_KEY),
    ("reports", QA_PROBE_PREFIX + "evaluation.json"),
    ("reports", DEPLOYMENT_PROBE_PREFIX + "report.json"),
    ("models", CANDIDATE + "metadata.json"),
    ("models", CANDIDATE + "gate_decision.json"),
])
def test_reads_what_it_shows(s3, bucket, key):
    assert s3.get_object(Bucket=bucket, Key=key)["Body"].read()


def test_reads_the_production_pointer(s3):
    try:
        s3.head_object(Bucket="models", Key=PRODUCTION_KEY)
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            pytest.skip("no production model yet")
        raise


@pytest.mark.parametrize("bucket, key", [
    ("models", CANDIDATE + "model.skops"),  # never a model file
    ("reports", PROBE_KEY),  # outside runs/, qa/ and deployments/
    ("raw-data", PROBE_KEY),
    ("processed-data", PROBE_KEY),
    ("processed-data", "reference/holdout.parquet"),
    ("mlflow-artifacts", PROBE_KEY),
])
def test_reads_nothing_else(s3, bucket, key):
    assert_denied(s3.get_object, Bucket=bucket, Key=key)


def test_lists_only_reports_and_the_registry(s3):
    for bucket in ("reports", "models"):
        s3.list_objects_v2(Bucket=bucket, MaxKeys=1)
    for bucket in ("raw-data", "processed-data", "mlflow-artifacts"):
        assert_denied(s3.list_objects_v2, Bucket=bucket, MaxKeys=1)
    assert {b["Name"] for b in s3.list_buckets()["Buckets"]} == {"reports", "models"}


# --- writes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("bucket, key", [
    ("reports", RUN_RECORD_PROBE_PREFIX + "approval.json"),
    ("models", CANDIDATE + "approval.json"),
])
def test_writes_the_approval_records_once(s3, bucket, key):
    try:
        put_new(s3, bucket, key, b'{"probe": "approval interface"}')
    except AlreadyExistsError:
        pass  # left by an earlier run whose cleanup did not finish: still proves the write once
    with pytest.raises(AlreadyExistsError):
        put_new(s3, bucket, key, b'{"probe": "second write"}')


def test_may_move_the_production_pointer(s3):
    # Proven without moving it: the server checks the permission first (a denied key gets
    # AccessDenied even with the same precondition), and the pointer exists, so the
    # write-once condition refuses the write.
    assert_denied(s3.put_object, Bucket="models", Key=CANDIDATE + "metadata.json", Body=b"x", IfNoneMatch="*")
    try:
        s3.head_object(Bucket="models", Key=PRODUCTION_KEY)
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            pytest.skip("no production model yet: a conditional write would create it")
        raise
    with pytest.raises(AlreadyExistsError):
        put_new(s3, "models", PRODUCTION_KEY, b'{"probe": "must not be written"}')


@pytest.mark.parametrize("bucket, key", [
    ("reports", RUN_RECORD_PROBE_PREFIX + "run_record.json"),  # run records: the recorder only
    ("reports", RUN_RECORD_PROBE_PREFIX + "approval_correction.json"),
    ("reports", QA_PROBE_PREFIX + "written-by-approval-ui.json"),
    ("reports", DEPLOYMENT_PROBE_PREFIX + "written-by-approval-ui.json"),
    ("reports", "_access-probe/written-by-approval-ui.txt"),
    ("models", CANDIDATE + "metadata.json"),
    ("models", CANDIDATE + "gate_decision.json"),
    ("models", CANDIDATE + "model.skops"),
    ("models", CANDIDATE + "approval_correction.json"),  # corrections: setup only
    ("models", "_access-probe/written-by-approval-ui.txt"),
    ("raw-data", "_access-probe/written-by-approval-ui.txt"),
    ("processed-data", "_access-probe/written-by-approval-ui.txt"),
    ("mlflow-artifacts", "_access-probe/written-by-approval-ui.txt"),
])
def test_writes_nothing_else(s3, bucket, key):
    assert_denied(s3.put_object, Bucket=bucket, Key=key, Body=b"must be denied")


@pytest.mark.parametrize("bucket", BUCKETS)
def test_deletes_nothing(s3, bucket):
    assert_denied(s3.delete_object, Bucket=bucket, Key=PROBE_KEY)


def test_no_bucket_administration(s3):
    assert_denied(s3.create_bucket, Bucket="created-by-approval-ui")
    assert_denied(s3.put_bucket_versioning, Bucket="models", VersioningConfiguration={"Status": "Enabled"})


# --- other services --------------------------------------------------------------------------

def test_mlflow_is_not_reachable():
    # Not on MLflow's network: the name does not even resolve. Links to MLflow open in the
    # viewer's browser, with the viewer's own login.
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen("http://mlflow:5000/health", timeout=5)


def test_cluster_refuses_it():
    # No token and no client; the API server answers anonymous requests with 401 or 403.
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen("https://kubernetes.docker.internal:6443/apis/apps/v1/namespaces/credit-serving/"
                               "deployments", timeout=5, context=context)
    assert exc.value.code in (401, 403)


@pytest.mark.parametrize("path", ["experiments/datasets.yaml", "experiments/manifests", "experiments/scenarios.md"])
def test_scenario_mapping_not_visible(path):
    assert not (Path("/app") / path).exists()


# --- the page itself ---------------------------------------------------------------------------

RENDER = """
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("/app/approval_ui/app.py", default_timeout=60)
at.run()
assert not at.exception, [e.message for e in at.exception]
assert "approval desk" in at.title[0].value
print(len(at.dataframe))
"""


def test_page_renders_from_the_image_with_live_records():
    # As the server runs it: from another directory, with the image's environment only,
    # reading the live records with this identity (no click, so nothing is written).
    res = subprocess.run([sys.executable, "-c", RENDER], cwd="/tmp", capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
