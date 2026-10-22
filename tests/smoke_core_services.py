"""Phase 1 smoke tests for the core services: RustFS, MLflow and Ollama.

Rerunnable. Run from the repository root with the stack up:
    .venv/bin/python tests/smoke_core_services.py

Checks
  1. Dataset upload to the raw-data bucket with its SHA-256 stored as object
     metadata, then read back and hash verified. If the latest version already
     has the same hash the upload is skipped (so reruns don't pile up identical
     versions), unless --force-upload is given.
  2. Dummy MLflow run (one param, one metric, one artifact); the artifact is
     found in the mlflow-artifacts bucket with the expected content.
  3. Ollama reachable from Ubuntu and from inside a Docker container
     (host.docker.internal), with the configured model available.

Exit code 0 only if every check passes.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3
import mlflow
import pandas as pd
from botocore.config import Config
from botocore.exceptions import ClientError
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ["docker", "compose", "--env-file", str(ROOT / ".env"), "-f", str(ROOT / "infra" / "docker-compose.yml")]

DEFAULT_DATASET = Path.home() / "data" / "default of credit card clients.xls"
RAW_BUCKET = "raw-data"
DATASET_KEY = "uci-credit-default/default_of_credit_card_clients.xls"
EXPECTED_SHAPE = (30000, 25)  # UCI Default of Credit Card Clients, header on row 2
ARTIFACT_BUCKET = "mlflow-artifacts"
CONTAINER_OLLAMA_URL = "http://host.docker.internal:11434"


def load_env(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["RUSTFS_ACCESS_KEY"],
        aws_secret_access_key=os.environ["RUSTFS_SECRET_KEY"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(s3={"addressing_style": "path"}),
    )


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_dataset_roundtrip(s3, dataset: Path, force_upload: bool) -> str:
    local_hash = sha256_file(dataset)

    try:
        head = s3.head_object(Bucket=RAW_BUCKET, Key=DATASET_KEY)
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
            raise
        head = None

    if head and head["Metadata"].get("sha256") == local_hash and not force_upload:
        upload = f"same hash already stored as version {head.get('VersionId')}, upload skipped"
    else:
        with dataset.open("rb") as f:
            resp = s3.put_object(
                Bucket=RAW_BUCKET,
                Key=DATASET_KEY,
                Body=f,
                ContentType="application/vnd.ms-excel",
                Metadata={"sha256": local_hash, "source-filename": dataset.name},
            )
        upload = f"uploaded as version {resp.get('VersionId')}"

    obj = s3.get_object(Bucket=RAW_BUCKET, Key=DATASET_KEY)
    body = obj["Body"].read()
    remote_hash = hashlib.sha256(body).hexdigest()
    stored_hash = obj["Metadata"].get("sha256")
    assert stored_hash == local_hash, f"metadata sha256 {stored_hash} != local {local_hash}"
    assert remote_hash == local_hash, f"downloaded sha256 {remote_hash} != local {local_hash}"
    assert obj.get("VersionId") not in (None, "null"), "no VersionId: versioning not active on raw-data"

    df = pd.read_excel(io.BytesIO(body), header=1, engine="xlrd")
    assert df.shape == EXPECTED_SHAPE, f"unexpected shape {df.shape}, expected {EXPECTED_SHAPE}"

    return f"{upload}; sha256 {local_hash[:16]}... verified (metadata + download); pandas shape {df.shape}"


def artifact_location(artifact_uri: str, filename: str) -> tuple[str, str]:
    """Map a run's artifact URI to (bucket, key) in RustFS."""
    parsed = urlparse(artifact_uri)
    if parsed.scheme == "mlflow-artifacts":  # proxied: relative to --artifacts-destination
        return ARTIFACT_BUCKET, f"{parsed.path.lstrip('/')}/{filename}"
    if parsed.scheme == "s3":
        return parsed.netloc, f"{parsed.path.lstrip('/')}/{filename}"
    raise AssertionError(f"unexpected artifact URI scheme: {artifact_uri}")


def check_mlflow_run(s3) -> str:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("smoke-tests")
    content = f"phase 1 smoke test {datetime.now(timezone.utc).isoformat()}\n"

    with tempfile.TemporaryDirectory() as tmp:
        artifact = Path(tmp) / "smoke_artifact.txt"
        artifact.write_text(content)
        with mlflow.start_run(run_name="phase1-smoke") as run:
            mlflow.log_param("smoke_param", "hello")
            mlflow.log_metric("smoke_metric", 0.42)
            mlflow.log_artifact(str(artifact))

    stored = MlflowClient().get_run(run.info.run_id)
    assert stored.data.params.get("smoke_param") == "hello", stored.data.params
    assert stored.data.metrics.get("smoke_metric") == 0.42, stored.data.metrics

    bucket, key = artifact_location(stored.info.artifact_uri, "smoke_artifact.txt")
    in_bucket = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()
    assert in_bucket == content, "artifact content in bucket differs from what was logged"

    return f"run {run.info.run_id[:8]} logged; artifact found at s3://{bucket}/{key}"


def ollama_info(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/api/version", timeout=5) as r:
        version = json.load(r)["version"]
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as r:
        models = [m["name"] for m in json.load(r)["models"]]
    return {"version": version, "models": models}


def check_ollama_from_ubuntu() -> str:
    url, model = os.environ["OLLAMA_URL"], os.environ["OLLAMA_MODEL"]
    try:
        info = ollama_info(url)
    except OSError as e:
        raise AssertionError(
            f"{url} unreachable ({e}). Ollama on Windows listens on 127.0.0.1 only and "
            "WSL uses NAT networking; a Windows-side change is needed (see README, 'Ollama from WSL')."
        ) from e
    assert model in info["models"], f"model {model} not found, available: {info['models']}"
    return f"{url}: Ollama {info['version']}, {model} available"


def check_ollama_from_container() -> str:
    """Run the same probe inside the running mlflow container (Python, no curl needed)."""
    model = os.environ["OLLAMA_MODEL"]
    probe = (
        "import json, urllib.request as u; b=%r; "
        "v=json.load(u.urlopen(b+'/api/version', timeout=5))['version']; "
        "m=[x['name'] for x in json.load(u.urlopen(b+'/api/tags', timeout=5))['models']]; "
        "print(json.dumps({'version': v, 'models': m}))"
    ) % CONTAINER_OLLAMA_URL
    result = subprocess.run(
        COMPOSE + ["exec", "-T", "mlflow", "python", "-c", probe],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, f"probe failed in container: {result.stderr.strip()[-300:]}"
    info = json.loads(result.stdout.strip().splitlines()[-1])
    assert model in info["models"], f"model {model} not found, available: {info['models']}"
    return f"{CONTAINER_OLLAMA_URL} (from mlflow container): Ollama {info['version']}, {model} available"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--force-upload", action="store_true", help="upload a new version even if unchanged")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    s3 = s3_client()

    checks = [
        ("dataset -> raw-data, SHA-256 round trip", lambda: check_dataset_roundtrip(s3, args.dataset, args.force_upload)),
        ("MLflow run, artifact in RustFS", lambda: check_mlflow_run(s3)),
        ("Ollama reachable from Ubuntu", check_ollama_from_ubuntu),
        ("Ollama reachable from a container", check_ollama_from_container),
    ]

    failures = 0
    for name, check in checks:
        try:
            detail = check()
            print(f"PASS  {name}\n      {detail}")
        except Exception as e:  # report every check, don't stop at the first failure
            failures += 1
            print(f"FAIL  {name}\n      {type(e).__name__}: {e}")

    print(f"\n{len(checks) - failures}/{len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
