"""Object storage (RustFS) access for pipeline steps.

Each step container receives only its own RustFS credentials, as S3_ACCESS_KEY
and S3_SECRET_KEY (see infra/docker-compose.yml). Custom names instead of
AWS_ACCESS_KEY_ID keep other libraries (e.g. MLflow) from picking them up
implicitly; artifacts go through MLflow over HTTP, never with these keys.

All pipeline code lists buckets through iter_objects / iter_object_versions,
never with the raw boto3 listing calls (enforced by tests/test_storage.py), so
access-test probe objects can never be mistaken for data.

Versioning: every stored dataset or model carries its SHA-256 as object
metadata (put_versioned) and is checked against it on read (get_verified).
put_json / get_json do the same for JSON documents (metadata, reports).

Write-once: put_new stores an object only if its key is free. The server checks
(If-None-Match: *, supported by RustFS 1.0.3, tested), so the check holds even for
a write-only identity and cannot race with another writer.
"""
import hashlib
import json
import os

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

# Written only while tests/run_access_tests.sh runs, removed right after.
PROBE_PREFIX = "_access-probe/"

_MISSING_OR_UNREADABLE = {"404", "NoSuchKey", "NotFound", "403", "AccessDenied", "Forbidden"}


class IntegrityError(Exception):
    """A stored object does not match its recorded SHA-256 (or has none)."""


class AlreadyExistsError(Exception):
    """A write-once object already exists: the server refused the conditional write."""


def s3_client():
    """S3 client for the current step's identity."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        # RustFS only supports path-style addressing unless server domains are configured.
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3}),
    )


def is_probe_key(key: str) -> bool:
    """Probe objects sit at the bucket root or in a probe folder under a prefix
    (reports/runs/_access-probe/, models/candidates/_access-probe/, ...)."""
    return key.startswith(PROBE_PREFIX) or f"/{PROBE_PREFIX}" in key


def iter_objects(s3, bucket: str, prefix: str = ""):
    """Yield the current objects under `prefix` (all pages), without probe objects."""
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not is_probe_key(obj["Key"]):
                yield obj


def iter_object_versions(s3, bucket: str, prefix: str = ""):
    """Yield every stored version under `prefix` (all pages), without probe objects.

    Delete markers are not versions of content and are skipped (no pipeline
    identity may delete, so they only appear after operator cleanup).
    """
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=prefix):
        for version in page.get("Versions", []):
            if not is_probe_key(version["Key"]):
                yield version


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _head_or_none(s3, bucket: str, key: str):
    try:
        return s3.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        # Missing, or a write-only identity that may not read it: treat as unknown.
        if e.response["Error"]["Code"] in _MISSING_OR_UNREADABLE:
            return None
        raise


def put_versioned(s3, bucket: str, key: str, data: bytes, metadata: dict[str, str] | None = None,
                  content_type: str = "application/octet-stream") -> dict:
    """Store `data` with its SHA-256 in the object metadata (key "sha256").

    Skips the upload when the current version already has the same hash, so
    reruns never add versions with identical content. Returns bucket, key,
    version_id, sha256 and whether a new version was written ("uploaded").
    """
    digest = sha256_bytes(data)
    result = {"bucket": bucket, "key": key, "sha256": digest}
    current = _head_or_none(s3, bucket, key)
    if current and current["Metadata"].get("sha256") == digest:
        return result | {"version_id": current.get("VersionId"), "uploaded": False}
    resp = s3.put_object(
        Bucket=bucket, Key=key, Body=data, ContentType=content_type,
        Metadata={**(metadata or {}), "sha256": digest},
    )
    return result | {"version_id": resp.get("VersionId"), "uploaded": True}


def put_new(s3, bucket: str, key: str, data: bytes, metadata: dict[str, str] | None = None,
            content_type: str = "application/octet-stream") -> dict:
    """Store `data` with its SHA-256, only if no object exists at `key` (If-None-Match: *).
    Raises AlreadyExistsError otherwise; the existing object is left untouched."""
    digest = sha256_bytes(data)
    try:
        resp = s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type,
                             Metadata={**(metadata or {}), "sha256": digest}, IfNoneMatch="*")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("PreconditionFailed", "412"):
            raise AlreadyExistsError(f"s3://{bucket}/{key} already exists") from None
        raise
    return {"bucket": bucket, "key": key, "sha256": digest, "version_id": resp.get("VersionId"), "uploaded": True}


def get_verified(s3, bucket: str, key: str, version_id: str | None = None) -> tuple[bytes, dict]:
    """Download an object (optionally one version) and check it against its recorded SHA-256.

    Returns (data, info) with info = version_id, sha256, metadata.
    Raises IntegrityError if the hash is missing or does not match.
    """
    kwargs = {"Bucket": bucket, "Key": key} | ({"VersionId": version_id} if version_id else {})
    obj = s3.get_object(**kwargs)
    data = obj["Body"].read()
    expected = obj["Metadata"].get("sha256")
    if not expected:
        raise IntegrityError(f"s3://{bucket}/{key} has no sha256 metadata")
    actual = sha256_bytes(data)
    if actual != expected:
        raise IntegrityError(f"s3://{bucket}/{key}: sha256 {actual} != recorded {expected}")
    return data, {"version_id": obj.get("VersionId"), "sha256": actual, "metadata": obj["Metadata"]}


def exists(s3, bucket: str, key: str) -> bool:
    """True if the object exists and this identity may read it."""
    return _head_or_none(s3, bucket, key) is not None


def json_bytes(document) -> bytes:
    """Canonical JSON (sorted keys, strict: NaN is refused), so equal documents hash equally."""
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"


def put_json(s3, bucket: str, key: str, document, metadata: dict[str, str] | None = None, *,
             new: bool = False) -> dict:
    """Store a JSON document; new=True makes it write-once (put_new)."""
    put = put_new if new else put_versioned
    return put(s3, bucket, key, json_bytes(document), metadata, "application/json")


def get_json(s3, bucket: str, key: str, version_id: str | None = None):
    """(document, info), checked against the recorded SHA-256 like get_verified."""
    data, info = get_verified(s3, bucket, key, version_id)
    return json.loads(data), info
