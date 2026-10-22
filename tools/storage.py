"""Object storage (RustFS) access for pipeline steps.

Each step container receives only its own RustFS credentials, as S3_ACCESS_KEY
and S3_SECRET_KEY (see infra/docker-compose.yml). Custom names instead of
AWS_ACCESS_KEY_ID keep other libraries (e.g. MLflow) from picking them up
implicitly; artifacts go through MLflow over HTTP, never with these keys.

All pipeline code lists buckets through iter_objects / iter_object_versions,
never with the raw boto3 listing calls (enforced by tests/test_storage.py), so
access-test probe objects can never be mistaken for data.
"""
import os

import boto3
from botocore.config import Config

# Written only while tests/run_access_tests.sh runs, removed right after.
PROBE_PREFIX = "_access-probe/"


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
    return key.startswith(PROBE_PREFIX)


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
