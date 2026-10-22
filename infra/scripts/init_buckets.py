"""Create the project buckets in RustFS and enable versioning where required.

Runs as the one-shot `bucket-init` service in infra/docker-compose.yml, before
MLflow starts. Idempotent: existing buckets are kept, versioning is re-asserted
and then verified. Exits non-zero if any bucket is not in the expected state.

Each bucket also gets a small probe object (PROBE_KEY) that tests/test_access.py
tries to read with every step's credentials. It is only written when missing,
so versioned buckets don't gain a new version on every run.

Configuration (environment):
  S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
  BUCKETS            comma-separated list of buckets to create
  VERSIONED_BUCKETS  comma-separated subset that must have versioning enabled
"""
import os
import sys

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

PROBE_KEY = "_access-probe/probe.txt"


def env_list(name: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


def main() -> int:
    buckets = env_list("BUCKETS")
    versioned = set(env_list("VERSIONED_BUCKETS"))
    unknown = versioned - set(buckets)
    if unknown:
        print(f"VERSIONED_BUCKETS not in BUCKETS: {sorted(unknown)}", file=sys.stderr)
        return 1

    # RustFS only supports path-style addressing unless server domains are configured.
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5}),
    )

    existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
    ok = True
    for bucket in buckets:
        if bucket in existing:
            action = "exists"
        else:
            s3.create_bucket(Bucket=bucket)
            action = "created"

        if bucket in versioned:
            s3.put_bucket_versioning(
                Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}
            )
        status = s3.get_bucket_versioning(Bucket=bucket).get("Status", "Disabled")

        try:
            s3.head_object(Bucket=bucket, Key=PROBE_KEY)
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                raise
            s3.put_object(Bucket=bucket, Key=PROBE_KEY, Body=b"access probe, see tests/test_access.py\n")

        expected = "Enabled" if bucket in versioned else "Disabled"
        state_ok = status == expected
        ok &= state_ok
        print(f"{bucket:<18} {action:<8} versioning={status:<9} {'ok' if state_ok else 'UNEXPECTED'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
