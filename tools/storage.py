"""Object storage (RustFS) access for pipeline steps.

Each step container receives only its own RustFS credentials, as S3_ACCESS_KEY
and S3_SECRET_KEY (see infra/docker-compose.yml). Custom names instead of
AWS_ACCESS_KEY_ID keep other libraries (e.g. MLflow) from picking them up
implicitly; artifacts go through MLflow over HTTP, never with these keys.
"""
import os

import boto3
from botocore.config import Config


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
