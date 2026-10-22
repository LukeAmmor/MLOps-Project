# MLflow tracking server = official image + boto3.
#
# The official ghcr.io/mlflow/mlflow image does not include boto3, which MLflow
# needs to write artifacts to an S3 endpoint (RustFS). The "-full" variant does
# include it, but also pulls Azure SDKs, the LLM gateway, auth and other extras
# with unpinned transitive dependencies. Adding only boto3 keeps the image small,
# pinned, and identical to the S3 client version used in requirements.txt.
ARG MLFLOW_VERSION=3.17.2
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}

ARG BOTO3_VERSION=1.43.118
ARG BOTOCORE_VERSION=1.43.118
ARG S3TRANSFER_VERSION=0.19.3
ARG JMESPATH_VERSION=1.1.0

RUN pip install --no-cache-dir --root-user-action=ignore \
        boto3==${BOTO3_VERSION} \
        botocore==${BOTOCORE_VERSION} \
        s3transfer==${S3TRANSFER_VERSION} \
        jmespath==${JMESPATH_VERSION}

# The official image runs as root; run the server as an unprivileged user instead.
# /mlflow/db holds the SQLite backend store (mounted as a named volume, which
# inherits this directory's ownership on first use).
RUN useradd --system --uid 10002 --user-group --no-create-home mlflow \
    && mkdir -p /mlflow/db \
    && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow

EXPOSE 5000
