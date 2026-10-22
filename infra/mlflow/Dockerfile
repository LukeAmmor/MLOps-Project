# MLflow tracking server = official image + boto3 + basic-auth dependencies.
#
# The official ghcr.io/mlflow/mlflow image does not include boto3, which MLflow
# needs to write artifacts to an S3 endpoint (RustFS), nor Flask-WTF, which its
# built-in basic-auth app needs (the mlflow[auth] extra). The "-full" variant
# includes both, but also pulls Azure SDKs, the LLM gateway and other extras with
# unpinned transitive dependencies. Adding only what we use keeps the image
# small, pinned, and on the same S3 client version as the pipeline image.
ARG MLFLOW_VERSION=3.17.2
FROM ghcr.io/mlflow/mlflow:v${MLFLOW_VERSION}@sha256:2cc40b3208991940d824d04f339833a0b69507569012aa5ec545690608602fc0

ARG BOTO3_VERSION=1.43.118
ARG BOTOCORE_VERSION=1.43.118
ARG S3TRANSFER_VERSION=0.19.3
ARG JMESPATH_VERSION=1.1.0
ARG FLASK_WTF_VERSION=1.3.0
ARG WTFORMS_VERSION=3.2.2

RUN pip install --no-cache-dir --root-user-action=ignore \
        boto3==${BOTO3_VERSION} \
        botocore==${BOTOCORE_VERSION} \
        s3transfer==${S3TRANSFER_VERSION} \
        jmespath==${JMESPATH_VERSION} \
        Flask-WTF==${FLASK_WTF_VERSION} \
        WTForms==${WTFORMS_VERSION} \
    && pip check

# Basic-auth settings without secrets; the admin user comes from environment variables.
COPY basic_auth.ini /etc/mlflow/basic_auth.ini
ENV MLFLOW_AUTH_CONFIG_PATH=/etc/mlflow/basic_auth.ini

# The official image runs as root; run the server as an unprivileged user instead.
# /mlflow/db holds the SQLite stores (tracking + auth) on a named volume, which
# inherits this directory's ownership on first use.
RUN useradd --system --uid 10002 --user-group --no-create-home mlflow \
    && mkdir -p /mlflow/db \
    && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow

EXPOSE 5000
