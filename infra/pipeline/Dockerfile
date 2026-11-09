# Runtime for every pipeline step, classic and agentic (each agent runs in its step's container).
#
# Python 3.13: the newest version that every planned package declares support
# for (Evidently 0.7.23 and LangGraph 1.2.18 stop at 3.13; NumPy/SciPy need >= 3.12).
# Pinned by tag and digest. Build context is the repository root (see .dockerignore).
#
# Three targets: pipeline (every step, setup and the unit tests), release (the same
# image plus kubectl, for the release step only: no other step has a cluster client)
# and ui (the same image plus Streamlit, for the approval interface only).

# kubectl, pinned by version and SHA-256 (published at dl.k8s.io next to the binary).
# Same version as the cluster (Docker Desktop's Kubernetes v1.36.1).
FROM scratch AS kubectl
ARG KUBECTL_VERSION=v1.36.1
ADD --checksum=sha256:629d3f410e09bf49b64ae7079f7f0bda1191efed311f7d37fdbab0ad5b0ec2b7 --chmod=755 \
    https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl /kubectl

FROM python:3.13.17-slim-trixie@sha256:fe14fd57a4c0361110eaa0c284112b189750bcb43fb04bb5d1ee7b7744027ccf AS pipeline

# The last five disable library usage telemetry and LangSmith tracing (LangGraph's
# langchain-core): everything stays local.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    DO_NOT_TRACK=1 \
    EVIDENTLY_DISABLE_TELEMETRY=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    LANGSMITH_TRACING=false \
    LANGCHAIN_TRACING_V2=false

# Exact versions from the lock file only (--no-deps), then check consistency.
COPY infra/pipeline/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-deps -r /tmp/requirements.lock.txt \
    && pip check \
    && rm /tmp/requirements.lock.txt

RUN useradd --uid 10010 --user-group --create-home pipeline \
    && install -d -m 0700 -o pipeline -g pipeline /state

# /state: where the step containers mount the volume holding paused runs (the LangGraph
# checkpoints, pipeline/flow.py). A new named volume takes this directory's owner.

# Code is baked into the image (rebuild after changes) so a run is reproducible
# from the image alone.
WORKDIR /app
COPY pytest.ini ./
COPY tools/ tools/
COPY pipeline/ pipeline/
COPY agents/ agents/
COPY serving/ serving/
COPY configs/ configs/
COPY experiments/ experiments/
COPY tests/ tests/

# Commit the code was built from, set by host/containers.py and host/release.py
# (docker compose build --build-arg GIT_COMMIT=...); .git is not in the build
# context. Last, so a new commit only rebuilds this layer and the code above.
# GIT_PYTHON_REFRESH silences MLflow's search for a git binary (there is none).
ARG GIT_COMMIT=unknown
ENV PIPELINE_GIT_COMMIT=${GIT_COMMIT} \
    GIT_PYTHON_REFRESH=quiet

USER pipeline
CMD ["python", "--version"]

FROM pipeline AS release
COPY --from=kubectl /kubectl /usr/local/bin/kubectl

# Approval interface (Block H): the pipeline image plus Streamlit, so it runs the same
# approval code (tools/approval.py) as the command line. Streamlit and its own
# dependencies come from infra/ui/requirements.lock.txt, resolved with the pipeline lock
# as constraints (no pipeline package moves); the step images never contain a web server.
FROM pipeline AS ui
USER root
COPY infra/ui/requirements.lock.txt /tmp/ui-requirements.lock.txt
RUN pip install --no-deps -r /tmp/ui-requirements.lock.txt \
    && pip check \
    && rm /tmp/ui-requirements.lock.txt
COPY approval_ui/ approval_ui/
COPY infra/ui/streamlit-config.toml .streamlit/config.toml
# streamlit run puts only the script's folder on the import path: /app makes the
# approval_ui and tools packages importable. No usage statistics, no file watcher, no
# developer menu; uploads up to 50 MB (tools/mailbox.py MAX_UPLOAD_BYTES).
ENV PYTHONPATH=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_CLIENT_TOOLBAR_MODE=viewer \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=50
USER pipeline
EXPOSE 8501
CMD ["streamlit", "run", "approval_ui/app.py"]
