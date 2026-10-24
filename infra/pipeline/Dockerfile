# Runtime for every pipeline step (classic pipeline now, agents later).
#
# Python 3.13: the newest version that every planned package declares support
# for (Evidently 0.7.23 and LangGraph 1.2.16 stop at 3.13; NumPy/SciPy need >= 3.12).
# Pinned by tag and digest. Build context is the repository root (see .dockerignore).
FROM python:3.13.17-slim-trixie@sha256:fe14fd57a4c0361110eaa0c284112b189750bcb43fb04bb5d1ee7b7744027ccf

# The last three disable library usage telemetry: everything stays local.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    DO_NOT_TRACK=1 \
    EVIDENTLY_DISABLE_TELEMETRY=1 \
    MLFLOW_DISABLE_TELEMETRY=true

# Exact versions from the lock file only (--no-deps), then check consistency.
COPY infra/pipeline/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-deps -r /tmp/requirements.lock.txt \
    && pip check \
    && rm /tmp/requirements.lock.txt

RUN useradd --uid 10010 --user-group --create-home pipeline

# Code is baked into the image (rebuild after changes) so a run is reproducible
# from the image alone.
WORKDIR /app
COPY pytest.ini ./
COPY tools/ tools/
COPY pipeline_classic/ pipeline_classic/
COPY configs/ configs/
COPY experiments/ experiments/
COPY tests/ tests/

# Commit the code was built from, set by pipeline_classic/run.py
# (docker compose build --build-arg GIT_COMMIT=...); .git is not in the build
# context. Last, so a new commit only rebuilds this layer and the code above.
# GIT_PYTHON_REFRESH silences MLflow's search for a git binary (there is none).
ARG GIT_COMMIT=unknown
ENV PIPELINE_GIT_COMMIT=${GIT_COMMIT} \
    GIT_PYTHON_REFRESH=quiet

USER pipeline
CMD ["python", "--version"]
