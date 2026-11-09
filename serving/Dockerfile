# Model API image (serving/app.py): the serving code, one model file and the input schema
# saved with it, so one image digest names all three. Built on the host by host/release.py
# after the release step has checked the candidate and verified the model; the two files come
# from the named build context "model". Build context: repository root, filtered by
# serving/Dockerfile.dockerignore.
#   docker build -f serving/Dockerfile --build-context model=<dir with model.skops, schema.json> \
#       --build-arg GIT_COMMIT=... --build-arg MODEL_RUN_ID=... --build-arg MODEL_SHA256=... .
#
# Same base as the pipeline image (infra/pipeline/Dockerfile), pinned by tag and digest.
FROM python:3.13.17-slim-trixie@sha256:fe14fd57a4c0361110eaa0c284112b189750bcb43fb04bb5d1ee7b7744027ccf

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# Exact versions from the lock only (--no-deps), then check consistency.
COPY serving/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install --no-deps -r /tmp/requirements.lock.txt \
    && pip check \
    && rm /tmp/requirements.lock.txt

# Numeric user, so Kubernetes can verify runAsNonRoot (restricted Pod Security).
# /models exists before the model is copied in: COPY --chmod would otherwise give the
# directory it creates the file's mode (444, not searchable), and the user could not
# open the file (found by the first canary, see experiments/deployments.md).
RUN useradd --uid 10020 --user-group --no-create-home serving \
    && install -d -m 0755 /models

WORKDIR /app
COPY tools/__init__.py tools/model_file.py tools/
COPY serving/__init__.py serving/app.py serving/

ARG GIT_COMMIT=unknown
ENV SERVING_GIT_COMMIT=${GIT_COMMIT} \
    MODEL_PATH=/models/model.skops \
    MODEL_SCHEMA_PATH=/models/schema.json

# Last, so a new model rebuilds only this layer. The release step sets MODEL_SHA256 and
# MODEL_SCHEMA_SHA256 in the Deployment from the registry; the app refuses to start on any
# other file.
ARG MODEL_RUN_ID=unknown
ARG MODEL_SHA256=unknown
LABEL org.opencontainers.image.revision=${GIT_COMMIT} \
      mlops.model.run_id=${MODEL_RUN_ID} \
      mlops.model.sha256=${MODEL_SHA256}
COPY --from=model --chmod=444 model.skops schema.json /models/

USER 10020:10020
EXPOSE 8080
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
