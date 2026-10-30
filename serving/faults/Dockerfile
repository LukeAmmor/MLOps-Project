# Deliberately broken serving images, for the failing-deployment scenarios only
# (pipeline_classic/release.py deploy --fault crash|wrong_scores). Each one is a real
# serving image (BASE, by digest) plus one layer, so the fault is the only difference;
# the production image never contains this code. Build context: serving/faults/.
#   docker build -f serving/faults/Dockerfile --target <fault> --build-arg BASE=<image@digest> serving/faults
ARG BASE

# The process exits at startup: the canary never becomes ready. The entry point names an
# app object that does not exist, a realistic misconfiguration, so the pod's last log line
# ("Error loading ASGI app...") is what a real one would print. It reaches the release
# agent as evidence; until Block K the message named the scenario.
FROM ${BASE} AS crash
CMD ["uvicorn", "serving.app:application", "--host", "0.0.0.0", "--port", "8080"]

# Healthy and ready, but every score is 1 - p: only the smoke predictions catch it.
FROM ${BASE} AS wrong_scores
COPY __init__.py wrong_scores.py /app/serving/faults/
CMD ["uvicorn", "serving.faults.wrong_scores:app", "--host", "0.0.0.0", "--port", "8080"]
