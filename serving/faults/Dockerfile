# Deliberately broken serving images, for the failing-deployment scenarios only
# (pipeline_classic/release.py deploy --fault crash|wrong_scores). Each one is a real
# serving image (BASE, by digest) plus one layer, so the fault is the only difference;
# the production image never contains this code. Build context: serving/faults/.
#   docker build -f serving/faults/Dockerfile --target <fault> --build-arg BASE=<image@digest> serving/faults
ARG BASE

# The process exits at startup: the canary never becomes ready.
FROM ${BASE} AS crash
CMD ["python", "-c", "raise SystemExit('deliberately broken serving image (fault: crash)')"]

# Healthy and ready, but every score is 1 - p: only the smoke predictions catch it.
FROM ${BASE} AS wrong_scores
COPY __init__.py wrong_scores.py /app/serving/faults/
CMD ["uvicorn", "serving.faults.wrong_scores:app", "--host", "0.0.0.0", "--port", "8080"]
