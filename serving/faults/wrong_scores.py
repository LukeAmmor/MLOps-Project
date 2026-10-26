"""Fault overlay (failing-deployment scenario "wrong_scores"): the API starts, loads and
verifies the right model file, answers /health and /ready, but every score it returns
is 1 - p. Readiness and health checks cannot see it; only the smoke-prediction check,
which compares the pod's scores with the registry model's, catches it.

Never part of the production image: serving/faults/Dockerfile layers it on top of a
real serving image, for pipeline_classic/release.py deploy --fault wrong_scores.
"""
from serving import app as serving_app

_score = serving_app.score


def inverted_score(model, df):
    return [1.0 - s for s in _score(model, df)]


serving_app.score = inverted_score
app = serving_app.app
