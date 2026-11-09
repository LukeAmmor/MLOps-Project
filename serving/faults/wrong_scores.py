"""Fault overlay (failing-deployment scenario "wrong_scores"): the API starts, loads and
verifies the right model file, answers /health and /ready, but every prediction it returns
is wrong: a classification's probabilities are reversed (and its class with them), a
regression's value is moved. Readiness and health checks cannot see it; only the smoke
check, which compares the pod's answers with the outputs recorded with the candidate,
catches it.

Never part of the production image: serving/faults/Dockerfile layers it on top of a
real serving image, for a test run started with a fault (host/runs.py start-stored --fault).
"""
from serving import app as serving_app

_predict = serving_app.predict


def _wrong(answer: dict) -> dict:
    if "value" in answer:
        return {"value": answer["value"] + 1.0 + abs(answer["value"])}
    probabilities = dict(zip(answer["probabilities"], reversed(list(answer["probabilities"].values()))))
    return {"class": max(probabilities, key=probabilities.get), "probabilities": probabilities}


def wrong_predictions(model, records, schema):
    return [_wrong(answer) for answer in _predict(model, records, schema)]


serving_app.predict = wrong_predictions
app = serving_app.app
