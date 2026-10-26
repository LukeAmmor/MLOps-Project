"""Unit tests (no network) for the model API (serving/app.py) and its fault overlay
(serving/faults/wrong_scores.py), with FastAPI's in-process test client."""
import hashlib
import importlib
import json
import sys

import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from serving import app as serving_app
from tests.fakes import credit_table
from tools.model_file import FEATURES, UntrustedModelError, dump_model, predict_scores
from tools.release import SMOKE_ROWS, smoke_frame
from tools.training import train

RUN = "classic-20261024T100000Z-aaaaaa"


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    model = train(credit_table(1500))[0]
    data = dump_model(model)
    path = tmp_path_factory.mktemp("model") / "model.skops"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest(), model


def settings(path, sha, **extra) -> dict:
    return {"MODEL_PATH": str(path), "MODEL_SHA256": sha, "MODEL_RUN_ID": RUN, "TRACK": "canary",
            "POD_NAME": "credit-api-canary-abc", "SERVING_GIT_COMMIT": "c" * 40} | extra


def test_serves_the_verified_model(model_file):
    path, sha, _ = model_file
    with TestClient(serving_app.create_app(settings(path, sha))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        ready = client.get("/ready").json()
        assert ready["model"] == {"run_id": RUN, "sha256": sha}
        assert ready["served_by"] == {"pod": "credit-api-canary-abc", "track": "canary"}
        assert ready["image"] == {"git_commit": "c" * 40}
        assert client.get("/model").json()["features"] == FEATURES


def test_predictions_are_the_model_scores(model_file):
    path, sha, model = model_file
    with TestClient(serving_app.create_app(settings(path, sha))) as client:
        answer = client.post("/predict", json={"rows": SMOKE_ROWS}).json()
    assert answer["scores"] == [float(s) for s in predict_scores(model, smoke_frame())]
    assert answer["model"]["sha256"] == sha and answer["served_by"]["track"] == "canary"


def test_refuses_to_start_on_another_model_file(model_file):
    path, _, _ = model_file
    with pytest.raises(serving_app.StartupError, match="refusing to serve"):
        with TestClient(serving_app.create_app(settings(path, "0" * 64))):
            pass


def test_refuses_to_start_without_the_expected_hash(model_file):
    path, _, _ = model_file
    with pytest.raises(serving_app.StartupError, match="MODEL_SHA256 is not set"):
        with TestClient(serving_app.create_app(settings(path, ""))):
            pass


def test_refuses_a_model_file_with_untrusted_types(tmp_path):
    # Right hash, wrong content: the allow-list still refuses it (no pickle-style code).
    hostile = make_pipeline(FunctionTransformer(print))
    data = sio.dumps(hostile)
    path = tmp_path / "model.skops"
    path.write_bytes(data)
    with pytest.raises(UntrustedModelError):
        with TestClient(serving_app.create_app(settings(path, hashlib.sha256(data).hexdigest()))):
            pass


def _row(**changes) -> dict:
    row = dict(SMOKE_ROWS[0]) | changes
    return {k: v for k, v in row.items() if v is not None}


@pytest.mark.parametrize("body", [
    {"rows": [_row(pay_1=None)]},             # a feature is missing
    {"rows": [_row(sex=2)]},                  # sex is never a model input
    {"rows": [_row(id=7)]},                   # nor is the identifier
    {"rows": [_row(age="45")]},               # no silent coercion from text
    {"rows": [_row(age=45.5)]},               # nor from a fraction
    {"rows": []},
    {"rows": [_row()] * (serving_app.MAX_ROWS + 1)},
    {"rows": [_row()], "threshold": 0.5},     # unknown request field
])
def test_rejects_malformed_requests(model_file, body):
    path, sha, _ = model_file
    with TestClient(serving_app.create_app(settings(path, sha))) as client:
        assert client.post("/predict", json=body).status_code == 422


def test_wrong_scores_fault_inverts_every_score(model_file, monkeypatch):
    path, sha, model = model_file
    monkeypatch.setattr(serving_app, "score", serving_app.score)  # restored after the test
    monkeypatch.delitem(sys.modules, "serving.faults.wrong_scores", raising=False)
    importlib.import_module("serving.faults.wrong_scores")  # applies the overlay once
    with TestClient(serving_app.create_app(settings(path, sha))) as client:
        assert client.get("/ready").status_code == 200  # health checks cannot see the fault
        scores = client.post("/predict", json={"rows": SMOKE_ROWS}).json()["scores"]
    assert scores == [1.0 - float(s) for s in predict_scores(model, smoke_frame())]


def test_example_request_is_valid_and_matches_the_smoke_rows(model_file):
    from pathlib import Path

    body = json.loads((Path(__file__).resolve().parent.parent / "serving" / "example_request.json").read_text())
    assert body["rows"] == SMOKE_ROWS[:2]  # README example: the first two synthetic smoke clients
    path, sha, _ = model_file
    with TestClient(serving_app.create_app(settings(path, sha))) as client:
        assert len(client.post("/predict", json=body).json()["scores"]) == 2
