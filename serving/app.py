"""Model API (FastAPI), one process per pod, listening on 8080 (8000 is taken on this machine).

    uvicorn serving.app:app --host 0.0.0.0 --port 8080

The serving image holds exactly one model file, baked in at release (serving/Dockerfile).
At startup the app refuses to start unless the file's SHA-256 equals MODEL_SHA256,
which the release step sets in the Deployment from the registry entry it checked
for a human approval (tools/release.py). So a pod serves the model the registry
recorded and a person approved, or crashes and never becomes ready. The file is then
loaded with the pipeline's allow-list (tools/model_file.py), never as a pickle.

    GET  /health    liveness: the process answers
    GET  /ready     readiness: the verified model is loaded (503 until then)
    GET  /model     which model and image this pod serves
    POST /predict   {"rows": [{feature: value, ...}, ...]}  ->  {"scores": [...], ...}

Rows carry exactly the model's features as integers (the canonical table's codes and
amounts). Sex and id are not features: a row naming them is refused, as is any missing,
extra or non-integer field. Every response says which model and which pod (stable or
canary track) served it, so the release step can see the traffic split.
"""
import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model

from tools.model_file import FEATURES, load_model, predict_scores

DEFAULT_MODEL_PATH = "/models/model.skops"
MAX_ROWS = 1000

Row = create_model("Row", __config__=ConfigDict(extra="forbid"), **{f: (StrictInt, ...) for f in FEATURES})


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[Row] = Field(min_length=1, max_length=MAX_ROWS)


class StartupError(RuntimeError):
    """The pod must not serve: missing setting, or a model file that is not the expected one."""


def load_verified(path: str, expected_sha256: str | None):
    """(model, sha256) of the model file, refused unless its SHA-256 is the expected one."""
    if not expected_sha256:
        raise StartupError("MODEL_SHA256 is not set: the release step names the model a pod may serve")
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise StartupError(f"model file {path} has sha256 {actual}, expected {expected_sha256}: refusing to serve")
    return load_model(data), actual


def score(model, df: pd.DataFrame) -> list[float]:
    """Probability of default per row (serving/faults/wrong_scores.py replaces it)."""
    return [float(s) for s in predict_scores(model, df)]


def create_app(env: dict | None = None) -> FastAPI:
    env = os.environ if env is None else env
    state = {}

    @asynccontextmanager
    async def lifespan(_app):
        model, sha = load_verified(env.get("MODEL_PATH", DEFAULT_MODEL_PATH), env.get("MODEL_SHA256"))
        state["model"] = model
        state["info"] = {
            "model": {"run_id": env.get("MODEL_RUN_ID", "unknown"), "sha256": sha},
            "served_by": {"pod": env.get("POD_NAME", "unknown"), "track": env.get("TRACK", "unknown")},
            "image": {"git_commit": env.get("SERVING_GIT_COMMIT", "unknown")},
        }
        yield
        state.clear()

    app = FastAPI(title="credit default model", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if "model" not in state:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready"} | state["info"]

    @app.get("/model")
    def model_info():
        return state["info"] | {"features": FEATURES}

    @app.post("/predict")
    def predict(request: PredictRequest):
        df = pd.DataFrame([row.model_dump() for row in request.rows], columns=FEATURES).astype("int64")
        # score is looked up at call time, so a fault overlay can replace it.
        return {"scores": score(state["model"], df)} | state["info"]

    return app


app = create_app()
