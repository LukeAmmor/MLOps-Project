"""Model API (FastAPI), one process per pod, listening on 8080 (8000 is taken on this machine).

    uvicorn serving.app:app --host 0.0.0.0 --port 8080

The serving image holds exactly one model file and the input schema saved with it, baked in
at release (serving/Dockerfile). Nothing here knows a dataset: the fields a request must
carry come from the schema. At startup the app refuses to start unless the two files'
SHA-256 equal MODEL_SHA256 and MODEL_SCHEMA_SHA256, which the release step sets in the
Deployment from the registry (tools/release.py). So a pod serves the model the registry
recorded, or crashes and never becomes ready. The file is loaded with the pipeline's
allow-list (tools/model_file.py), never as a pickle.

    GET  /health    liveness: the process answers
    GET  /ready     readiness: the verified model is loaded (503 until then)
    GET  /model     which model and image this pod serves
    GET  /schema    what a request must carry: the task type, the classes, every field
    POST /predict   {"records": [{field: value, ...}, ...]}  (one record or many)
                    ->  {"predictions": [{"class", "probabilities"} | {"value"}, ...], ...}

A record carries exactly the model's fields: a number for a numeric field, text (or a
number, read as text) for a categorical one, null only for a field the model can fill
(the schema's "nullable"). An invalid request gets a 422 naming the record and the field.
Every response says which model and which pod (stable or canary track) served it, so the
release step can see the traffic split.
"""
import hashlib
import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, create_model

from tools.model_file import BooleanValueError, load_model, predict_outputs, records_frame

DEFAULT_MODEL_PATH = "/models/model.skops"
DEFAULT_SCHEMA_PATH = "/models/schema.json"
MAX_RECORDS = 1000
SCHEMA_KEYS = {"target", "task_type", "features", "numeric", "categorical", "classes", "nullable", "categories"}


class StartupError(RuntimeError):
    """The pod must not serve: missing setting, or a file that is not the expected one."""


def _verified(path: str, expected_sha256: str | None, setting: str, what: str) -> tuple[bytes, str]:
    if not expected_sha256:
        raise StartupError(f"{setting} is not set: the release step names the {what} a pod may serve")
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise StartupError(f"{what} file {path} has sha256 {actual}, expected {expected_sha256}: refusing to serve")
    return data, actual


def load_verified(path: str, expected_sha256: str | None):
    """(model, sha256) of the model file, refused unless its SHA-256 is the expected one."""
    data, actual = _verified(path, expected_sha256, "MODEL_SHA256", "model")
    return load_model(data), actual


def load_schema(path: str, expected_sha256: str | None) -> dict:
    """The input schema saved with the model, refused unless its SHA-256 is the expected one."""
    data, _ = _verified(path, expected_sha256, "MODEL_SCHEMA_SHA256", "schema")
    schema = json.loads(data)
    if set(schema) != SCHEMA_KEYS or set(schema["features"]) != {*schema["numeric"], *schema["categorical"]}:
        raise StartupError(f"schema file {path} does not describe this model's fields")
    return schema


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"must be a number, got {json.dumps(value)}")
    if not math.isfinite(value):
        raise ValueError("must be a finite number")
    return float(value)


def _category(value):
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError(f"must be text or a number, got {json.dumps(value)}")
    return value


def _or_null(check):
    return lambda value: None if value is None else check(value)


def request_model(schema: dict) -> type[BaseModel]:
    """The request's model, from the schema. Fields use internal names with the column as alias:
    a column may be called anything, even a name that means something to pydantic."""
    numeric, nullable, fields = set(schema["numeric"]), set(schema["nullable"]), {}
    for i, name in enumerate(schema["features"]):
        check = _number if name in numeric else _category
        kind = Annotated[Any, BeforeValidator(_or_null(check) if name in nullable else check)]
        fields[f"field_{i}"] = (kind, Field(alias=name))
    record = create_model("Record", __config__=ConfigDict(extra="forbid"), **fields)
    return create_model("PredictRequest", __config__=ConfigDict(extra="forbid"),
                        records=(list[record], Field(min_length=1, max_length=MAX_RECORDS)))


def _problem(error: dict) -> dict:
    """One validation error in plain words, naming the field."""
    where = error["loc"]
    record = where[1] if len(where) > 1 and where[0] == "records" and isinstance(where[1], int) else None
    name = str(where[2]) if record is not None and len(where) > 2 else str(where[0]) if where else "body"
    message = {"missing": "is required", "extra_forbidden": "is not a field of this model"}.get(
        error["type"], error["msg"].removeprefix("Value error, "))
    return {"record": record, "field": name, "message": message}


def invalid(problems: list[dict], info: dict) -> JSONResponse:
    words = "; ".join((f"record {p['record']}, " if p["record"] is not None else "") + f"field {p['field']!r}: "
                      f"{p['message']}" for p in problems[:20])
    return JSONResponse(status_code=422, content={"error": f"invalid request: {words}", "problems": problems} | info)


def describe_schema(schema: dict) -> dict:
    """GET /schema: what a person or a client needs to build a request."""
    numeric, nullable, known = set(schema["numeric"]), set(schema["nullable"]), schema["categories"]
    fields = []
    for name in schema["features"]:
        field = {"name": name, "type": "number" if name in numeric else "category", "nullable": name in nullable}
        if name not in numeric and known.get(name):
            field["known_values"] = known[name]
        fields.append(field)
    return {"task_type": schema["task_type"], "target": schema["target"], "classes": schema["classes"],
            "fields": fields, "max_records": MAX_RECORDS, "request": {"records": [{"<field name>": "<value>"}]}}


def predict(model, records: list[dict], schema: dict) -> list[dict]:
    """The model's answers (serving/faults/wrong_scores.py replaces it)."""
    return predict_outputs(model, records_frame(records, schema), schema)


def create_app(env: dict | None = None) -> FastAPI:
    env = os.environ if env is None else env
    state = {}

    @asynccontextmanager
    async def lifespan(_app):
        model, sha = load_verified(env.get("MODEL_PATH", DEFAULT_MODEL_PATH), env.get("MODEL_SHA256"))
        state["schema"] = load_schema(env.get("MODEL_SCHEMA_PATH", DEFAULT_SCHEMA_PATH), env.get("MODEL_SCHEMA_SHA256"))
        state["request"] = request_model(state["schema"])
        state["model"] = model
        state["info"] = {
            "model": {"run_id": env.get("MODEL_RUN_ID", "unknown"), "sha256": sha},
            "family": env.get("MODEL_FAMILY", "unknown"),
            "served_by": {"pod": env.get("POD_NAME", "unknown"), "track": env.get("TRACK", "unknown")},
            "image": {"git_commit": env.get("SERVING_GIT_COMMIT", "unknown")},
        }
        yield
        state.clear()

    app = FastAPI(title="model API", lifespan=lifespan, docs_url=None, redoc_url=None)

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
        schema = state["schema"]
        return state["info"] | {"task_type": schema["task_type"], "target": schema["target"],
                                "features": schema["features"]}

    @app.get("/schema")
    def schema_info():
        return describe_schema(state["schema"]) | state["info"]

    @app.post("/predict")
    async def predict_endpoint(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return invalid([{"record": None, "field": "body", "message": "must be JSON: {\"records\": [...]}"}],
                           state["info"])
        try:
            parsed = state["request"].model_validate(body)
        except ValidationError as e:
            return invalid([_problem(error) for error in e.errors()], state["info"])
        records = [record.model_dump(by_alias=True) for record in parsed.records]
        # predict is looked up at call time, so a fault overlay can replace it.
        try:
            predictions = predict(state["model"], records, state["schema"])
        except BooleanValueError as e:   # a boolean field read as 1/0 got another value
            return invalid([{"record": None, "field": e.field, "message": str(e)}], state["info"])
        return {"predictions": predictions} | state["info"]

    return app


app = create_app()
