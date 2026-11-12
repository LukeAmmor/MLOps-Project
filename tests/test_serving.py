"""Unit tests (no network) for the model API (serving/app.py) and its fault overlay
(serving/faults/wrong_scores.py), with FastAPI's in-process test client. Nothing here names a
dataset: the request's fields come from the schema saved with the model."""
import hashlib
import importlib
import json
import sys

import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from serving import app as serving_app
from tests.fakes import schema_of, small_model, small_table
from tools.model_file import TypeCaster, UntrustedModelError, dump_model, predict_outputs, records_frame

RUN = "agentic-20261108T100000Z-aaaaaa"
RECORD = {"amount": 120.5, "visits": 3, "city": "Rabat"}


def bundle(tmp_path_factory, task_type, schema=None):
    model = small_model(task_type=task_type)
    data, schema = dump_model(model), schema or schema_of(task_type)
    folder = tmp_path_factory.mktemp("model")
    (folder / "model.skops").write_bytes(data)
    schema_bytes = json.dumps(schema).encode()
    (folder / "schema.json").write_bytes(schema_bytes)
    return folder, hashlib.sha256(data).hexdigest(), hashlib.sha256(schema_bytes).hexdigest(), model, schema


@pytest.fixture(scope="module", params=["binary", "multiclass", "regression"])
def every_task(request, tmp_path_factory):
    return bundle(tmp_path_factory, request.param)


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    return bundle(tmp_path_factory, "binary")


def settings(folder, sha, schema_sha, **extra) -> dict:
    return {"MODEL_PATH": str(folder / "model.skops"), "MODEL_SCHEMA_PATH": str(folder / "schema.json"),
            "MODEL_SHA256": sha, "MODEL_SCHEMA_SHA256": schema_sha, "MODEL_RUN_ID": RUN, "TRACK": "canary",
            "POD_NAME": "model-api-1-canary-abc", "SERVING_GIT_COMMIT": "c" * 40, "MODEL_FAMILY": "churn"} | extra


def client_of(bundled, **extra):
    folder, sha, schema_sha, _, _ = bundled
    return TestClient(serving_app.create_app(settings(folder, sha, schema_sha, **extra)))


def test_serves_the_verified_model(binary):
    _, sha, _, _, schema = binary
    with client_of(binary) as client:
        assert client.get("/health").json() == {"status": "ok"}
        ready = client.get("/ready").json()
        assert ready["model"] == {"run_id": RUN, "sha256": sha}
        assert ready["served_by"] == {"pod": "model-api-1-canary-abc", "track": "canary"}
        assert ready["image"] == {"git_commit": "c" * 40} and ready["family"] == "churn"
        assert client.get("/model").json()["features"] == schema["features"]


def test_schema_says_what_a_request_must_carry(every_task):
    _, _, _, _, schema = every_task
    with client_of(every_task) as client:
        answer = client.get("/schema").json()
    assert answer["task_type"] == schema["task_type"] and answer["classes"] == schema["classes"]
    assert answer["fields"] == [{"name": "amount", "type": "number", "nullable": False},
                                {"name": "visits", "type": "number", "nullable": True},
                                {"name": "city", "type": "category", "nullable": True,
                                 "known_values": ["Fes", "Rabat", "Tanger"]}]
    assert answer["max_records"] == serving_app.MAX_RECORDS


@pytest.mark.parametrize("count", [1, 3])
def test_predictions_are_the_models_answers_for_one_or_many_records(every_task, count):
    _, sha, _, model, schema = every_task
    records = [RECORD | {"amount": 90.0 + i * 20} for i in range(count)]
    with client_of(every_task) as client:
        answer = client.post("/predict", json={"records": records}).json()
    assert answer["predictions"] == predict_outputs(model, records_frame(records, schema), schema)
    assert answer["model"]["sha256"] == sha and answer["served_by"]["track"] == "canary"
    first = answer["predictions"][0]
    if schema["task_type"] == "regression":
        assert set(first) == {"value"}
    else:
        assert set(first) == {"class", "probabilities"} and first["class"] in schema["classes"]
        assert set(first["probabilities"]) == set(schema["classes"])
        assert sum(first["probabilities"].values()) == pytest.approx(1.0)


def test_a_nullable_field_may_be_null_and_an_unseen_category_is_answered(binary):
    with client_of(binary) as client:
        response = client.post("/predict", json={"records": [RECORD | {"visits": None, "city": "Oujda"}]})
    assert response.status_code == 200 and response.json()["predictions"][0]["class"] in ("no", "yes")


def test_a_number_is_accepted_for_a_categorical_field(binary):
    with client_of(binary) as client:
        assert client.post("/predict", json={"records": [RECORD | {"city": 12}]}).status_code == 200


@pytest.mark.parametrize("record, field, words", [
    ({"visits": 3, "city": "Rabat"}, "amount", "is required"),
    (RECORD | {"amount": None}, "amount", "must be a number, got null"),
    (RECORD | {"amount": "12"}, "amount", 'must be a number, got "12"'),
    (RECORD | {"amount": True}, "amount", "must be a number, got true"),
    (RECORD | {"city": ["a"]}, "city", "must be text or a number"),
    (RECORD | {"salary": 3}, "salary", "is not a field of this model"),
])
def test_an_invalid_field_gets_a_422_naming_it(binary, record, field, words):
    with client_of(binary) as client:
        response = client.post("/predict", json={"records": [RECORD, record]})
    assert response.status_code == 422
    body = response.json()
    assert f"record 1, field {field!r}: {words}" in body["error"]
    assert body["problems"] == [{"record": 1, "field": field, "message": body["problems"][0]["message"]}]
    assert body["served_by"]["track"] == "canary"


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_a_number_that_is_not_finite_is_refused(binary, value):
    raw = json.dumps({"records": [RECORD]}).replace("120.5", value)
    with client_of(binary) as client:
        response = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422 and "field 'amount': must be a finite number" in response.json()["error"]


@pytest.mark.parametrize("body", [{"records": []}, {"records": [RECORD] * (serving_app.MAX_RECORDS + 1)},
                                  {"records": [RECORD], "threshold": 0.5}, {"rows": [RECORD]}, [RECORD]])
def test_a_malformed_request_gets_a_422(binary, body):
    with client_of(binary) as client:
        assert client.post("/predict", json=body).status_code == 422


def test_a_body_that_is_not_json_gets_a_422(binary):
    with client_of(binary) as client:
        response = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert response.status_code == 422 and "must be JSON" in response.json()["error"]


def test_a_column_may_have_any_name(tmp_path_factory):
    # A column named like a pydantic attribute, or with spaces and accents, is just a field.
    names = ["model_config", "Âge du client", "records"]
    schema = schema_of() | {"features": names, "numeric": names[:2], "categorical": ["records"], "nullable": [],
                            "categories": {}}
    frame, y = small_table()
    frame.columns = names
    model = Pipeline([("cast", TypeCaster(numeric=names[:2], categorical=["records"])),
                      ("prep", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), ["records"])],
                                                 remainder="passthrough")),
                      ("model", LogisticRegression(max_iter=2000))]).fit(frame, y)
    folder = tmp_path_factory.mktemp("model")
    data, schema_bytes = dump_model(model), json.dumps(schema).encode()
    (folder / "model.skops").write_bytes(data)
    (folder / "schema.json").write_bytes(schema_bytes)
    app = serving_app.create_app(settings(folder, hashlib.sha256(data).hexdigest(), hashlib.sha256(schema_bytes).hexdigest()))
    record = {"model_config": 100.0, "Âge du client": 3.0, "records": "Fes"}
    with TestClient(app) as client:
        assert client.post("/predict", json={"records": [record]}).status_code == 200
        missing = client.post("/predict", json={"records": [{k: v for k, v in record.items() if k != "Âge du client"}]})
    assert missing.status_code == 422 and "'Âge du client': is required" in missing.json()["error"]


def test_a_boolean_field_read_as_1_0_takes_its_values_and_refuses_others(tmp_path_factory):
    """A boolean the cleaning plan kept without encoding is read as 1/0 inside the model
    (BooleanReader): the request carries it as a category; a value that is no yes/no is a 422."""
    from tools.model_file import BooleanReader

    frame, y = small_table()
    frame = frame.assign(member=["yes" if i % 3 else "no" for i in range(len(frame))])
    names = [*frame.columns]
    numeric = [n for n in names if n not in ("city", "member")]
    schema = schema_of() | {"features": names, "numeric": numeric, "categorical": ["city", "member"],
                            "nullable": [], "categories": {"city": None, "member": ["no", "yes"]}}
    model = Pipeline([("cast", TypeCaster(numeric=numeric, categorical=["city", "member"])),
                      ("prep", ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), ["city"]),
                                                  ("b", BooleanReader(columns=("member",)), ["member"])],
                                                 remainder="passthrough")),
                      ("model", LogisticRegression(max_iter=2000))]).fit(frame, y)
    folder = tmp_path_factory.mktemp("model")
    data, schema_bytes = dump_model(model), json.dumps(schema).encode()
    (folder / "model.skops").write_bytes(data)
    (folder / "schema.json").write_bytes(schema_bytes)
    app = serving_app.create_app(settings(folder, hashlib.sha256(data).hexdigest(), hashlib.sha256(schema_bytes).hexdigest()))
    record = RECORD | {"member": "Yes"}
    with TestClient(app) as client:
        assert client.post("/predict", json={"records": [record, record | {"member": 0}]}).status_code == 200
        refused = client.post("/predict", json={"records": [record | {"member": "maybe"}]})
    assert refused.status_code == 422
    assert refused.json()["problems"] == [{"record": None, "field": "member", "message": refused.json()["problems"][0]["message"]}]
    assert "field 'member': 'maybe' is not a yes/no value" in refused.json()["error"]


def test_refuses_to_start_on_another_model_file(binary):
    folder, _, schema_sha, _, _ = binary
    with pytest.raises(serving_app.StartupError, match="refusing to serve"):
        with TestClient(serving_app.create_app(settings(folder, "0" * 64, schema_sha))):
            pass


def test_refuses_to_start_on_another_schema_file(binary):
    folder, sha, _, _, _ = binary
    with pytest.raises(serving_app.StartupError, match="refusing to serve"):
        with TestClient(serving_app.create_app(settings(folder, sha, "0" * 64))):
            pass


@pytest.mark.parametrize("cleared, setting", [("MODEL_SHA256", "MODEL_SHA256"), ("MODEL_SCHEMA_SHA256", "MODEL_SCHEMA_SHA256")])
def test_refuses_to_start_without_the_expected_hashes(binary, cleared, setting):
    with pytest.raises(serving_app.StartupError, match=f"{setting} is not set"):
        with client_of(binary, **{cleared: ""}):
            pass


def test_refuses_a_schema_that_does_not_describe_the_fields(tmp_path_factory):
    broken = schema_of() | {"numeric": ["amount"]}   # visits is in features but in neither kind
    bundled = bundle(tmp_path_factory, "binary", broken)
    with pytest.raises(serving_app.StartupError, match="does not describe"):
        with client_of(bundled):
            pass


def test_refuses_a_model_file_with_untrusted_types(binary, tmp_path):
    # Right hash, wrong content: the allow-list still refuses it (no pickle-style code).
    folder, _, schema_sha, _, _ = binary
    data = sio.dumps(make_pipeline(FunctionTransformer(print)))
    (tmp_path / "model.skops").write_bytes(data)
    (tmp_path / "schema.json").write_bytes((folder / "schema.json").read_bytes())
    with pytest.raises(UntrustedModelError):
        with TestClient(serving_app.create_app(settings(tmp_path, hashlib.sha256(data).hexdigest(), schema_sha))):
            pass


def test_wrong_scores_fault_changes_every_answer(every_task, monkeypatch):
    _, _, _, model, schema = every_task
    monkeypatch.setattr(serving_app, "predict", serving_app.predict)  # restored after the test
    monkeypatch.delitem(sys.modules, "serving.faults.wrong_scores", raising=False)
    importlib.import_module("serving.faults.wrong_scores")  # applies the overlay once
    records = [RECORD, RECORD | {"amount": 60.0}]
    right = predict_outputs(model, records_frame(records, schema), schema)
    with client_of(every_task) as client:
        assert client.get("/ready").status_code == 200  # health checks cannot see the fault
        served = client.post("/predict", json={"records": records}).json()["predictions"]
    if schema["task_type"] == "regression":
        assert all(s["value"] != r["value"] for s, r in zip(served, right))
    else:
        assert all(s["probabilities"] != r["probabilities"] for s, r in zip(served, right))
