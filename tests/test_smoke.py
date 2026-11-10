"""Unit tests (no network) for the smoke sample saved with a candidate (pipeline/smoke.py)."""
import json

import numpy as np
import pandas as pd
import pytest

from pipeline import smoke
from tests.fakes import schema_of, small_model, small_table
from tools.model_file import dump_model, load_model, predict_outputs, prediction_fingerprint, records_frame


def test_a_classification_takes_each_class_in_turn():
    target = pd.Series(["a"] * 90 + ["b"] * 8 + ["c"] * 2)
    picked = smoke.positions(target, "multiclass")
    assert len(picked) == smoke.RECORDS and len(set(picked)) == smoke.RECORDS
    assert target.iloc[picked].value_counts().to_dict() == {"a": 2, "b": 2, "c": 2}


def test_a_rare_class_gives_way_when_it_runs_out():
    target = pd.Series(["a"] * 90 + ["b"])
    assert target.iloc[smoke.positions(target, "binary")].value_counts().to_dict() == {"a": 5, "b": 1}


def test_a_regression_spans_the_target_from_smallest_to_largest():
    target = pd.Series(np.arange(100.0))
    picked = smoke.positions(target.sample(frac=1.0, random_state=1).reset_index(drop=True), "regression")
    shuffled = target.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert sorted(shuffled.iloc[picked]) == [0.0, 20.0, 40.0, 59.0, 79.0, 99.0]


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_a_small_test_split_gives_what_it_has(task):
    target = pd.Series(["a", "b", "a"] if task == "binary" else [1.0, 2.0, 3.0])
    assert smoke.positions(target, task) == [0, 1, 2]


def test_the_same_rows_every_time():
    target = pd.Series(["a"] * 50 + ["b"] * 50)
    assert smoke.positions(target, "binary") == smoke.positions(target, "binary")


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_the_expected_outputs_are_the_models_answers_for_the_records(task):
    model, schema = small_model(task_type=task), schema_of(task)
    X, y = small_table(60, seed=9, task_type=task)
    sample = smoke.build(model, X, y, schema)
    assert len(sample["records"]) == len(sample["expected"]) == smoke.RECORDS
    assert sample["expected"] == predict_outputs(model, records_frame(sample["records"], schema), schema)
    json.dumps(sample, allow_nan=False)


def test_records_are_what_a_request_carries():
    model, schema = small_model(), schema_of()
    X, y = small_table(60, seed=9)
    X = X.astype(object)
    X.loc[:, "visits"] = None
    X.loc[:, "amount"] = X["amount"].astype(str)   # as load_csv gives it: text
    X.loc[:, "city"] = np.nan
    sample = smoke.build(model, X, y, schema)
    first = sample["records"][0]
    assert isinstance(first["amount"], float) and first["visits"] is None and first["city"] is None
    assert list(first) == schema["features"]


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_the_prediction_fingerprint_follows_the_outputs_not_the_files_bytes(task):
    # Seen live (2026-11-10): runs 40efb3 and b1d7cc, same decisions and metrics, different model SHA-256.
    model, schema = small_model(task_type=task), schema_of(task)
    X, y = small_table(60, seed=9, task_type=task)
    first, second = dump_model(model), dump_model(model)
    assert first != second                                       # skops: other bytes for the same model
    outputs = [smoke.build(load_model(data), X, y, schema)["expected"] for data in (first, second)]
    assert prediction_fingerprint(outputs[0]) == prediction_fingerprint(outputs[1])
    changed = json.loads(json.dumps(outputs[0]))
    if task == "regression":
        changed[0]["value"] += 1e-9
    else:
        name = next(iter(changed[0]["probabilities"]))
        changed[0]["probabilities"][name] += 1e-9
    assert prediction_fingerprint(changed) != prediction_fingerprint(outputs[0])
