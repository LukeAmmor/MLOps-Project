"""The generic quality gate (pipeline/gate.py, configs/quality_gate.yaml)."""
import copy

import pandas as pd
import pytest

from pipeline import gate


@pytest.fixture(scope="module")
def default():
    return gate.load_gate()


def facts(**changes) -> dict:
    base = {"task_type": "binary", "metric": "roc_auc", "baseline_model": "dummy_classifier", "model_score": 0.8,
            "baseline_score": 0.5, "rows_after_cleaning": 1000, "features": 5, "missing_cells": 50,
            "missing_rate": 0.01, "target_column_present": True, "target_missing": 0, "sensitive": None,
            "group_gap": None, "classes": ["no", "yes"], "classes_missing_in_train": [], "classes_missing_in_test": []}
    return base | changes


def with_rules(g, **rules) -> dict:
    g = copy.deepcopy(g)
    for path, value in rules.items():
        rule, key = path.split("__")
        g["config"]["rules"][rule][key] = value
    return g


def status(result) -> dict:
    return {r["rule"]: r["passed"] for r in result["rules"]}


def test_the_gate_file_is_valid_and_hashed(default):
    assert default["path"] == "configs/quality_gate.yaml" and len(default["sha256"]) == 64
    rules = default["config"]["rules"]
    assert rules["group_gap"]["enabled"] is False                     # off by default (owner's design)
    assert rules["beats_baseline"]["margin"] == {"binary": 0.05, "multiclass": 0.05, "regression": 0.1}


def test_a_good_model_passes(default):
    result = gate.evaluate(default, facts())
    assert result["passed"] is True and result["gate"] == {"path": default["path"], "sha256": default["sha256"]}
    assert status(result) == {"beats_baseline": True, "min_rows": True, "max_missing_rate": True,
                              "target_present": True, "group_gap": None}


@pytest.mark.parametrize("model, passed", [(0.55, True), (0.549, False), (0.5, False)])
def test_beating_the_baseline_by_the_margin(default, model, passed):
    result = gate.evaluate(default, facts(model_score=model))
    assert status(result)["beats_baseline"] is passed and result["passed"] is passed
    assert result["rules"][0]["limit"] == 0.55


@pytest.mark.parametrize("rmse, passed", [(8.9, True), (9.0, True), (9.1, False)])
def test_regression_needs_an_rmse_10_percent_below_the_baseline(default, rmse, passed):
    result = gate.evaluate(default, facts(task_type="regression", metric="rmse", baseline_model="dummy_regressor",
                                          model_score=rmse, baseline_score=10.0, classes=None))
    assert status(result)["beats_baseline"] is passed and result["rules"][0]["limit"] == 9.0


@pytest.mark.parametrize("changes, rule", [
    ({"model_score": None}, "beats_baseline"),
    ({"model_score": float("nan")}, "beats_baseline"),
    ({"rows_after_cleaning": 199}, "min_rows"),
    ({"missing_rate": 0.31, "missing_cells": 1550}, "max_missing_rate"),
    ({"target_missing": 3}, "target_present"),
    ({"target_column_present": False, "target_missing": None}, "target_present"),
    ({"classes_missing_in_test": ["yes"]}, "target_present"),
])
def test_each_rule_can_fail_the_gate(default, changes, rule):
    result = gate.evaluate(default, facts(**changes))
    assert result["passed"] is False and status(result)[rule] is False


def test_a_switched_off_rule_is_listed_but_does_not_count(default):
    off = with_rules(default, min_rows__enabled=False)
    result = gate.evaluate(off, facts(rows_after_cleaning=10))
    assert result["passed"] is True and status(result)["min_rows"] is None
    assert result["rules"][1]["detail"].startswith("off in the gate file")


def test_the_group_gap_rule_when_switched_on(default):
    on = with_rules(default, group_gap__enabled=True)
    gaps = {"roc_auc": 0.02, "f1_macro": 0.05, "balanced_accuracy": 0.12}
    assert status(gate.evaluate(on, facts()))["group_gap"] is None            # no sensitive attribute chosen
    assert status(gate.evaluate(on, facts(sensitive="SEX", group_gap=gaps)))["group_gap"] is False
    assert status(gate.evaluate(on, facts(sensitive="SEX", group_gap=gaps | {"balanced_accuracy": 0.1})))["group_gap"]
    assert status(gate.evaluate(on, facts(sensitive="SEX", group_gap={"balanced_accuracy": None})))["group_gap"] is False
    assert gate.evaluate(default, facts(sensitive="SEX", group_gap=gaps))["passed"] is True   # off by default


@pytest.mark.parametrize("change, message", [
    (lambda c: c["rules"].pop("min_rows"), "rules: exactly"),
    (lambda c: c["rules"].update(drift={"enabled": True}), "rules: exactly"),
    (lambda c: c["rules"]["min_rows"].update(value=0), "min_rows.value"),
    (lambda c: c["rules"]["min_rows"].update(enabled="yes"), "enabled: true or false"),
    (lambda c: c["rules"]["beats_baseline"]["margin"].pop("regression"), "one value for each"),
    (lambda c: c["rules"]["beats_baseline"]["margin"].update(binary=1.5), "margin.binary"),
    (lambda c: c["rules"]["group_gap"]["metric"].update(binary="accuracy"), "group_gap.metric.binary"),
    (lambda c: c["rules"]["max_missing_rate"].update(value=2), "max_missing_rate.value"),
    (lambda c: c.update(version=2), "version: 1"),
])
def test_a_malformed_gate_file_is_refused(default, change, message):
    config = copy.deepcopy(default["config"])
    change(config)
    with pytest.raises(gate.GateConfigError, match=message):
        gate.validate_config(config)


def test_gate_facts_are_measured_from_the_tables():
    clean = pd.DataFrame({"a": [1, None, 3, 4], "b": ["x", "y", None, None], "id": [1, 2, 3, 4],
                          "y": ["no", "yes", "no", "yes"]})
    state = {"task_type": "binary", "target": "y", "sensitive": None,
             "training": {"metrics": {"roc_auc": 0.9}, "baseline": {"roc_auc": 0.5}, "groups": None,
                          "schema": {"features": ["a", "b"]}}}
    f = gate.gate_facts(state, clean, clean.iloc[:2], clean.iloc[2:])
    assert f["missing_cells"] == 3 and f["missing_rate"] == 0.375 and f["features"] == 2   # id not read
    assert f["rows_after_cleaning"] == 4 and f["classes_missing_in_test"] == [] and f["model_score"] == 0.9
    f = gate.gate_facts(state, clean, clean.iloc[[0, 2]], clean.iloc[[1, 3]])
    assert f["classes_missing_in_train"] == ["yes"] and f["classes_missing_in_test"] == ["no"]
