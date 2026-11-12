"""The generic quality gate (pipeline/gate.py, configs/quality_gate.yaml)."""
import copy

import pandas as pd
import pytest

from pipeline import gate


@pytest.fixture(scope="module")
def default():
    return gate.load_gate()


SHA = gate.load_gate()["sha256"]


def robust(metric="roc_auc", clean=0.8, noise=0.78, missing=0.79, sha=None) -> dict:
    """What the train step measured (pipeline/robustness.py), under the gate file's settings."""
    from pipeline.robustness import drop

    return {"metric": metric, "clean_score": clean,
            "noise": None if noise is None else {"share_of_std": 0.1, "columns": ["a", "b"], "score": noise,
                                                 "drop": drop(metric, clean, noise)},
            "missing": None if missing is None else {"share": 0.1, "columns": ["b"], "score": missing,
                                                     "drop": drop(metric, clean, missing)},
            "settings": {"noise": 0.1, "missing": 0.1, "seed": 2026, "gate_sha256": sha or SHA}}


def production(score=0.79, **changes) -> dict:
    return {"family": "churn", "run_id": "agentic-20261110T191219Z-70d268", "model_sha256": "b" * 64,
            "metrics": {"roc_auc": score}, "score": score, "overlap_rows": 0} | changes


def facts(**changes) -> dict:
    base = {"task_type": "binary", "metric": "roc_auc", "baseline_model": "dummy_classifier", "model_score": 0.8,
            "baseline_score": 0.5, "rows_after_cleaning": 1000, "features": 5, "missing_cells": 50,
            "missing_rate": 0.01, "target_column_present": True, "target_missing": 0, "sensitive": None,
            "group_gap": {}, "classes": ["no", "yes"], "classes_missing_in_train": [], "classes_missing_in_test": [],
            "model_metrics": {"roc_auc": 0.8}, "test_rows": 200, "production": None, "robustness": robust(),
            "target_drift": None}
    return base | changes


def rule(result, name) -> dict:
    return next(r for r in result["rules"] if r["rule"] == name)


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
    assert rules["beats_baseline"]["margin"] == {"binary": 0.05, "multiclass": 0.05, "regression": 0.1}
    # Block P: the owner's values, fixed on 2026-11-12 before any result of these rules was seen
    assert rules["no_worse_than_production"] == {"enabled": True,
                                                 "margin": {"binary": 0.01, "multiclass": 0.01, "regression": 0.05}}
    # robustness: redefined by the owner after the Block P live tests (same day): each perturbed score
    # must still beat the baseline by the beats_baseline margin; no max_drop any more
    assert rules["robustness"] == {"enabled": True, "noise": 0.1, "missing": 0.1}
    assert rules["target_drift"] == {"enabled": False, "max_score": 0.1}       # measured and shown, not a floor
    assert rules["group_gap"] == {"enabled": True, "max_gap": 0.05,
                                  "metric": {"binary": "roc_auc", "multiclass": "roc_auc_macro", "regression": "rmse"}}
    assert list(rules) == list(gate.RULES)


def test_a_good_model_passes(default):
    result = gate.evaluate(default, facts())
    assert result["passed"] is True and result["gate"] == {"path": default["path"], "sha256": default["sha256"]}
    assert status(result) == {"beats_baseline": True, "no_worse_than_production": None, "robustness": True,
                              "min_rows": True, "max_missing_rate": True, "target_present": True, "group_gap": None,
                              "target_drift": None}
    assert rule(result, "no_worse_than_production")["detail"].startswith("not applicable: no model of this family")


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
    assert rule(result, "min_rows")["detail"].startswith("off in the gate file")


def test_the_group_gap_rule_on_the_main_metric(default):
    gaps = {"roc_auc": 0.06, "f1_macro": 0.01}
    assert status(gate.evaluate(default, facts()))["group_gap"] is None          # no sensitive attribute chosen
    assert status(gate.evaluate(default, facts(sensitive="SEX", group_gap=gaps)))["group_gap"] is False
    assert status(gate.evaluate(default, facts(sensitive="SEX", group_gap=gaps | {"roc_auc": 0.05})))["group_gap"]
    assert status(gate.evaluate(default, facts(sensitive="SEX", group_gap={"roc_auc": None})))["group_gap"] is False
    off = with_rules(default, group_gap__enabled=False)
    assert gate.evaluate(off, facts(sensitive="SEX", group_gap=gaps))["passed"] is True
    regression = facts(task_type="regression", metric="rmse", baseline_model="dummy_regressor", model_score=9.0,
                       baseline_score=20.0, classes=None, robustness=robust("rmse", 9.0, 9.5, None),
                       sensitive="season", group_gap={"rmse": 0.06})
    result = gate.evaluate(default, regression)
    assert status(result)["group_gap"] is False and "worst group relative to the best" in rule(result, "group_gap")["detail"]


def test_group_gaps_are_absolute_where_higher_is_better_and_relative_where_lower():
    groups = {"groups": {"F": {"rows": 90, "roc_auc": 0.8, "rmse": 10.0}, "M": {"rows": 80, "roc_auc": 0.74, "rmse": 12.0},
                         "X": {"rows": 3, "notes": ["fewer than 10 test rows: no metrics"]}}}
    assert gate._group_gaps(groups) == {"roc_auc": 0.06, "rmse": 0.2}
    assert gate._group_gaps(None) == {} and gate._group_gaps({"groups": {"F": {"rows": 9, "roc_auc": 0.7}}}) == {"roc_auc": None}


@pytest.mark.parametrize("score, passed", [(0.79, True), (0.81, True), (0.811, False)])
def test_no_worse_than_production_by_the_margin(default, score, passed):
    result = gate.evaluate(default, facts(model_score=0.8, production=production(score)))
    assert status(result)["no_worse_than_production"] is passed and result["passed"] is passed
    assert rule(result, "no_worse_than_production")["limit"] == round(score - 0.01, 6)
    assert "production model agentic-20261110T191219Z-70d268 (family churn) on the same 200 test rows" in \
        rule(result, "no_worse_than_production")["detail"]


@pytest.mark.parametrize("rmse, passed", [(10.5, True), (10.6, False)])
def test_regression_may_be_at_most_5_percent_above_production(default, rmse, passed):
    result = gate.evaluate(default, facts(task_type="regression", metric="rmse", baseline_model="dummy_regressor",
                                          model_score=rmse, baseline_score=20.0, classes=None,
                                          robustness=robust("rmse", rmse, rmse, None),
                                          production=production(10.0, metrics={"rmse": 10.0})))
    assert status(result)["no_worse_than_production"] is passed and rule(result, "no_worse_than_production")["limit"] == 10.5


def test_production_that_cannot_score_or_saw_the_test_rows(default):
    failed = gate.evaluate(default, facts(production=production(error="model refuses empty values in: age")))
    assert status(failed)["no_worse_than_production"] is None and failed["passed"] is True
    assert "could not score these test rows: model refuses empty values" in rule(failed, "no_worse_than_production")["detail"]
    seen = gate.evaluate(default, facts(production=production(overlap_rows=37)))
    assert "37 of these 200 test rows were in the production model's training rows, so its score is optimistic" in \
        rule(seen, "no_worse_than_production")["detail"]


@pytest.mark.parametrize("noise, missing, passed", [(0.76, 0.79, True), (0.55, 0.79, True), (0.549, 0.79, False),
                                                   (0.8, 0.5, False)])
def test_robustness_each_perturbed_score_must_still_beat_the_baseline(default, noise, missing, passed):
    result = gate.evaluate(default, facts(robustness=robust(noise=noise, missing=missing)))
    measured = rule(result, "robustness")
    assert status(result)["robustness"] is passed and measured["limit"] == 0.55      # baseline 0.5 + margin 0.05
    assert "must still beat the dummy_classifier baseline 0.5 by the beats_baseline margin" in measured["detail"]
    assert measured["value"] == min(noise, missing)                                   # the worst perturbed score


def test_robustness_with_a_perturbed_score_not_computed_fails(default):
    uncomputed = robust()
    uncomputed["noise"] |= {"score": None, "drop": None}
    result = gate.evaluate(default, facts(robustness=uncomputed))
    assert status(result)["robustness"] is False and rule(result, "robustness")["value"] is None
    only_blanks = gate.evaluate(default, facts(robustness=robust(noise=None, missing=0.79)))   # no numeric feature
    assert status(only_blanks)["robustness"] is True


def test_robustness_for_a_regression_uses_the_baselines_rmse_bar_and_shows_the_rise(default):
    base = dict(task_type="regression", metric="rmse", baseline_model="dummy_regressor", model_score=41.2,
                baseline_score=186.0, classes=None)
    # Bike Sharing, live test run 0b8eb5: RMSE 41.2 rose by 92% under noise, still far below the baseline's bar
    ok = gate.evaluate(default, facts(**base, robustness=robust("rmse", 41.2, 79.18, 78.36)))
    measured = rule(ok, "robustness")
    assert status(ok)["robustness"] is True and measured["limit"] == 167.4 and measured["value"] == 79.18
    assert "(92.1845% higher)" in measured["detail"] and "at most 167.4 needed (10.0% below the baseline)" in measured["detail"]
    failed = gate.evaluate(default, facts(**base, robustness=robust("rmse", 41.2, 167.5, 78.36)))
    assert status(failed)["robustness"] is False and failed["passed"] is False


def test_robustness_without_a_baseline_score_fails(default):
    result = gate.evaluate(default, facts(baseline_score=None))
    assert status(result)["robustness"] is False and "baseline score could not be computed" in rule(result, "robustness")["detail"]


def test_robustness_not_measured_or_measured_under_another_gate_file_fails(default):
    assert status(gate.evaluate(default, facts(robustness=None)))["robustness"] is False
    other = gate.evaluate(default, facts(robustness=robust(sha="c" * 64)))
    assert status(other)["robustness"] is False and "another gate file" in rule(other, "robustness")["detail"]
    nothing = gate.evaluate(default, facts(robustness=robust(noise=None, missing=None)))
    assert status(nothing)["robustness"] is None and "not applicable" in rule(nothing, "robustness")["detail"]


def test_target_drift_is_shown_when_off_and_a_floor_when_switched_on(default):
    drift = {"reference_run": "agentic-20261110T191219Z-70d268", "method": "jensenshannon", "score": 0.23}
    off = gate.evaluate(default, facts(target_drift=drift))
    assert off["passed"] is True and status(off)["target_drift"] is None
    assert rule(off, "target_drift")["detail"].startswith("off in the gate file (jensenshannon between the target")
    assert rule(off, "target_drift")["value"] == 0.23                             # measured all the same
    on = with_rules(default, target_drift__enabled=True)
    assert status(gate.evaluate(on, facts(target_drift=drift)))["target_drift"] is False
    assert status(gate.evaluate(on, facts(target_drift=drift | {"score": 0.1})))["target_drift"] is True
    assert status(gate.evaluate(on, facts()))["target_drift"] is None             # a new family: not applicable


@pytest.mark.parametrize("change, message", [
    (lambda c: c["rules"].pop("min_rows"), "rules: exactly"),
    (lambda c: c["rules"].update(drift={"enabled": True}), "rules: exactly"),
    (lambda c: c["rules"]["min_rows"].update(value=0), "min_rows.value"),
    (lambda c: c["rules"]["min_rows"].update(enabled="yes"), "enabled: true or false"),
    (lambda c: c["rules"]["beats_baseline"]["margin"].pop("regression"), "one value for each"),
    (lambda c: c["rules"]["beats_baseline"]["margin"].update(binary=1.5), "margin.binary"),
    (lambda c: c["rules"]["group_gap"]["metric"].update(binary="accuracy"), "group_gap.metric.binary"),
    (lambda c: c["rules"]["max_missing_rate"].update(value=2), "max_missing_rate.value"),
    (lambda c: c["rules"]["no_worse_than_production"]["margin"].update(regression=1), "no_worse_than_production.margin"),
    (lambda c: c["rules"]["robustness"].update(noise=0), "robustness.noise"),
    (lambda c: c["rules"]["robustness"].update(missing=1), "robustness.missing"),
    (lambda c: c["rules"]["robustness"].update(max_drop={"binary": 0.05}), "robustness: expected the keys"),
    (lambda c: c["rules"]["target_drift"].update(max_score=0), "target_drift.max_score"),
    (lambda c: c["rules"]["target_drift"].pop("max_score"), "target_drift: expected the keys"),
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
    assert f["production"] is None and f["target_drift"] is None and f["robustness"] is None and f["test_rows"] == 2
    f = gate.gate_facts(state, clean, clean, clean, production={"run_id": "r"}, drift={"score": 0.0})
    assert f["production"] == {"run_id": "r"} and f["target_drift"] == {"score": 0.0} and f["model_metrics"] == {"roc_auc": 0.9}


@pytest.mark.parametrize("metric, candidate, score, words", [
    ("roc_auc", 0.982, 0.986583, "The candidate is worse than production model R on roc_auc by 0.004583 "
                                 "(0.982 against 0.986583; higher is better)."),   # the breast cancer live run
    ("roc_auc", 0.99, 0.98, "The candidate is better than production model R on roc_auc by 0.01 (0.99 against 0.98; "
                            "higher is better)."),
    ("rmse", 41.2, 40.0, "The candidate is worse than production model R on rmse by 1.2 (41.2 against 40.0; "
                         "lower is better)."),
    ("rmse", 39.5, 40.0, "The candidate is better than production model R on rmse by 0.5 (39.5 against 40.0; "
                         "lower is better)."),
    ("roc_auc", 0.9, 0.9, "The candidate equals production model R on roc_auc (0.9)."),
])
def test_the_comparison_with_production_is_said_by_the_code(metric, candidate, score, words):
    compared = gate.versus_production(metric, candidate, {"run_id": "R", "score": score})
    assert compared["sentence"] == words and compared["difference"] == round(candidate - score, 6)
    assert gate.versus_production(metric, candidate, None) is None                       # a new family
    assert gate.versus_production(metric, candidate, {"run_id": "R", "error": "cannot score"}) is None


def test_the_comparison_opens_the_rules_detail(default):
    measured = facts(model_score=0.982, production=production(0.986583))
    measured["versus_production"] = gate.versus_production("roc_auc", 0.982, measured["production"])
    detail = rule(gate.evaluate(default, measured), "no_worse_than_production")["detail"]
    assert detail.startswith("The candidate is worse than production model agentic-20261110T191219Z-70d268 on roc_auc "
                             "by 0.004583")
