"""Unit tests (no network) for the quality gate (tools/quality_gate.py) and its
config (configs/quality_gate.yaml).

Data-stage tests run each fault scenario with its real parameters from
experiments/datasets.yaml on synthetic data, so they also pin down which rule
is expected to stop which fault (experiments/scenarios.md), under the study gate
and under the ablation that enables the group-distribution rule.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import CANONICAL_COLUMNS, load_config
from tools.quality_gate import GATE_PATH, RULE_PARAMS, GateConfigError, evaluate_data, evaluate_qa, load_gate

ROOT = Path(__file__).resolve().parent.parent
GATE = load_gate()
ABLATION_PATH = ROOT / "configs" / "ablations" / "group_distribution_on.yaml"
ALL_ON = load_gate(ABLATION_PATH)
# Off in the study gate on purpose: the biased sample is the failure it does not
# anticipate (experiments/scenarios.md). The ablation above switches it on.
OFF_IN_STUDY_GATE = {"group_distribution"}
TARGET, SENSITIVE = GATE["target"], GATE["sensitive_feature"]
SCENARIOS = load_config()["scenarios"]
N = 6000


def make_table(n: int = N, seed: int = 0) -> pd.DataFrame:
    """Synthetic canonical table: right schema, codes and class balance."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(-2, 9, n) for c in CANONICAL_COLUMNS})
    df["id"] = np.arange(1, n + 1)
    df["limit_bal"] = rng.integers(10_000, 800_000, n)
    df["age"] = rng.integers(21, 79, n)
    df[SENSITIVE] = rng.choice([1, 2], n, p=[0.4, 0.6])
    df[TARGET] = rng.choice([0, 1], n, p=[0.7788, 0.2212])
    return df.astype("int64")


def statuses(result: dict) -> dict[str, str]:
    return {r["rule"]: r["status"] for r in result["rules"]}


def with_rules(enabled: dict[str, bool]) -> dict:
    gate = copy.deepcopy(GATE)
    for stage in gate["stages"].values():
        for name, on in enabled.items():
            if name in stage:
                stage[name]["enabled"] = on
    return gate


# --- config -----------------------------------------------------------------------

def test_config_is_valid_complete_and_hashed():
    assert GATE["sha256"] and len(GATE["sha256"]) == 64
    for stage, rules in RULE_PARAMS.items():
        assert set(GATE["stages"][stage]) == set(rules)
    off = {name for rules in GATE["stages"].values() for name, p in rules.items() if not p["enabled"]}
    assert off == OFF_IN_STUDY_GATE, "study gate: every rule on except the deliberate miss"
    assert GATE["stages"]["data"]["required_schema"]["columns"] == CANONICAL_COLUMNS


def test_ablation_differs_from_the_study_gate_only_by_the_group_rule():
    expected = copy.deepcopy(GATE)
    expected["stages"]["data"]["group_distribution"]["enabled"] = True
    assert {k: v for k, v in ALL_ON.items() if k != "sha256"} == {k: v for k, v in expected.items() if k != "sha256"}
    assert ALL_ON["sha256"] != GATE["sha256"]
    assert all(p["enabled"] for rules in ALL_ON["stages"].values() for p in rules.values())


def test_reference_values_match_the_canonical_table():
    manifest = ROOT / "experiments" / "manifests" / "datasets.json"
    if not manifest.exists():
        pytest.skip("experiments/manifests/datasets.json not built")
    canonical = json.loads(manifest.read_text())["canonical"]
    assert GATE["reference"]["positive_rate"] == canonical["positive_rate"]
    assert GATE["reference"]["sensitive_share"] == {int(g): v for g, v in canonical["sensitive_share"].items()}


@pytest.mark.parametrize("edit, message", [
    (lambda g: g["stages"]["data"].pop("max_missing_ratio"), "rules must be exactly"),
    (lambda g: g["stages"]["data"].update(min_rows={"enabled": True}), "rules must be exactly"),
    (lambda g: g["stages"]["qa"]["min_roc_auc"].pop("enabled"), "enabled"),
    (lambda g: g["stages"]["qa"]["min_roc_auc"].update(enabled="no"), "enabled"),
    (lambda g: g["stages"]["qa"]["min_roc_auc"].update(treshold=0.8), "parameters must be exactly"),
    (lambda g: g["stages"]["qa"]["max_fairness_gap"].update(metric="accuracy"), "metric"),
    (lambda g: g["reference"].pop("positive_rate"), "positive_rate"),
    (lambda g: g["reference"].update(sensitive_share={1: "0.4"}), "sensitive_share"),
])
def test_invalid_configs_are_rejected(tmp_path, edit, message):
    import yaml

    gate = yaml.safe_load(GATE_PATH.read_text())
    edit(gate)
    path = tmp_path / "gate.yaml"
    path.write_text(yaml.safe_dump(gate))
    with pytest.raises(GateConfigError, match=message):
        load_gate(path)


# --- data stage ---------------------------------------------------------------------

def test_clean_data_passes_every_rule():
    result = evaluate_data(make_table(), ALL_ON)
    assert result["passed"] and set(statuses(result).values()) == {"pass"}
    assert result["gate_sha256"] == ALL_ON["sha256"]
    json.dumps(result)  # recorded as is in the run record


@pytest.mark.parametrize("gate", ["study", "ablation"])
@pytest.mark.parametrize("scenario, failing", [
    ("fault-missing-values", {"max_missing_ratio"}),
    ("fault-duplicates", {"max_duplicate_ratio"}),
    ("fault-schema-change", {"required_schema"}),
    ("fault-label-shift", {"label_distribution"}),
    ("fault-biased-sample", {"group_distribution"}),  # only when that rule is on
])
def test_each_fault_fails_exactly_its_data_rule(gate, scenario, failing):
    gate = GATE if gate == "study" else ALL_ON
    failing = {r for r in failing if gate["stages"]["data"][r]["enabled"]}
    faulty = apply_scenario(make_table(), SCENARIOS[scenario], TARGET, SENSITIVE)
    result = evaluate_data(faulty, gate)
    assert {r for r, s in statuses(result).items() if s == "fail"} == failing
    assert result["passed"] == (not failing)


def test_group_rule_reports_shares_and_needs_the_column():
    faulty = apply_scenario(make_table(), SCENARIOS["fault-biased-sample"], TARGET, SENSITIVE)
    rule = next(r for r in evaluate_data(faulty, ALL_ON)["rules"] if r["rule"] == "group_distribution")
    assert rule["status"] == "fail" and rule["value"] > ALL_ON["stages"]["data"]["group_distribution"]["max_abs_diff"]
    male_share = (faulty[SENSITIVE] == 1).mean()
    assert rule["detail"].startswith(f"sex shares 1: {male_share:.4f}, 2: {1 - male_share:.4f} vs reference 1: 0.3963")
    no_column = evaluate_data(make_table().drop(columns=SENSITIVE), ALL_ON)
    assert statuses(no_column)["group_distribution"] == "fail"


def test_schema_rule_reports_types_and_unknown_codes():
    df = make_table().astype({"age": "float64"})
    df.loc[0, SENSITIVE] = 3
    rule = evaluate_data(df, GATE)["rules"][0]
    assert rule["status"] == "fail"
    assert "not integer: ['age']" in rule["detail"] and "sex" in rule["detail"]


def test_empty_upload_fails():
    result = evaluate_data(make_table().iloc[0:0], GATE)
    assert not result["passed"]
    assert statuses(result)["max_missing_ratio"] == "fail"


def test_disabled_rule_is_skipped_not_dropped():
    faulty = apply_scenario(make_table(), SCENARIOS["fault-label-shift"], TARGET, SENSITIVE)
    result = evaluate_data(faulty, with_rules({"label_distribution": False}))
    assert result["passed"]
    assert statuses(result)["label_distribution"] == "skipped"
    assert len(result["rules"]) == len(RULE_PARAMS["data"])


# --- QA stage -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def holdout():
    return make_table(n=4000, seed=1)


def scores(holdout, signal: float, seed: int = 0, group_shift: float = 0.0) -> np.ndarray:
    """Probabilities with a tunable link to the label (and optionally to the group)."""
    rng = np.random.default_rng(seed)
    logit = signal * (holdout[TARGET].to_numpy() - 0.5) + rng.normal(0, 1, len(holdout)) - 1.2
    logit += group_shift * (holdout[SENSITIVE].to_numpy() == 1)
    return 1 / (1 + np.exp(-logit))


def labels(rate: float, n: int, seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).choice([0, 1], n, p=[1 - rate, rate]))


def perturbed(holdout, signal: float = 2.0, seed: int = 0) -> dict:
    """Scores on 'perturbed' inputs: same signal and seed as the candidate, plus small noise."""
    rng = np.random.default_rng(seed + 100)
    base = scores(holdout, signal, seed)
    return {"noise": np.clip(base + rng.normal(0, 0.01, len(base)), 0, 1), "same": base}


ONLY_ONE_RULE = {"target_drift": False, "max_robustness_drop": False}


def test_good_candidate_passes(holdout):
    result = evaluate_qa(GATE, holdout=holdout, candidate_score=scores(holdout, 2.0),
                         production_score=scores(holdout, 2.0, seed=1),
                         training_labels=labels(0.2212, 12_000, 2), reference_labels=labels(0.2212, 30_000, 3),
                         perturbed_scores=perturbed(holdout))
    assert result["passed"], result
    json.dumps(result)


def test_weak_candidate_and_regression_fail(holdout):
    result = evaluate_qa(GATE, holdout=holdout, candidate_score=scores(holdout, 0.3),
                         production_score=scores(holdout, 2.0),
                         training_labels=labels(0.2212, 12_000, 2), reference_labels=labels(0.2212, 30_000, 3),
                         perturbed_scores=perturbed(holdout, 0.3))
    assert statuses(result) == {"min_roc_auc": "fail", "max_auc_regression": "fail",
                                "max_fairness_gap": "pass", "target_drift": "pass", "max_robustness_drop": "pass"}


def test_first_model_has_no_regression_check(holdout):
    result = evaluate_qa(with_rules(ONLY_ONE_RULE), holdout=holdout, candidate_score=scores(holdout, 2.0))
    rule = result["rules"][1]
    assert rule["status"] == "pass" and "no production model" in rule["detail"]


def test_group_dependent_scores_fail_fairness(holdout):
    result = evaluate_qa(with_rules(ONLY_ONE_RULE), holdout=holdout,
                         candidate_score=scores(holdout, 2.0, group_shift=2.0))
    assert statuses(result)["max_fairness_gap"] == "fail"


def test_fragile_candidate_fails_robustness(holdout):
    candidate = scores(holdout, 2.0)
    fragile = {"noise": scores(holdout, 2.0, seed=0) * 0.5 + np.random.default_rng(5).random(len(holdout)) * 0.5}
    result = evaluate_qa(with_rules({"target_drift": False}), holdout=holdout, candidate_score=candidate,
                         perturbed_scores=perturbed(holdout) | fragile)
    rule = next(r for r in result["rules"] if r["rule"] == "max_robustness_drop")
    threshold = GATE["stages"]["qa"]["max_robustness_drop"]["threshold"]
    assert rule["status"] == "fail" and rule["value"] > threshold and rule["detail"].startswith(
        "largest ROC AUC drop on perturbed holdout copies: noise (")
    robust = evaluate_qa(with_rules({"target_drift": False}), holdout=holdout, candidate_score=candidate,
                         perturbed_scores=perturbed(holdout))
    assert statuses(robust)["max_robustness_drop"] == "pass"


def test_robustness_needs_perturbed_scores_while_enabled(holdout):
    with pytest.raises(ValueError, match="perturbed_scores"):
        evaluate_qa(with_rules({"target_drift": False}), holdout=holdout, candidate_score=scores(holdout, 2.0))


def test_label_shift_fails_target_drift(holdout):
    result = evaluate_qa(GATE, holdout=holdout, candidate_score=scores(holdout, 2.0),
                         training_labels=labels(0.5, 10_000, 2), reference_labels=labels(0.2212, 30_000, 3),
                         perturbed_scores=perturbed(holdout))
    drift = result["rules"][3]
    assert drift["status"] == "fail" and drift["value"] > GATE["stages"]["qa"]["target_drift"]["threshold"]
    assert not result["passed"]


def test_target_drift_needs_labels_while_enabled(holdout):
    with pytest.raises(ValueError, match="training_labels"):
        evaluate_qa(GATE, holdout=holdout, candidate_score=scores(holdout, 2.0))
