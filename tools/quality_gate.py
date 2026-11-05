"""Quality gate shared by both pipelines, defined in configs/phase5/quality_gate.yaml (the Phase 5 study gate).

    gate = load_gate()
    evaluate_data(upload_df, gate)                       # data step
    evaluate_qa(gate, holdout=..., candidate_score=...,  # QA step
                production_score=..., training_labels=..., reference_labels=...,
                perturbed_scores=...)

Each call returns a JSON-serialisable result: the stage, whether it passed, the
gate file's SHA-256 and one entry per rule with status "pass", "fail" or
"skipped" (disabled in the YAML). A rule that cannot be evaluated on the data
(e.g. its column is missing) fails: the gate never passes by default.

The checks are plain pandas / scikit-learn / fairlearn / Evidently calls, so the
definition of every rule is exactly what the code below computes.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

# The Phase 5 study gate (credit dataset), moved unchanged (same SHA-256) in Block L; the
# generic gate of the new pipeline is pipeline/gate.py with configs/quality_gate.yaml.
GATE_PATH = Path(__file__).resolve().parent.parent / "configs" / "phase5" / "quality_gate.yaml"

# Parameters every rule needs, besides `enabled`. Unknown rules or parameters are
# rejected, so a typo cannot switch a rule off or leave a threshold unused.
RULE_PARAMS = {
    "data": {
        "required_schema": {"columns", "allowed_values"},
        "max_missing_ratio": {"threshold"},
        "max_duplicate_ratio": {"threshold"},
        "label_distribution": {"max_abs_diff"},
        "group_distribution": {"max_abs_diff"},
    },
    "qa": {
        "min_roc_auc": {"threshold"},
        "max_auc_regression": {"threshold"},
        "max_fairness_gap": {"metric", "decision_threshold", "threshold"},
        "target_drift": {"method", "threshold"},
        "max_robustness_drop": {"threshold"},
    },
}
FAIRNESS_METRICS = {"equalized_odds_difference", "demographic_parity_difference"}


class GateConfigError(ValueError):
    """configs/phase5/quality_gate.yaml is incomplete or contains unknown entries."""


def load_gate(path: Path = GATE_PATH) -> dict:
    """Parsed and validated gate config, with the file's SHA-256 under "sha256"."""
    raw = Path(path).read_bytes()
    gate = yaml.safe_load(raw)
    _validate(gate)
    return gate | {"sha256": hashlib.sha256(raw).hexdigest()}


def _validate(gate: dict) -> None:
    for key in ("target", "sensitive_feature", "reference", "stages"):
        if key not in gate:
            raise GateConfigError(f"missing top-level key {key!r}")
    if not isinstance(gate["reference"].get("positive_rate"), (int, float)):
        raise GateConfigError("reference.positive_rate must be a number")
    share = gate["reference"].get("sensitive_share")
    if not isinstance(share, dict) or not share or not all(isinstance(v, (int, float)) for v in share.values()):
        raise GateConfigError("reference.sensitive_share must map each group code to a number")
    if set(gate["stages"]) != set(RULE_PARAMS):
        raise GateConfigError(f"stages must be exactly {sorted(RULE_PARAMS)}, got {sorted(gate['stages'])}")
    for stage, rules in gate["stages"].items():
        if set(rules) != set(RULE_PARAMS[stage]):
            raise GateConfigError(f"{stage}: rules must be exactly {sorted(RULE_PARAMS[stage])}, "
                                  f"got {sorted(rules)} (disable a rule with enabled: false)")
        for name, params in rules.items():
            if not isinstance(params.get("enabled"), bool):
                raise GateConfigError(f"{stage}.{name}: `enabled` must be true or false")
            if set(params) - {"enabled"} != RULE_PARAMS[stage][name]:
                raise GateConfigError(f"{stage}.{name}: parameters must be exactly "
                                      f"{sorted(RULE_PARAMS[stage][name])}, got {sorted(set(params) - {'enabled'})}")
    if gate["stages"]["qa"]["max_fairness_gap"]["metric"] not in FAIRNESS_METRICS:
        raise GateConfigError(f"qa.max_fairness_gap.metric must be one of {sorted(FAIRNESS_METRICS)}")


def _r(x) -> float:
    return round(float(x), 4)


def _result(status: bool, value=None, threshold=None, detail: str = "") -> dict:
    return {"status": "pass" if status else "fail", "value": value, "threshold": threshold, "detail": detail}


def _run(stage: str, gate: dict, checks: dict) -> dict:
    rules = []
    for name, params in gate["stages"][stage].items():
        if not params["enabled"]:
            outcome = {"status": "skipped", "value": None, "threshold": None, "detail": "disabled in the gate config"}
        else:
            outcome = checks[name](params)
        rules.append({"rule": name} | outcome)
    return {
        "stage": stage,
        "passed": all(r["status"] != "fail" for r in rules),
        "gate_sha256": gate["sha256"],
        "rules": rules,
    }


# --- data stage ---------------------------------------------------------------------

def evaluate_data(df: pd.DataFrame, gate: dict) -> dict:
    """Data-stage rules on an incoming dataset, before any cleaning."""
    target, sensitive = gate["target"], gate["sensitive_feature"]

    def required_schema(p):
        expected = p["columns"]
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        not_int = [c for c in expected if c in df.columns and not pd.api.types.is_integer_dtype(df[c])]
        bad_codes = {c: sorted(set(df[c].dropna().unique().tolist()) - set(allowed))
                     for c, allowed in p["allowed_values"].items() if c in df.columns}
        bad_codes = {c: v for c, v in bad_codes.items() if v}
        problems = [f"{label}: {items}" for label, items in
                    (("missing", missing), ("unexpected", extra), ("not integer", not_int), ("unknown codes", bad_codes))
                    if items]
        return _result(not problems, len(problems), 0, "; ".join(problems) or "schema matches")

    def max_missing_ratio(p):
        if df.empty:
            return _result(False, None, p["threshold"], "no rows")
        ratios = df.isna().mean()
        over = {c: _r(v) for c, v in ratios.items() if v > p["threshold"]}
        return _result(not over, _r(ratios.max()), p["threshold"],
                       f"columns above threshold: {over}" if over else "no column above threshold")

    def max_duplicate_ratio(p):
        if df.empty:
            return _result(False, None, p["threshold"], "no rows")
        dup = df.duplicated()
        ratio = dup.mean()
        return _result(ratio <= p["threshold"], _r(ratio), p["threshold"],
                       f"{int(dup.sum())} of {len(df)} rows repeat an earlier row")

    def label_distribution(p):
        ref = gate["reference"]["positive_rate"]
        if target not in df.columns or df[target].dropna().empty:
            return _result(False, None, p["max_abs_diff"], f"no values for {target}")
        rate = df[target].mean()
        diff = abs(rate - ref)
        return _result(diff <= p["max_abs_diff"], _r(rate), p["max_abs_diff"],
                       f"positive rate {rate:.4f} vs reference {ref:.4f} (difference {diff:.4f})")

    def group_distribution(p):
        ref = gate["reference"]["sensitive_share"]
        if sensitive not in df.columns or df[sensitive].dropna().empty:
            return _result(False, None, p["max_abs_diff"], f"no values for {sensitive}")
        shares = df[sensitive].value_counts(normalize=True)
        groups = sorted(set(ref) | set(shares.index))  # a group absent on either side counts as share 0
        diff = max(abs(shares.get(g, 0.0) - ref.get(g, 0.0)) for g in groups)
        observed = ", ".join(f"{g}: {shares.get(g, 0.0):.4f}" for g in groups)
        expected = ", ".join(f"{g}: {ref.get(g, 0.0):.4f}" for g in groups)
        return _result(diff <= p["max_abs_diff"], _r(diff), p["max_abs_diff"],
                       f"{sensitive} shares {observed} vs reference {expected} (largest difference {diff:.4f})")

    return _run("data", gate, {
        "required_schema": required_schema,
        "max_missing_ratio": max_missing_ratio,
        "max_duplicate_ratio": max_duplicate_ratio,
        "label_distribution": label_distribution,
        "group_distribution": group_distribution,
    })


# --- QA stage -------------------------------------------------------------------------

def evaluate_qa(gate: dict, *, holdout: pd.DataFrame, candidate_score, production_score=None,
                training_labels: pd.Series | None = None, reference_labels: pd.Series | None = None,
                perturbed_scores: dict | None = None) -> dict:
    """QA-stage rules for a trained candidate.

    holdout: the fixed holdout table (target and sensitive feature are read from it).
    candidate_score / production_score: predicted default probabilities on the holdout rows,
        in the same order; production_score is None when no model is in production yet.
    training_labels / reference_labels: the label column of the candidate's training data and
        of the canonical reference table, for target drift (required while that rule is enabled).
    perturbed_scores: {perturbation name: candidate scores on that perturbed copy of the holdout}
        (tools/evaluation.py perturbed_scores; required while max_robustness_drop is enabled).
    """
    y = holdout[gate["target"]].to_numpy()
    groups = holdout[gate["sensitive_feature"]].to_numpy()
    candidate_auc = roc_auc_score(y, candidate_score)

    def min_roc_auc(p):
        return _result(candidate_auc >= p["threshold"], _r(candidate_auc), p["threshold"],
                       f"candidate ROC AUC {candidate_auc:.4f} on {len(y)} holdout rows")

    def max_auc_regression(p):
        if production_score is None:
            return _result(True, None, p["threshold"], "no production model to compare with")
        production_auc = roc_auc_score(y, production_score)
        drop = production_auc - candidate_auc
        return _result(drop <= p["threshold"], _r(drop), p["threshold"],
                       f"production {production_auc:.4f}, candidate {candidate_auc:.4f}")

    def max_fairness_gap(p):
        import fairlearn.metrics

        predicted = (np.asarray(candidate_score) >= p["decision_threshold"]).astype(int)
        gap = getattr(fairlearn.metrics, p["metric"])(y, predicted, sensitive_features=groups)
        return _result(gap <= p["threshold"], _r(gap), p["threshold"],
                       f"{p['metric']} across {gate['sensitive_feature']} at score >= {p['decision_threshold']}")

    def target_drift(p):
        if training_labels is None or reference_labels is None:
            raise ValueError("target_drift is enabled: pass training_labels and reference_labels")
        score, status = label_drift(training_labels, reference_labels, p["method"], p["threshold"])
        return _result(status == "SUCCESS", _r(score), p["threshold"],
                       f"Evidently {p['method']} on {gate['target']}, training data vs reference: test {status}")

    def max_robustness_drop(p):
        if not perturbed_scores:
            raise ValueError("max_robustness_drop is enabled: pass perturbed_scores")
        drops = {name: candidate_auc - roc_auc_score(y, scores) for name, scores in perturbed_scores.items()}
        worst = max(drops, key=drops.get)
        listed = ", ".join(f"{name} {drop:+.4f}" for name, drop in drops.items())
        return _result(drops[worst] <= p["threshold"], _r(drops[worst]), p["threshold"],
                       f"largest ROC AUC drop on perturbed holdout copies: {worst} ({listed})")

    return _run("qa", gate, {
        "min_roc_auc": min_roc_auc,
        "max_auc_regression": max_auc_regression,
        "max_fairness_gap": max_fairness_gap,
        "target_drift": target_drift,
        "max_robustness_drop": max_robustness_drop,
    })


def label_drift(current: pd.Series, reference: pd.Series, method: str, threshold: float) -> tuple[float, str]:
    """(drift score, Evidently test status) for a label column.

    The status is Evidently's own ValueDrift verdict ("SUCCESS" = no drift), so the
    direction of the threshold is right for any method. Anything else, including
    "ERROR", fails the rule.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    column = "label"
    definition = DataDefinition(categorical_columns=[column])

    def dataset(s):
        return Dataset.from_pandas(pd.DataFrame({column: s.dropna().to_numpy()}), data_definition=definition)

    snapshot = Report([ValueDrift(column=column, method=method, threshold=threshold)], include_tests=True).run(
        current_data=dataset(current), reference_data=dataset(reference))
    result = snapshot.dict()
    (test,) = result["tests"]
    return float(result["metrics"][0]["value"]), getattr(test["status"], "value", test["status"])  # str enum
