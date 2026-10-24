"""QA evaluation tools shared by both pipelines: performance, fairness, robustness,
comparison with production, and drift reports. Everything here is evidence; the
pass/fail rules live in the quality gate (tools/quality_gate.py, configs/), which
these functions never read, so their output can be shown to the agents as is.

    performance(y, scores)                       # threshold-free and at score >= 0.5
    fairness(y, scores, groups)                  # Fairlearn, per sex group
    perturbed_scores(model, holdout)             # scores on perturbed copies of the holdout
    robustness(y, scores, perturbed)             # what those perturbations do to AUC and decisions
    compare(y, groups, candidate, production)    # candidate vs the production model
    drift_report(current, reference)             # Evidently, (summary, HTML)
    target_drift_report(current, reference)      # Evidently, label only, (summary, HTML)
"""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from tools.data import ID, SENSITIVE, TARGET
from tools.run_record import check_run_id
from tools.storage import json_bytes, put_versioned
from tools.training import predict_scores

# Operating point for every threshold metric: a score >= 0.5 is a predicted default.
DECISION_THRESHOLD = 0.5

MONEY_COLUMNS = ["limit_bal"] + [f"bill_amt{i}" for i in range(1, 7)] + [f"pay_amt{i}" for i in range(1, 7)]
PAY_STATUS_COLUMNS = [f"pay_{i}" for i in range(1, 7)]
CATEGORICAL_COLUMNS = [SENSITIVE, "education", "marriage", TARGET] + PAY_STATUS_COLUMNS
ROBUSTNESS_SEED = 2029

# QA writes its reports here; the registry reads them back (listing allowed only under qa/).
REPORTS_BUCKET = "reports"
REPORT_FILES = {  # kind -> file name, content type
    "evaluation": ("evaluation.json", "application/json"),
    "qa_gate": ("gate.json", "application/json"),
    "data_drift_report": ("data_drift.html", "text/html"),
    "target_drift_report": ("target_drift.html", "text/html"),
}

# Perturbations of the holdout inputs (labels unchanged). Each is plausible input noise
# that should not change a sound model's ranking much:
PERTURBATIONS = {
    # amounts misreported by a few percent: each money cell times (1 + N(0, 0.05))
    "amount_noise_5pct": {"kind": "amount_noise", "sigma": 0.05},
    # stronger version of the same
    "amount_noise_20pct": {"kind": "amount_noise", "sigma": 0.20},
    # repayment status off by one month for 10% of the rows (all six pay_* columns,
    # direction random, kept within the observed range -2..8)
    "pay_status_shift_10pct": {"kind": "pay_status_shift", "fraction": 0.10},
}


def _r(x) -> float | None:
    """Rounded float for JSON; NaN (e.g. a metric undefined for one group) becomes None."""
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def _predicted(scores) -> np.ndarray:
    return (np.asarray(scores) >= DECISION_THRESHOLD).astype(int)


def performance(y, scores) -> dict:
    y, scores = np.asarray(y), np.asarray(scores)
    pred = _predicted(scores)
    return {
        "rows": len(y),
        "base_rate": _r(y.mean()),
        "roc_auc": _r(roc_auc_score(y, scores)),
        "pr_auc": _r(average_precision_score(y, scores)),
        "brier": _r(brier_score_loss(y, scores)),
        "log_loss": _r(log_loss(y, scores, labels=[0, 1])),
        "mean_score": _r(scores.mean()),
        "decision_threshold": DECISION_THRESHOLD,
        "predicted_positive_rate": _r(pred.mean()),
        "accuracy": _r(accuracy_score(y, pred)),
        "precision": _r(precision_score(y, pred, zero_division=0)),
        "recall": _r(recall_score(y, pred, zero_division=0)),
        "f1": _r(f1_score(y, pred, zero_division=0)),
    }


def fairness(y, scores, groups) -> dict:
    """Per-group metrics and gaps across the sensitive feature (Fairlearn)."""
    from fairlearn.metrics import (
        MetricFrame,
        demographic_parity_difference,
        equalized_odds_difference,
        false_positive_rate,
        selection_rate,
        true_positive_rate,
    )

    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    pred = _predicted(scores)
    by_decision = MetricFrame(
        metrics={"selection_rate": selection_rate, "true_positive_rate": true_positive_rate,
                 "false_positive_rate": false_positive_rate},
        y_true=y, y_pred=pred, sensitive_features=groups)

    def auc_or_nan(t, s):
        return roc_auc_score(t, s) if len(set(t)) == 2 else float("nan")

    by_score = MetricFrame(metrics={"roc_auc": auc_or_nan}, y_true=y, y_pred=scores, sensitive_features=groups)
    per_group = {}
    for g in sorted(set(groups.tolist())):
        mask = groups == g
        per_group[str(g)] = {
            "rows": int(mask.sum()),
            "base_rate": _r(y[mask].mean()),
            **{m: _r(by_decision.by_group.loc[g, m]) for m in by_decision.by_group.columns},
            "roc_auc": _r(by_score.by_group.loc[g, "roc_auc"]),
        }
    aucs = [v["roc_auc"] for v in per_group.values() if v["roc_auc"] is not None]
    return {
        "sensitive_feature": SENSITIVE,
        "decision_threshold": DECISION_THRESHOLD,
        "by_group": per_group,
        "equalized_odds_difference": _r(equalized_odds_difference(y, pred, sensitive_features=groups)),
        "demographic_parity_difference": _r(demographic_parity_difference(y, pred, sensitive_features=groups)),
        "roc_auc_gap": _r(max(aucs) - min(aucs)) if len(aucs) > 1 else None,
    }


def perturb(df: pd.DataFrame, name: str, seed: int = ROBUSTNESS_SEED) -> pd.DataFrame:
    """A perturbed copy of `df` (PERTURBATIONS[name]); deterministic for a given seed."""
    spec = PERTURBATIONS[name]
    rng = np.random.default_rng(seed)
    out = df.copy()
    if spec["kind"] == "amount_noise":
        for c in MONEY_COLUMNS:
            noise = 1 + rng.normal(0, spec["sigma"], len(out))
            out[c] = np.round(out[c].to_numpy() * noise).astype(out[c].dtype)
    elif spec["kind"] == "pay_status_shift":
        rows = rng.random(len(out)) < spec["fraction"]
        step = rng.choice([-1, 1], len(out))
        for c in PAY_STATUS_COLUMNS:
            shifted = np.clip(out[c].to_numpy() + step, -2, 8)
            out[c] = np.where(rows, shifted, out[c].to_numpy()).astype(out[c].dtype)
    else:
        raise ValueError(f"unknown perturbation kind {spec['kind']!r}")
    return out


def perturbed_scores(model, holdout: pd.DataFrame, seed: int = ROBUSTNESS_SEED) -> dict[str, np.ndarray]:
    """{perturbation name: the model's scores on that perturbed copy of the holdout}."""
    return {name: predict_scores(model, perturb(holdout, name, seed)) for name in PERTURBATIONS}


def robustness(y, base, perturbed: dict[str, np.ndarray]) -> dict:
    """AUC and decisions on each perturbed holdout copy, against the clean holdout scores."""
    y, base = np.asarray(y), np.asarray(base)
    base_auc = roc_auc_score(y, base)
    out = {}
    for name, scores in perturbed.items():
        spec = PERTURBATIONS[name]
        auc = roc_auc_score(y, scores)
        out[name] = {
            **spec,
            "roc_auc": _r(auc),
            "roc_auc_drop": _r(base_auc - auc),
            "decision_flip_rate": _r((_predicted(scores) != _predicted(base)).mean()),
            "mean_abs_score_change": _r(np.abs(scores - base).mean()),
        }
    return out


def compare(y, groups, candidate_scores, production_scores) -> dict:
    """Candidate against the production model on the same rows."""
    candidate_scores, production_scores = np.asarray(candidate_scores), np.asarray(production_scores)
    cand, prod = performance(y, candidate_scores), performance(y, production_scores)
    cand_fair, prod_fair = fairness(y, candidate_scores, groups), fairness(y, production_scores, groups)
    return {
        "production": {"performance": prod, "fairness": prod_fair},
        "roc_auc_delta": _r(cand["roc_auc"] - prod["roc_auc"]),  # candidate - production
        "pr_auc_delta": _r(cand["pr_auc"] - prod["pr_auc"]),
        "equalized_odds_difference_delta": _r(cand_fair["equalized_odds_difference"]
                                              - prod_fair["equalized_odds_difference"]),
        "roc_auc_delta_by_group": {g: _r(cand_fair["by_group"][g]["roc_auc"] - prod_fair["by_group"][g]["roc_auc"])
                                   for g in cand_fair["by_group"]
                                   if cand_fair["by_group"][g]["roc_auc"] is not None
                                   and prod_fair["by_group"].get(g, {}).get("roc_auc") is not None},
        "decision_agreement": _r((_predicted(candidate_scores) == _predicted(production_scores)).mean()),
        "score_correlation": _r(np.corrcoef(candidate_scores, production_scores)[0, 1]),
    }


# --- drift (Evidently) ------------------------------------------------------------------

def _definition(columns):
    from evidently import DataDefinition

    categorical = [c for c in columns if c in CATEGORICAL_COLUMNS]
    return DataDefinition(numerical_columns=[c for c in columns if c not in categorical],
                          categorical_columns=categorical)


def _status(test) -> str:
    return getattr(test["status"], "value", test["status"])  # str enum


def drift_report(current: pd.DataFrame, reference: pd.DataFrame) -> tuple[dict, str]:
    """Per-column drift of `current` against `reference` (every column but id, the label
    and sex included), as (summary, HTML). Methods are fixed so the verdict does not
    depend on sample size: normed Wasserstein distance for numbers, Jensen-Shannon
    distance for codes, Evidently's default threshold 0.1 for both."""
    from evidently import Dataset, Report
    from evidently.presets import DataDriftPreset

    columns = [c for c in reference.columns if c != ID and c in current.columns]
    definition = _definition(columns)
    snapshot = Report([DataDriftPreset(num_method="wasserstein", cat_method="jensenshannon")],
                      include_tests=True).run(
        current_data=Dataset.from_pandas(current[columns], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[columns], data_definition=definition))
    result = snapshot.dict()
    verdicts = {t["metric_config"]["params"].get("column"): _status(t) for t in result["tests"]}
    per_column, overall = {}, None
    for metric in result["metrics"]:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            per_column[config["column"]] = {"method": config["method"], "score": _r(metric["value"]),
                                            "threshold": config["threshold"],
                                            "drifted": verdicts.get(config["column"]) != "SUCCESS"}
        elif config["type"].endswith("DriftedColumnsCount"):
            overall = metric["value"]
    drifted = sorted(c for c, v in per_column.items() if v["drifted"])
    summary = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "columns_checked": len(per_column),
        "drifted_columns": drifted,
        "drifted_share": _r(overall["share"]) if overall else None,
        "columns": per_column,
    }
    return summary, snapshot.get_html_str(as_iframe=False)


def target_drift_report(current_labels: pd.Series, reference_labels: pd.Series) -> tuple[dict, str]:
    """Drift of the label distribution (prior shift), as (summary, HTML)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    definition = DataDefinition(categorical_columns=[TARGET])

    def dataset(s):
        return Dataset.from_pandas(pd.DataFrame({TARGET: pd.Series(s).dropna().to_numpy()}), data_definition=definition)

    snapshot = Report([ValueDrift(column=TARGET, method="jensenshannon")], include_tests=True).run(
        current_data=dataset(current_labels), reference_data=dataset(reference_labels))
    result = snapshot.dict()
    (test,) = result["tests"]
    config = result["metrics"][0]["config"]
    summary = {
        "column": TARGET,
        "method": config["method"],
        "score": _r(result["metrics"][0]["value"]),
        "threshold": config["threshold"],
        "drifted": _status(test) != "SUCCESS",
        "current_positive_rate": _r(pd.Series(current_labels).mean()),
        "reference_positive_rate": _r(pd.Series(reference_labels).mean()),
    }
    return summary, snapshot.get_html_str(as_iframe=False)


# --- reports --------------------------------------------------------------------------------

def report_key(run_id: str, name: str) -> str:
    return f"qa/{check_run_id(run_id)}/{name}"


def store_reports(s3, run_id: str, *, evaluation: dict, gate_result: dict, data_drift_html: str,
                  target_drift_html: str) -> list[dict]:
    """Write the QA reports of a run. QA may not read the bucket, so every report is
    uploaded (no skip on identical content); each carries its SHA-256 for the reader."""
    contents = {
        "evaluation": json_bytes(evaluation),
        "qa_gate": json_bytes(gate_result),
        "data_drift_report": data_drift_html.encode(),
        "target_drift_report": target_drift_html.encode(),
    }
    refs = []
    for kind, data in contents.items():
        name, content_type = REPORT_FILES[kind]
        key = report_key(run_id, name)
        stored = put_versioned(s3, REPORTS_BUCKET, key, data, {"run-id": run_id}, content_type)
        refs.append({"kind": kind, "bucket": REPORTS_BUCKET, "key": key, "sha256": stored["sha256"]})
    return refs
