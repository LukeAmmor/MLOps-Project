"""Drift reports (Evidently) for any dataset: per-column drift of one table against another,
and drift of the target's distribution.

Kept, made generic, from the Phase 4/5 QA tools at the Block L review. The credit-only parts
(performance at a 0.5 threshold, Fairlearn odds on the sex groups, the credit perturbations
for robustness, the comparison with the credit production model, the qa/ report writer)
were deleted then; they are at tag classic-final. Not wired into the graph yet: the gate
step covers the metrics, the Dummy baseline and the group gap (pipeline/gate.py).

    drift_report(current, reference, categorical=["city"], exclude=["id"])   # (summary, HTML)
    target_drift_report(current, reference, kind="categorical")             # (summary, HTML)
"""
import math

import pandas as pd

KINDS = ("categorical", "numerical")


def _r(x) -> float | None:
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def _status(test) -> str:
    return getattr(test["status"], "value", test["status"])  # str enum


def drift_report(current: pd.DataFrame, reference: pd.DataFrame, *, categorical: list[str],
                 exclude: list[str] = ()) -> tuple[dict, str]:
    """Per-column drift of `current` against `reference` (the columns both have, except
    `exclude`), as (summary, HTML). `categorical` names the columns read as labels; the others
    are numbers. Methods are fixed so the verdict does not depend on sample size: normed
    Wasserstein distance for numbers, Jensen-Shannon distance for labels, Evidently's default
    threshold 0.1 for both."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    columns = [c for c in reference.columns if c not in set(exclude) and c in current.columns]
    labels = [c for c in columns if c in set(categorical)]
    definition = DataDefinition(numerical_columns=[c for c in columns if c not in labels], categorical_columns=labels)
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
    summary = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "columns_checked": len(per_column),
        "drifted_columns": sorted(c for c, v in per_column.items() if v["drifted"]),
        "drifted_share": _r(overall["share"]) if overall else None,
        "columns": per_column,
    }
    return summary, snapshot.get_html_str(as_iframe=False)


def target_drift_report(current, reference, *, kind: str = "categorical", name: str = "target") -> tuple[dict, str]:
    """Drift of the target's distribution (prior shift), as (summary, HTML): the classes'
    shares for a categorical target (Jensen-Shannon), the mean for a numerical one (Wasserstein)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    current, reference = pd.Series(current).dropna(), pd.Series(reference).dropna()
    if kind == "categorical":
        current, reference = current.astype(str), reference.astype(str)
        definition, method = DataDefinition(categorical_columns=[name]), "jensenshannon"
    else:
        definition, method = DataDefinition(numerical_columns=[name]), "wasserstein"

    def dataset(s):
        return Dataset.from_pandas(pd.DataFrame({name: s.to_numpy()}), data_definition=definition)

    snapshot = Report([ValueDrift(column=name, method=method)], include_tests=True).run(
        current_data=dataset(current), reference_data=dataset(reference))
    result = snapshot.dict()
    (test,) = result["tests"]
    config = result["metrics"][0]["config"]
    summary = {"column": name, "kind": kind, "method": config["method"], "score": _r(result["metrics"][0]["value"]),
               "threshold": config["threshold"], "drifted": _status(test) != "SUCCESS"}
    if kind == "categorical":
        summary["current_shares"] = {k: _r(v) for k, v in current.value_counts(normalize=True).sort_index().items()}
        summary["reference_shares"] = {k: _r(v) for k, v in reference.value_counts(normalize=True).sort_index().items()}
    else:
        summary["current_mean"], summary["reference_mean"] = _r(current.mean()), _r(reference.mean())
    return summary, snapshot.get_html_str(as_iframe=False)
