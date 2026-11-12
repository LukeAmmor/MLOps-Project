"""Target drift (Evidently) for any dataset: the drift of the target's distribution between two
tables, used by the gate's rule target_drift (Block P, pipeline/steps.py against_production): this
run's training rows against the training rows of the family's production model.

Kept from the Phase 4/5 QA tools and made generic at the Block L review; the credit-only parts
are at tag classic-final. The per-column drift report (drift_report) was deleted with Block P
(the owner's decision, 2026-11-12): the course asks for target drift.

    summary, html = target_drift_report(current, reference, kind="categorical", threshold=0.1)
"""
import math

import pandas as pd

KINDS = ("categorical", "numerical")


def _r(x) -> float | None:
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def _status(test) -> str:
    return getattr(test["status"], "value", test["status"])  # str enum


def target_drift_report(current, reference, *, kind: str = "categorical", name: str = "target",
                        threshold: float | None = None) -> tuple[dict, str]:
    """Drift of the target's distribution (prior shift), as (summary, HTML). The method is fixed so
    the score does not depend on the sample size: Jensen-Shannon distance (natural logarithm) of the class shares for a
    categorical target, Wasserstein distance normed by the standard deviation for a numerical one.
    threshold: the score above which Evidently says drifted (its default, 0.1, when None)."""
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

    snapshot = Report([ValueDrift(column=name, method=method, threshold=threshold)], include_tests=True).run(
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
