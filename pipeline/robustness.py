"""Robustness of a trained model (Block P), measured at the train step, the only step holding the
fitted model and the test rows together. The gate step's rule `robustness` reads the result
(pipeline/gate.py); the settings come from the gate file (configs/quality_gate.yaml).

Two perturbations of the test rows, each scored with the task's main metric against the
untouched rows (seed 2026, so a repeat gives the same numbers):
  noise    Gaussian noise on every numeric feature the model reads as a number (not the numeric
           codes it encodes as labels), standard deviation = noise x that column's standard
           deviation in the training rows; missing values stay missing.
  missing  in each field the model accepts empty (the input schema's nullable), this share of the
           test rows blanked, chosen at random per field.
A perturbation with nothing to act on (no numeric feature, no field accepting empty) is None.

The drop: for a metric where higher is better (ROC AUC), the untouched score minus the perturbed
one; where lower is better (RMSE), the perturbed score relative to the untouched one, minus 1
(0.2 = 20% higher). None when it cannot be computed.

    result = measure(pipe, X_train, X_test, y_test, task, numeric=[...], nullable=[...], settings=...)
"""
import math

import numpy as np
import pandas as pd

from pipeline.catalog.metrics import evaluate, higher_is_better
from pipeline.gate import PRIMARY


def drop(metric: str, clean, perturbed) -> float | None:
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (clean, perturbed)):
        return None
    if higher_is_better(metric):
        return round(clean - perturbed, 6)
    return round(perturbed / clean - 1, 6) if clean > 0 else None


def with_noise(X_train: pd.DataFrame, X_test: pd.DataFrame, columns: list[str], share: float,
               rng: np.random.Generator) -> pd.DataFrame:
    out = X_test.copy()
    for column in columns:
        values = pd.to_numeric(out[column], errors="coerce").astype("float64")
        spread = pd.to_numeric(X_train[column], errors="coerce").std()
        spread = float(spread) if pd.notna(spread) else 0.0
        out[column] = values + rng.normal(0.0, share * spread, len(values))   # NaN + noise stays NaN
    return out


def with_blanks(X_test: pd.DataFrame, columns: list[str], share: float, rng: np.random.Generator) -> pd.DataFrame:
    out = X_test.copy()
    count = int(round(share * len(out)))
    for column in columns:
        rows = rng.choice(len(out), size=count, replace=False)
        values = out[column].astype(object)
        values.iloc[rows] = np.nan
        out[column] = values
    return out


def measure(pipe, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test, task: str, *, numeric: list[str],
            nullable: list[str], settings: dict) -> dict:
    """{"metric", "clean_score", "noise", "missing", "settings"} (module docstring)."""
    metric = PRIMARY[task]
    clean = evaluate(pipe, X_test, y_test, task).get(metric)
    rng = np.random.default_rng(settings["seed"])
    result = {"metric": metric, "clean_score": clean, "noise": None, "missing": None, "settings": settings}
    if numeric:
        score = evaluate(pipe, with_noise(X_train, X_test, numeric, settings["noise"], rng), y_test, task).get(metric)
        result["noise"] = {"share_of_std": settings["noise"], "columns": list(numeric), "score": score,
                           "drop": drop(metric, clean, score)}
    if nullable:
        blanked = with_blanks(X_test, nullable, settings["missing"], rng)
        score = evaluate(pipe, blanked, y_test, task).get(metric)
        result["missing"] = {"share": settings["missing"], "columns": list(nullable), "score": score,
                             "drop": drop(metric, clean, score)}
    return result
