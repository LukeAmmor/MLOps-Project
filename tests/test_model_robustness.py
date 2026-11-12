"""Robustness of a trained model (pipeline/robustness.py, Block P): the perturbations, the drop,
and the measure the gate's rule reads."""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

from pipeline import robustness as rb

SETTINGS = {"noise": 0.1, "missing": 0.1, "seed": 2026, "gate_sha256": "a" * 64}


def table(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(10, 2, n), "b": rng.normal(0, 1, n)})
    frame["y"] = np.where(frame["a"] - 10 + frame["b"] + rng.normal(0, 0.5, n) > 0, "yes", "no")
    frame["price"] = 3 * frame["a"] + frame["b"] + rng.normal(0, 0.3, n)
    return frame


def fitted(frame, target="y", model=None):
    pipe = make_pipeline(ColumnTransformer([("num", SimpleImputer(strategy="median"), ["a", "b"])]),
                         model or LogisticRegression())
    return pipe.fit(frame[["a", "b"]], frame[target])


@pytest.mark.parametrize("metric, clean, perturbed, expected", [
    ("roc_auc", 0.8, 0.75, 0.05), ("roc_auc", 0.8, 0.82, -0.02),     # absolute where higher is better
    ("rmse", 10.0, 12.0, 0.2), ("rmse", 10.0, 9.0, -0.1),             # relative where lower is better
    ("roc_auc", None, 0.7, None), ("rmse", 10.0, float("nan"), None), ("rmse", 0.0, 1.0, None),
])
def test_the_drop(metric, clean, perturbed, expected):
    assert rb.drop(metric, clean, perturbed) == (None if expected is None else pytest.approx(expected))


def test_noise_is_seeded_scaled_to_the_training_spread_and_keeps_missing_values():
    frame = table()
    test = frame[["a", "b"]].iloc[:200].copy()
    test.loc[test.index[0], "a"] = np.nan
    first = rb.with_noise(frame, test, ["a"], 0.1, np.random.default_rng(1))
    again = rb.with_noise(frame, test, ["a"], 0.1, np.random.default_rng(1))
    pd.testing.assert_frame_equal(first, again)
    assert np.isnan(first["a"].iloc[0]) and (first["b"] == test["b"]).all()        # b not listed: untouched
    added = (first["a"] - test["a"]).dropna()
    assert added.std() == pytest.approx(0.1 * frame["a"].std(), rel=0.15) and np.isnan(test["a"].iloc[0])


def test_blanks_are_the_share_of_rows_in_each_listed_field():
    test = table()[["a", "b"]].iloc[:200]
    blanked = rb.with_blanks(test, ["b"], 0.1, np.random.default_rng(2))
    assert blanked["b"].isna().sum() == 20 and blanked["a"].isna().sum() == 0 and test["b"].isna().sum() == 0


def test_measure_on_a_classification_is_repeatable_and_names_what_it_touched():
    frame = table()
    train, test = frame.iloc[:300], frame.iloc[300:]
    pipe = fitted(train)
    args = (pipe, train[["a", "b"]], test[["a", "b"]], test["y"], "binary")
    result = rb.measure(*args, numeric=["a", "b"], nullable=["a"], settings=SETTINGS)
    assert result == rb.measure(*args, numeric=["a", "b"], nullable=["a"], settings=SETTINGS)
    assert result["metric"] == "roc_auc" and result["settings"] == SETTINGS
    assert result["noise"]["columns"] == ["a", "b"] and result["missing"]["columns"] == ["a"]
    assert result["noise"]["drop"] == pytest.approx(result["clean_score"] - result["noise"]["score"], abs=1e-6)
    assert result["missing"]["drop"] > 0                    # blanking the main feature costs something
    nothing = rb.measure(*args, numeric=[], nullable=[], settings=SETTINGS)
    assert nothing["noise"] is None and nothing["missing"] is None and nothing["clean_score"] == result["clean_score"]


def test_measure_on_a_regression_reports_the_relative_rise_of_rmse():
    frame = table()
    train, test = frame.iloc[:300], frame.iloc[300:]
    pipe = fitted(train, "price", Ridge())
    result = rb.measure(pipe, train[["a", "b"]], test[["a", "b"]], test["price"], "regression",
                        numeric=["a"], nullable=[], settings=SETTINGS)
    assert result["metric"] == "rmse" and result["missing"] is None
    assert result["noise"]["drop"] == pytest.approx(result["noise"]["score"] / result["clean_score"] - 1, abs=1e-5)
    assert result["noise"]["drop"] > 0
