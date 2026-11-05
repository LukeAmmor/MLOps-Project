"""Unit tests (no network) for the drift reports (tools/evaluation.py), on any table."""
import json

import numpy as np
import pandas as pd
import pytest

from tools import evaluation as ev


def table(n: int, seed: int, a_share: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"row_id": np.arange(n), "age": rng.normal(40, 10, n), "income": rng.lognormal(8, 0.4, n),
                         "city": rng.choice(["Fes", "Rabat", "Tanger"], n),
                         "group": rng.choice(["A", "B"], n, p=[a_share, 1 - a_share])})


def test_drift_report_flags_the_shifted_column_only():
    reference = table(3000, seed=2)
    summary, html = ev.drift_report(table(1500, seed=3), reference, categorical=["city", "group"], exclude=["row_id"])
    assert summary["drifted_columns"] == [] and "row_id" not in summary["columns"]
    assert summary["columns_checked"] == 4
    shifted, _ = ev.drift_report(table(1500, seed=3, a_share=0.05), reference, categorical=["city", "group"],
                                 exclude=["row_id"])
    assert shifted["drifted_columns"] == ["group"] and shifted["columns"]["group"]["method"] == "jensenshannon"
    assert shifted["columns"]["age"]["method"] == "wasserstein" and "<html" in html.lower()
    json.dumps(summary, allow_nan=False)


def test_target_drift_report_sees_prior_shift_of_labels():
    rng = np.random.default_rng(0)
    reference = rng.choice(["no", "yes"], 5000, p=[0.78, 0.22])
    same, _ = ev.target_drift_report(rng.choice(["no", "yes"], 2000, p=[0.78, 0.22]), reference)
    shifted, html = ev.target_drift_report(rng.choice(["no", "yes"], 2000, p=[0.5, 0.5]), reference)
    assert not same["drifted"] and shifted["drifted"] and shifted["score"] > same["score"]
    assert shifted["current_shares"]["yes"] == pytest.approx(0.5, abs=0.03) and "<html" in html.lower()


def test_target_drift_report_on_a_numeric_target():
    rng = np.random.default_rng(1)
    reference = rng.normal(100, 15, 4000)
    same, _ = ev.target_drift_report(rng.normal(100, 15, 2000), reference, kind="numerical", name="price")
    moved, _ = ev.target_drift_report(rng.normal(130, 15, 2000), reference, kind="numerical", name="price")
    assert not same["drifted"] and moved["drifted"] and moved["method"] == "wasserstein"
    assert moved["current_mean"] > moved["reference_mean"] and moved["column"] == "price"
    with pytest.raises(ValueError):
        ev.target_drift_report([1], [1], kind="ordinal")
