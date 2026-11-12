"""Unit tests (no network) for the target drift report (tools/evaluation.py), on any target."""
import json

import numpy as np
import pandas as pd
import pytest

from tools import evaluation as ev


def test_the_score_is_the_textbook_distance_and_the_threshold_is_the_gate_files():
    """What the gate's target_drift rule reads, recomputed by hand: Jensen-Shannon distance (natural log,
    SciPy) of the class shares, and Wasserstein distance divided by the reference's standard deviation."""
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import wasserstein_distance

    rng = np.random.default_rng(4)
    reference, current = rng.choice(["a", "b", "c"], 3000, p=[0.5, 0.3, 0.2]), rng.choice(["a", "b", "c"], 2000,
                                                                                           p=[0.4, 0.35, 0.25])
    summary, _ = ev.target_drift_report(current, reference, threshold=0.05)
    shares = [pd.Series(x).value_counts(normalize=True).reindex(["a", "b", "c"]).to_numpy() for x in (reference, current)]
    assert summary["score"] == pytest.approx(jensenshannon(*shares), abs=1e-4)   # natural logarithm
    assert summary["threshold"] == 0.05 and summary["drifted"] == (summary["score"] > 0.05)
    lenient, _ = ev.target_drift_report(current, reference, threshold=0.5)
    assert lenient["score"] == summary["score"] and not lenient["drifted"]
    ref_n, cur_n = rng.normal(100, 15, 3000), rng.normal(104, 15, 2000)
    numeric, _ = ev.target_drift_report(cur_n, ref_n, kind="numerical")
    assert numeric["score"] == pytest.approx(wasserstein_distance(ref_n, cur_n) / np.std(ref_n), abs=1e-4)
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
