"""Runtime compatibility of the pipeline image: Python version and a minimal real
call into each library on a tiny DataFrame (catches API or pandas-3 breakage
that a successful `pip install` does not)."""
import io
import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(42)
    n = 200
    ref = pd.DataFrame({
        "LIMIT_BAL": rng.integers(10_000, 500_000, n).astype(float),
        "AGE": rng.integers(21, 70, n),
        "SEX": rng.choice([1, 2], n),
        "y": rng.choice([0, 1], n, p=[0.78, 0.22]),
    })
    cur = ref.copy()
    cur["LIMIT_BAL"] = cur["LIMIT_BAL"] * 1.5  # deliberate drift
    return ref, cur


def test_python_version():
    assert sys.version_info[:2] == (3, 13)


def test_great_expectations(frames):
    import great_expectations as gx

    ref, _ = frames
    context = gx.get_context(mode="ephemeral")
    batch = (
        context.data_sources.add_pandas("runtime")
        .add_dataframe_asset("frame")
        .add_batch_definition_whole_dataframe("whole")
        .get_batch(batch_parameters={"dataframe": ref})
    )
    ok = batch.validate(gx.expectations.ExpectColumnValuesToNotBeNull(column="AGE"))
    bad = batch.validate(gx.expectations.ExpectColumnValuesToBeBetween(column="AGE", min_value=30, max_value=40))
    assert ok.success and not bad.success


def test_evidently_drift_report_html(frames):
    from evidently import Report
    from evidently.presets import DataDriftPreset

    ref, cur = frames
    snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
    html = snapshot.get_html_str(as_iframe=False)
    assert "<html" in html.lower() and len(html) > 10_000


def test_fairlearn_and_sklearn(frames):
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    ref, _ = frames
    X, y = ref[["LIMIT_BAL", "AGE"]], ref["y"]
    model = LogisticRegression(max_iter=500).fit(X, y)
    pred = model.predict(X)
    assert 0.0 <= roc_auc_score(y, model.predict_proba(X)[:, 1]) <= 1.0
    for metric in (demographic_parity_difference, equalized_odds_difference):
        assert 0.0 <= metric(y, pred, sensitive_features=ref["SEX"]) <= 1.0


def test_parquet_and_xls_engines(frames):
    ref, _ = frames
    buf = io.BytesIO()
    ref.to_parquet(buf, index=False)
    buf.seek(0)
    pd.testing.assert_frame_equal(pd.read_parquet(buf), ref)
    import xlrd  # engine for the raw .xls file; parsed for real in the data step

    assert xlrd.__version__ == "2.0.2"
