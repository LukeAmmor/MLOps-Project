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


def test_langgraph_runs_a_graph_without_tracing():
    import os
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        n: int

    graph = StateGraph(State)
    graph.add_node("add", lambda s: {"n": s["n"] + 1})
    graph.add_edge(START, "add")
    graph.add_conditional_edges("add", lambda s: END if s["n"] >= 3 else "add", ["add", END])
    assert graph.compile().invoke({"n": 0}, {"recursion_limit": 10}) == {"n": 3}
    # Nothing leaves the machine: LangSmith tracing is off in the image (infra/pipeline/Dockerfile).
    assert os.environ.get("LANGSMITH_TRACING") == "false" and os.environ.get("LANGCHAIN_TRACING_V2") == "false"
