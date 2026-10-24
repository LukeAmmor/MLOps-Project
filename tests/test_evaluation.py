"""Unit tests (no network) for the QA evaluation tools (tools/evaluation.py)."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from sklearn.metrics import roc_auc_score

from tests.fakes import MemoryS3, credit_table
from tools import evaluation as ev
from tools.data import SENSITIVE, TARGET
from tools.storage import get_json, sha256_bytes
from tools.training import predict_scores, train

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = "classic-20261024T153012Z-abc123"


@pytest.fixture(scope="module")
def model():
    return train(credit_table(3000, seed=0))[0]


@pytest.fixture(scope="module")
def holdout():
    return credit_table(1500, seed=1)


def test_performance_matches_sklearn_and_is_strict_json(model, holdout):
    y, scores = holdout[TARGET], predict_scores(model, holdout)
    p = ev.performance(y, scores)
    assert p["roc_auc"] == round(roc_auc_score(y, scores), 4) and p["rows"] == len(holdout)
    assert p["predicted_positive_rate"] == round(float((scores >= 0.5).mean()), 4)
    json.dumps(p, allow_nan=False)
    assert ev.performance([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])["roc_auc"] == 1.0


def test_fairness_matches_fairlearn(model, holdout):
    y, groups, scores = holdout[TARGET], holdout[SENSITIVE], predict_scores(model, holdout)
    f = ev.fairness(y, scores, groups)
    pred = (scores >= 0.5).astype(int)
    assert f["equalized_odds_difference"] == round(equalized_odds_difference(y, pred, sensitive_features=groups), 4)
    assert f["demographic_parity_difference"] == round(
        demographic_parity_difference(y, pred, sensitive_features=groups), 4)
    assert set(f["by_group"]) == {"1", "2"}
    assert sum(g["rows"] for g in f["by_group"].values()) == len(holdout)


def test_fairness_sees_group_dependent_scores(holdout):
    y, groups = holdout[TARGET].to_numpy(), holdout[SENSITIVE].to_numpy()
    fair = np.where(y == 1, 0.8, 0.2)
    unfair = np.where(groups == 1, 0.9, fair)  # every man predicted to default
    assert ev.fairness(y, unfair, groups)["equalized_odds_difference"] > ev.fairness(y, fair, groups)[
        "equalized_odds_difference"] + 0.5


def test_metric_undefined_for_a_group_becomes_null():
    f = ev.fairness([0, 0, 1, 0], [0.1, 0.2, 0.9, 0.4], [1, 1, 2, 2])  # group 1 has no positives
    assert f["by_group"]["1"]["roc_auc"] is None and f["roc_auc_gap"] is None
    json.dumps(f, allow_nan=False)


def test_perturbations_are_deterministic_and_targeted(holdout):
    for name, spec in ev.PERTURBATIONS.items():
        out = ev.perturb(holdout, name)
        assert out.equals(ev.perturb(holdout, name)) and not out.equals(holdout)
        changed = {c for c in holdout.columns if not out[c].equals(holdout[c])}
        expected = set(ev.MONEY_COLUMNS) if spec["kind"] == "amount_noise" else set(ev.PAY_STATUS_COLUMNS)
        assert changed <= expected and TARGET not in changed
        assert (out.dtypes == holdout.dtypes).all()
    shifted = ev.perturb(holdout, "pay_status_shift_10pct")
    rows = (shifted[ev.PAY_STATUS_COLUMNS] != holdout[ev.PAY_STATUS_COLUMNS]).any(axis=1).mean()
    assert 0.05 < rows <= 0.10 + 0.02
    assert shifted[ev.PAY_STATUS_COLUMNS].isin(range(-2, 9)).all().all()


def test_robustness_reports_each_perturbation(model, holdout):
    perturbed = ev.perturbed_scores(model, holdout)
    assert set(perturbed) == set(ev.PERTURBATIONS)
    assert all(np.array_equal(v, ev.perturbed_scores(model, holdout)[k]) for k, v in perturbed.items())
    r = ev.robustness(holdout[TARGET], predict_scores(model, holdout), perturbed)
    assert set(r) == set(ev.PERTURBATIONS)
    small, large = r["amount_noise_5pct"], r["amount_noise_20pct"]
    assert 0 <= small["decision_flip_rate"] <= large["decision_flip_rate"] <= 1
    assert abs(small["roc_auc_drop"]) < 0.05
    json.dumps(r, allow_nan=False)


def test_compare_identical_models(model, holdout):
    y, groups, scores = holdout[TARGET], holdout[SENSITIVE], predict_scores(model, holdout)
    c = ev.compare(y, groups, scores, scores)
    assert c["roc_auc_delta"] == 0 and c["decision_agreement"] == 1 and c["score_correlation"] == 1
    assert c["roc_auc_delta_by_group"] == {"1": 0.0, "2": 0.0}


def test_drift_report_flags_the_shifted_column_only(holdout):
    reference = credit_table(3000, seed=2)
    summary, html = ev.drift_report(credit_table(1500, seed=3), reference)
    assert summary["drifted_columns"] == [] and "id" not in summary["columns"]
    assert summary["columns_checked"] == len(reference.columns) - 1
    biased, _ = ev.drift_report(credit_table(1500, seed=3, male_share=0.05), reference)
    assert biased["drifted_columns"] == [SENSITIVE]
    assert biased["columns"][SENSITIVE]["method"] == "jensenshannon"
    assert "<html" in html.lower()
    json.dumps(summary, allow_nan=False)


def test_target_drift_report_sees_prior_shift():
    rng = np.random.default_rng(0)
    reference = rng.choice([0, 1], 5000, p=[0.78, 0.22])
    same, _ = ev.target_drift_report(rng.choice([0, 1], 2000, p=[0.78, 0.22]), reference)
    shifted, html = ev.target_drift_report(rng.choice([0, 1], 2000, p=[0.5, 0.5]), reference)
    assert not same["drifted"] and shifted["drifted"] and shifted["score"] > same["score"]
    assert shifted["current_positive_rate"] == pytest.approx(0.5, abs=0.03) and "<html" in html.lower()


def test_reports_go_under_the_run_and_carry_their_hash():
    s3 = MemoryS3(readable=False)  # QA may write reports but not read them
    refs = ev.store_reports(s3, RUN_ID, evaluation={"a": 1}, gate_result={"stage": "qa"},
                            data_drift_html="<html>d</html>", target_drift_html="<html>t</html>")
    assert [r["kind"] for r in refs] == list(ev.REPORT_FILES)
    for ref in refs:
        assert ref["bucket"] == "reports" and ref["key"].startswith(f"qa/{RUN_ID}/")
        stored = s3.versions[(ref["bucket"], ref["key"])][-1]
        assert sha256_bytes(stored["Body"]) == ref["sha256"] == stored["Metadata"]["sha256"]
        assert stored["ContentType"] == ev.REPORT_FILES[ref["kind"]][1]
    s3.readable = True
    assert get_json(s3, "reports", refs[0]["key"])[0] == {"a": 1}


def test_evaluation_never_reads_the_gate():
    # Agents see evaluation output but never the gate config: keep the two apart.
    tree = ast.parse((ROOT / "tools" / "evaluation.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "tools.quality_gate" not in imported and "yaml" not in imported
    assert "quality_gate" not in (ROOT / "tools" / "evaluation.py").read_text().replace(
        "tools/quality_gate.py", "")
