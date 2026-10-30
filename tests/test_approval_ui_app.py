"""The approval interface's page (approval_ui/app.py), driven headless with Streamlit's
AppTest against an in-memory store: it renders, and Approve/Reject go through the
shared approval path only after the confirmation step. Runs in the ui image
(tests/run_unit_tests.sh); skipped where Streamlit is not installed."""
import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from approval_ui import data  # noqa: E402
from tests.fakes import MemoryS3, as_agentic_run  # noqa: E402
from tools import registry  # noqa: E402
from tools import run_record as rr  # noqa: E402
from tools.storage import put_json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results" / "block_g"
AWAITING = "classic-20261030T005550Z-c97b5d"


@pytest.fixture
def store(monkeypatch):
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    s3 = MemoryS3()
    for path in RESULTS.glob("classic-*.json"):
        record = json.loads(path.read_text())
        put_json(s3, "reports", rr.record_key(record["run_id"]), record)
        for ref in data.report_refs(record).values():  # stand-ins: only their presence matters here
            put_json(s3, "reports", ref["key"], {"report": ref["kind"]})
    for path in RESULTS.glob("deploy-*.json"):
        report = json.loads(path.read_text())
        put_json(s3, "reports", f"deployments/{report['deployment_id']}/report.json", report)
    key = lambda name: registry.candidate_key(AWAITING, name)  # noqa: E731
    put_json(s3, "models", key("metadata.json"), {"model": {"bucket": "models", "key": key("model.skops")},
                                                   "dataset": {"id": "upload-02"}, "git_commit": "c" * 40})
    put_json(s3, "models", key("gate_decision.json"), {"status": "awaiting_approval"})
    monkeypatch.setattr(data, "client", lambda: s3)
    monkeypatch.setattr(data, "service_answers", lambda *a, **k: True)
    return s3


def page() -> AppTest:
    at = AppTest.from_file(str(ROOT / "approval_ui" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def everything(at: AppTest) -> str:
    return " ".join(e.value for kind in ("markdown", "caption", "subheader", "title", "info", "success", "warning")
                    for e in getattr(at, kind))


def fill(at: AppTest, decision: str, name: str, reason: str) -> None:
    at.radio[0].set_value(decision)
    at.text_input[0].input(name)
    at.text_area[0].input(reason)
    next(b for b in at.button if b.label == "Continue").click()
    at.run()


def test_the_page_shows_the_waiting_run_first(store):
    at = page()
    shown = everything(at)
    assert "Credit-risk model" in at.title[0].value
    assert "Waiting for a decision" in at.subheader[0].value
    assert "All 9 automatic checks passed" in shown and AWAITING in shown
    assert "quality_gate" not in shown and "disabled" not in shown


def test_approve_needs_confirmation_then_records(store):
    at = page()
    fill(at, "Approve", "Amine Ammor", "Checks and drift report read")
    assert registry.status(store, AWAITING) == "awaiting_approval"  # nothing yet: confirmation first
    assert "you are about to **APPROVE**" in at.warning[0].value
    next(b for b in at.button if b.label == "Confirm and record").click()
    at.run()
    assert not at.exception, at.exception
    assert registry.status(store, AWAITING) == "approved"
    assert registry.get_production(store)["approved_by"] == "Amine Ammor"
    assert rr.approval_key(AWAITING) in store.keys("reports")


def test_reject_and_go_back(store):
    at = page()
    fill(at, "Reject", "Amine Ammor", "Not convinced by the drift report")
    next(b for b in at.button if b.label == "Go back").click()
    at.run()
    assert registry.status(store, AWAITING) == "awaiting_approval" and not at.warning
    fill(at, "Reject", "Amine Ammor", "Not convinced by the drift report")
    next(b for b in at.button if b.label == "Confirm and record").click()
    at.run()
    assert registry.status(store, AWAITING) == "rejected" and registry.get_production(store) is None


def test_missing_name_or_reason_is_asked_for(store):
    at = page()
    fill(at, "Approve", "  ", "")
    assert "your full name, a reason" in at.error[0].value
    assert registry.status(store, AWAITING) == "awaiting_approval"


def test_a_missing_report_does_not_hide_the_run(store):
    store.versions = {k: v for k, v in store.versions.items() if not k[1].endswith("evaluation.json")}
    at = page()
    assert "Model evaluation: not available" in everything(at)


def test_a_refused_decision_is_shown_not_hidden(store):
    at = page()
    fill(at, "Approve", "Amine Ammor", "ok")
    registry.record_approval(store, AWAITING, decision="reject", approver="Someone Else", reason="first")
    next(b for b in at.button if b.label == "Confirm and record").click()
    at.run()
    assert "Not recorded" in at.error[0].value and "not awaiting_approval" in at.error[0].value


def test_an_agentic_run_shows_the_concerns_and_the_qa_agents_summary(store):
    record = json.loads((RESULTS / f"{AWAITING}.json").read_text())
    agentic = as_agentic_run(record, concerns=[("data", "Default rates differ between the two groups"),
                                               ("qa", "**bold** [link](http://example.com)")],
                             summary="The candidate ranks clients as well as the current model")
    put_json(store, "reports", rr.record_key(agentic["run_id"]), agentic)  # newer: shown first
    at = page()
    shown = everything(at)
    assert agentic["run_id"] in shown
    assert "The agents raised 2 concerns for you" in shown and "Default rates differ between the two groups" in shown
    assert r"\*\*bold\*\* \[link\]\(http://example\.com\)" in shown  # agent text is shown as text, never Markdown
    assert "The QA agent's summary for the approver" in shown
    assert "The candidate ranks clients as well as the current model" in shown


def test_agentic_runs_and_releases_show_the_pipeline_and_the_agents_reasons(store):
    record = json.loads((RESULTS / f"{AWAITING}.json").read_text())
    agentic = as_agentic_run(record, concerns=[], summary="Same quality as the current model")
    put_json(store, "reports", rr.record_key(agentic["run_id"]), agentic)
    report = json.loads((RESULTS / "deploy-20261030T010106Z-0b5dad.json").read_text())
    report |= {"deployment_id": "deploy-20261030T230500Z-abcdef", "started_at": "2026-10-30T23:05:00.000Z",
               "pipeline": "agentic"}
    report["decision"] = {"decision": "promote", "reason": "release agent: promote: all checks passed",
                          "decided_by": "release_agent", "details": {}, "concerns": [],
                          "agent": {"agent": "release", "decision": "promote", "rationale": "All *checks* passed.",
                                    "release_summary": "The new version answered every check correctly."}}
    put_json(store, "reports", f"deployments/{report['deployment_id']}/report.json", report)
    at = page()
    shown = everything(at)
    assert "Agentic pipeline: AI agents decide" in shown
    assert "the data agent chose to **go on**" in shown and "The data evidence looks sound" in shown
    assert "The release agent's summary" in shown and "The new version answered every check correctly" in shown
    assert r"All \*checks\* passed" in shown  # agent text is shown as text, never Markdown
    assert "Decided by the release agent: **promote**" in shown
