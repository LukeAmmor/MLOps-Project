"""The approval interface's data and plain-language layers (approval_ui/data.py and
approval_ui/text.py), on the Block G records (experiments/results/block_g/): what it
reads, what it shows, and that it never shows the gate configuration."""
import copy
import json
from pathlib import Path

import pytest

from approval_ui import data
from approval_ui import text as t
from tests.fakes import MemoryS3, as_agentic_run
from tools import registry
from tools import run_record as rr
from tools.storage import put_json

RESULTS = Path(__file__).resolve().parent.parent / "experiments" / "results" / "block_g"
AWAITING = "classic-20261030T005550Z-c97b5d"  # upload-02, study gate
STOPPED = "classic-20261030T005753Z-8cd9a5"  # upload-04: missing values
ABLATION = "classic-20261030T005841Z-9ebf92"  # upload-05, ablation gate: group_distribution


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


@pytest.fixture
def records():
    return {name: load(name) for name in (AWAITING, STOPPED, ABLATION)}


@pytest.fixture
def deployments():
    return sorted((json.loads(p.read_text()) for p in RESULTS.glob("deploy-*.json")),
                  key=lambda r: r["started_at"], reverse=True)


@pytest.fixture
def store(records, deployments):
    s3 = MemoryS3()
    for record in records.values():
        put_json(s3, "reports", rr.record_key(record["run_id"]), record)
    for report in deployments:
        put_json(s3, "reports", f"deployments/{report['deployment_id']}/report.json", report)
    put_json(s3, "reports", "runs/_access-probe/run_record.json", {"probe": True})  # never listed
    put_json(s3, "reports", f"runs/{AWAITING}/approval.json", {"not": "a run record"})
    put_json(s3, "models", registry.candidate_key(AWAITING, "gate_decision.json"), {"status": "awaiting_approval"})
    return s3


# --- data -------------------------------------------------------------------------------------

def test_runs_are_listed_newest_first_without_probes_or_other_files(store):
    runs = data.load_runs(store)
    assert [r["run_id"] for r in runs] == [ABLATION, STOPPED, AWAITING]


def test_decisions_are_read_only_for_runs_that_asked_for_one(store, records):
    decisions = data.load_decisions(store, list(records.values()))
    assert decisions == {AWAITING: None}
    registry.record_approval(store, AWAITING, decision="reject", approver="Amine Ammor", reason="not now")
    assert data.load_decisions(store, list(records.values()))[AWAITING]["decision"] == "reject"


def test_serving_is_the_latest_release_that_reached_the_cluster(store):
    deployments = data.load_deployments(store)
    assert deployments[0]["deployment_id"] == "deploy-20261030T012521Z-73ddcb"  # unchanged, newest
    live = data.serving(deployments)
    assert live["model_run_id"] == "classic-20261024T162052Z-f2f41d" and live["revision"] == 7
    refused = next(r for r in deployments if r["outcome"]["status"] == "refused")
    assert data.serving([refused]) is None  # a refusal never reached the cluster


def test_only_reports_are_opened_never_the_model_file(records):
    refs = data.report_refs(records[AWAITING])
    assert set(refs) == {"evaluation", "data_drift_report", "target_drift_report"}
    assert data.report_refs(records[STOPPED]) == {}
    with pytest.raises(ValueError):
        data.report_bytes(MemoryS3(), {"bucket": "models", "key": "candidates/x/model.skops", "kind": "evaluation"})
    with pytest.raises(ValueError):
        data.report_bytes(MemoryS3(), {"bucket": "reports", "key": "qa/x/gate.json", "kind": "qa_gate"})


def test_a_service_that_does_not_answer_is_shown_as_such():
    assert data.service_answers("http://127.0.0.1:1", timeout=0.5) is False


# --- plain language ---------------------------------------------------------------------------

PRODUCTION = {"run_id": AWAITING}


@pytest.mark.parametrize("decision, production, serving, expected", [
    (None, None, None, "decide"),
    ({"decision": "reject"}, None, None, "rejected"),
    ({"decision": "approve"}, PRODUCTION, None, "release"),
    ({"decision": "approve"}, PRODUCTION, {"model_run_id": AWAITING}, "serving"),
    ({"decision": "approve"}, {"run_id": "classic-20261031T000000Z-aaaaaa"}, None, "approved"),
])
def test_status_of_a_run_that_passed_the_checks(records, decision, production, serving, expected):
    assert t.run_status(records[AWAITING], decision, production, serving) == expected


def test_status_of_stopped_and_failed_runs(records):
    assert t.run_status(records[STOPPED], None, None, None) == "stopped"
    failed = records[STOPPED] | {"outcome": {"status": "failed", "stage": "training", "reason": "boom"}}
    assert t.run_status(failed, None, None, None) == "failed"
    assert t.short_reason(failed) == "Technical error during training"


def test_checks_show_only_rules_that_ran(records):
    data_rows = t.check_rows(records[AWAITING], "data")
    assert [r["Check"] for r in data_rows] == ["Expected columns", "Missing values", "Repeated rows",
                                               "Share of defaults"]  # group_distribution is off in the study gate
    assert [r["Check"] for r in t.check_rows(records[ABLATION], "data")][-1] == "Mix of men and women"
    assert len(t.check_rows(records[AWAITING], "qa")) == 5
    assert t.check_rows(records[STOPPED], "qa") == []  # never reached


def test_measured_values_and_limits_in_words(records):
    rows = {r["Check"]: r for r in t.check_rows(records[AWAITING], "data") + t.check_rows(records[AWAITING], "qa")}
    assert (rows["Prediction quality"]["Result"], rows["Prediction quality"]["Limit"]) == ("0.787", "at least 0.70")
    assert rows["Not worse than production"]["Result"] == "0.005 better than production"
    assert rows["Missing values"]["Limit"] == "at most 1.0%"
    stopped = {r["Check"]: r for r in t.check_rows(records[STOPPED], "data")}
    assert stopped["Missing values"][""] == "❌" and stopped["Missing values"]["Result"] == "15.0%"
    ablation = {r["Check"]: r for r in t.check_rows(records[ABLATION], "data")}
    assert ablation["Mix of men and women"]["Result"] == "changed by 34.6 points"


def test_reasons_and_summaries(records):
    assert t.short_reason(records[AWAITING]) == "All 9 checks passed"
    assert t.short_reason(records[STOPPED]) == "Missing values"
    assert t.short_reason(records[ABLATION]) == "Mix of men and women"
    text = t.summary(records[AWAITING], "decide", None)
    assert "All 9 automatic checks passed" in text and "0.787, against 0.783" in text and "approve or reject" in text
    assert "nothing to decide" in t.summary(records[STOPPED], "stopped", None)


CONCERNS = [("data", "Default rates differ by sex group: 24.6% against 20.5%."),
            ("qa", "Check the robustness numbers.")]


def test_agentic_runs_show_the_agents_concerns_and_summary(records):
    record = as_agentic_run(records[AWAITING], concerns=CONCERNS, summary="The new model is a little better.")
    assert t.concerns(record) == [
        {"by": "the data agent", "stage": "Data checks", "concern": CONCERNS[0][1]},
        {"by": "the QA agent", "stage": "Model checks", "concern": CONCERNS[1][1]}]
    assert t.approval_summary(record) == "The new model is a little better."
    assert t.short_reason(record) == "All 9 checks passed · ⚠️ 2 concerns"
    assert "The agents raised 2 concerns: read them before deciding." in t.summary(record, "decide", None)
    for classic in records.values():  # classic runs have neither
        assert t.concerns(classic) == [] and t.approval_summary(classic) is None
        assert "concern" not in t.short_reason(classic) + t.summary(classic, "decide", None)


def test_a_run_an_agent_stopped_says_who_stopped_it(records):
    record = as_agentic_run(records[AWAITING], concerns=[], summary=None)
    record["outcome"] = {"status": "stopped", "stage": "qa", "reason": "qa agent: stop: too risky"}
    record["decisions"][-1] |= {"decision": "stop", "decided_by": "qa_agent"}
    assert t.short_reason(record) == "Stopped by the QA agent"
    assert ("The pipeline stopped at the model checks: stopped by the QA agent, although no automatic check "
            "failed.") in t.summary(record, "stopped", None)
    record["decisions"][-1]["decided_by"] = "agent_guard"
    assert "the safety guard, because an agent did not reach a decision" in t.summary(record, "stopped", None)


def test_every_run_and_release_names_its_pipeline(records, deployments):
    assert {t.pipeline_label(r) for r in records.values()} == {"Classic"}
    agentic = as_agentic_run(records[AWAITING], concerns=[], summary=None)
    assert t.pipeline_label(agentic) == "Agentic"
    assert t.pipeline_label(agentic, long=True) == "Agentic pipeline: AI agents decide, within the automatic checks"
    assert {r["Pipeline"] for r in t.release_rows(deployments)} == {"Classic"}
    assert t.pipeline_label({"pipeline": None}) == ""  # a release refused before any model was resolved


def test_agentic_runs_show_each_agents_decision_and_rationale(records):
    record = as_agentic_run(records[AWAITING], concerns=[], summary="s")
    assert [(d["stage"], d["agent"], d["decision"], d["override"]) for d in t.agent_decisions(record)] == [
        ("Data checks", "the data agent", "go on", None), ("Training", "the training agent", "go on", None),
        ("Model checks", "the QA agent", "ask for approval", None)]
    assert t.agent_decisions(record)[0]["rationale"] == "The data evidence looks sound."
    record["decisions"][0]["decided_by"] = "quality_gate"  # the gate floor overrode the data agent
    assert "an agent can never pass a failed check" in t.agent_decisions(record)[0]["override"]
    for classic in records.values():  # classic runs have no agent
        assert t.agent_decisions(classic) == []


def test_releases_say_who_decided_and_agentic_ones_what_the_release_agent_wrote(deployments):
    by_id = {r["deployment_id"]: r for r in deployments}
    promoted, manual = by_id["deploy-20261030T010106Z-0b5dad"], by_id["deploy-20261030T010720Z-32ab1d"]
    assert t.release_decision(promoted) == {"by": "the automatic checks", "decision": "promote"}
    assert t.release_decision(manual) == {"by": "an operator (LukeAmmor)", "decision": "roll back"}
    assert t.release_decision(by_id["deploy-20261030T010613Z-4b646d"]) is None  # refused: nothing decided
    assert all(t.release_agent(r) is None for r in deployments)  # classic releases have no agent
    agentic = copy.deepcopy(promoted) | {"pipeline": "agentic"}
    agentic["decision"] = {
        "decision": "rollback", "reason": "canary checks failed", "decided_by": "canary_checks", "details": {},
        "concerns": [{"concern": "The new version never started.", "raised_by": "release_agent", "at": "t"}],
        "agent": {"agent": "release", "decision": "promote", "rationale": "Looked fine.",
                  "release_summary": "The new version was removed; clients kept the current one."}}
    shown = t.release_agent(agentic)
    assert shown["decision"] == "promote" and shown["rationale"] == "Looked fine."
    assert shown["concerns"] == ["The new version never started."]
    assert shown["summary"] == "The new version was removed; clients kept the current one."
    assert "an agent can never promote after a failed check" in shown["override"]
    row = t.release_rows([agentic])[0]
    assert (row["Pipeline"], row["Decided by"]) == ("Agentic", "the release checks")


def test_steps_end_with_the_human_decision_and_the_release(records):
    labels = [(label, icon) for label, icon, _ in t.steps(records[AWAITING], "decide")]
    assert labels == [("Data checks", "✅"), ("Training", "✅"), ("Registration", "✅"), ("Model checks", "✅"),
                      ("Human decision", "⏳"), ("Release", "⚪")]
    assert t.steps(records[STOPPED], "stopped") == [("Data checks", "🛑", "3 s")]


def test_the_gate_configuration_is_never_shown(records, deployments):
    # The gate's file, hash and switched-off rules stay out of everything the interface renders.
    for record in records.values():
        status = t.run_status(record, None, None, None)
        shown = json.dumps([t.check_rows(record, "data"), t.check_rows(record, "qa"), t.short_reason(record),
                            t.summary(record, status, None), t.steps(record, status)])
        assert record["gate"]["path"] not in shown and "quality_gate" not in shown and "ablation" not in shown
        assert record["gate"]["sha256"] not in shown
        assert "disabled" not in shown and "skipped" not in shown


def test_every_release_outcome_has_words(deployments):
    for report in deployments:
        assert not t.release_label(report).startswith("•"), report["outcome"]["status"]
    rows = t.release_rows(deployments)
    crash = next(r for r in rows if "crash" in r["Model"])
    assert crash["Result"] == "↩️ Rolled back automatically" and crash["Started by"] == "GitHub Actions · LukeAmmor"


# --- its storage policy -------------------------------------------------------------------------

def test_policy_writes_only_the_approval_path_and_never_reads_models_or_data():
    # Proven live by tests/test_access_ui.py; this pins the intent next to the code.
    policy = json.loads((RESULTS.parent.parent.parent / "infra" / "iam" / "policies" / "approval-ui.json").read_text())
    allowed = {}
    for statement in policy["Statement"]:
        assert statement["Effect"] == "Allow"
        for action in statement["Action"]:
            allowed.setdefault(action, set()).update(statement["Resource"])
    assert allowed["s3:PutObject"] == {"arn:aws:s3:::models/candidates/*/approval.json",
                                       "arn:aws:s3:::models/production.json",
                                       "arn:aws:s3:::reports/runs/*/approval.json"}
    assert set(allowed) == {"s3:ListBucket", "s3:GetBucketLocation", "s3:GetObject", "s3:PutObject"}
    reads = allowed["s3:GetObject"]
    assert not any("model.skops" in r or r.endswith("models/*") or r.endswith("candidates/*") for r in reads)
    assert not any(b in r for r in reads | allowed["s3:ListBucket"]
                   for b in ("raw-data", "processed-data", "mlflow-artifacts"))
