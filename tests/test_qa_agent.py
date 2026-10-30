"""Unit tests (no network) for the QA agent (agents/qa_agent.py) and the stage decision it
leads to: the QA gate floor, the approval summary rules, escalation, the Block E tool rules,
and what the evidence view keeps of the QA evaluation. The LLM is the deterministic fake
(tests/fake_llm.py); the evaluation is the QA stage's own code on synthetic tables
(tests/fakes.py qa_evaluation)."""
import json

import pytest

from agents import definitions, evidence, qa_agent
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from tests.fake_llm import FakeLLM, call, calls, diligent_qa_agent, text, tool_results
from tests.fakes import PRODUCTION_RUN_ID, QA_RUN_ID, credit_table, qa_evaluation
from tools import data
from tools.quality_gate import load_gate

GATE = load_gate()
RUN = QA_RUN_ID


@pytest.fixture(scope="module")
def passing():
    return qa_evaluation(credit_table(2000), GATE)


@pytest.fixture(scope="module")
def failing():
    """A candidate trained on a label-shifted table: the QA gate fails (target_drift, at least)."""
    shifted = apply_scenario(credit_table(3000), load_config()["scenarios"]["fault-label-shift"], data.TARGET,
                             data.SENSITIVE)
    evaluation, gate_result = qa_evaluation(shifted, GATE)
    assert "target_drift" in failed_rules(gate_result)
    return evaluation, gate_result


def failed_rules(gate_result):
    return [r["rule"] for r in gate_result["rules"] if r["status"] == "fail"]


def decide(evidence_, replies):
    evaluation, gate_result = evidence_
    llm = FakeLLM(replies)
    return qa_agent.decide(gate_result, run_id=RUN, evaluation=evaluation, make_chat=FakeLLM.factory(llm)), llm


def read_both():
    return calls(("get_evaluation", {"run_id": RUN}), ("get_quality_checks", {"run_id": RUN}))


def test_request_approval_with_the_summary_for_the_approver(passing):
    result, llm = decide(passing, diligent_qa_agent(RUN, summary="Same quality as production; nothing stood out."))
    assert result["decision"] == "request_approval" and result["decided_by"] == "qa_agent"
    assert result["details"]["agent_decision"] == "request_approval" and not result["details"]["floor_applied"]
    agent = result["agent"]
    assert agent["approval_summary"] == "Same quality as production; nothing stood out."
    assert agent["definition_sha256"] == definitions.hashes("qa")["definition_sha256"]
    assert [c["tool"] for c in agent["tool_calls"]] == ["get_evaluation", "get_quality_checks",
                                                         "write_approval_summary", "submit_decision"]
    assert llm.num_ctx == definitions.NUM_CTX and result["llm"]["calls"] == 3
    json.dumps(result, allow_nan=False)


def test_the_qa_gate_is_a_floor_the_agent_cannot_pass(failing):
    replies = [read_both(), call("write_approval_summary", run_id=RUN, summary="Looks fine."),
               call("submit_decision", run_id=RUN, decision="request_approval", rationale="Good AUC.")]
    result, _ = decide(failing, replies)
    failed = failed_rules(failing[1])
    assert result["decision"] == "stop" and result["decided_by"] == "quality_gate"
    assert result["reason"] == f"qa gate failed ({', '.join(failed)}); the qa agent chose request_approval: Good AUC."
    assert result["details"]["failed_rules"] == failed and result["details"]["floor_applied"]


def test_the_agent_stops_a_failing_candidate_itself(failing):
    result, _ = decide(failing, diligent_qa_agent(RUN))
    assert result["decision"] == "stop" and result["decided_by"] == "qa_agent"
    assert result["agent"]["approval_summary"] is None  # a stop needs no summary


def test_the_agent_may_stop_a_candidate_that_passed_the_gate(passing):
    replies = [read_both(), call("submit_decision", run_id=RUN, decision="stop", rationale="Too risky.")]
    result, _ = decide(passing, replies)
    assert result["decision"] == "stop" and result["decided_by"] == "qa_agent"
    assert result["details"]["gate_passed"] and result["reason"] == "qa agent: stop: Too risky."


def test_escalate_requests_approval_with_the_concerns(passing):
    def thin(evaluation):
        return "Check the robustness numbers." if evaluation["robustness"] else None

    result, _ = decide(passing, diligent_qa_agent(RUN, concern_when=thin))
    assert result["decision"] == "request_approval" and result["details"]["agent_decision"] == "escalate"
    assert result["concerns"] == [{"concern": "Check the robustness numbers.", "raised_by": "qa_agent",
                                   "at": result["concerns"][0]["at"]}]


def test_approval_needs_the_summary_and_the_summary_needs_the_evidence(passing):
    replies = [call("write_approval_summary", run_id=RUN, summary="Early."),
               read_both(),
               call("submit_decision", run_id=RUN, decision="request_approval", rationale="Fine."),
               call("raise_concern", run_id=RUN, message="A note."),
               call("submit_decision", run_id=RUN, decision="escalate", rationale="See the note."),
               call("write_approval_summary", run_id=RUN, summary="Read this."),
               call("submit_decision", run_id=RUN, decision="escalate", rationale="See the note.")]
    result, _ = decide(passing, replies)
    errors = [c["error"] for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert errors == ["read the evidence first: call get_evaluation and get_quality_checks",
                      "request_approval needs the approval summary: call write_approval_summary first",
                      "escalate needs the approval summary: call write_approval_summary first"]
    assert result["agent"]["approval_summary"] == "Read this." and result["details"]["agent_decision"] == "escalate"


def test_every_tool_checks_the_run_id(passing):
    for tool in definitions.AGENTS["qa"]["tools"]:
        assert "run_id" in tool["required"], tool["name"]
    other = "agentic-20261030T120000Z-ffffff"
    replies = [call("get_evaluation", run_id=other), read_both(),
               call("raise_concern", run_id=PRODUCTION_RUN_ID, message="x"),
               call("write_approval_summary", run_id=other, summary="x"),
               call("submit_decision", run_id=other, decision="stop", rationale="x"),
               call("submit_decision", run_id=RUN, decision="stop", rationale="Checked.")]
    result, _ = decide(passing, replies)
    refused = [c for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert [c["tool"] for c in refused] == ["get_evaluation", "raise_concern", "write_approval_summary",
                                            "submit_decision"]
    assert all(f"this review is for run '{RUN}'" in c["error"] for c in refused)
    assert result["concerns"] == [] and result["agent"]["approval_summary"] is None


def test_results_hold_what_the_descriptions_promise(passing):
    result, llm = decide(passing, [read_both(), lambda messages: text("done")])
    results = tool_results(llm.requests[-1]["messages"])
    shown = results["get_evaluation"]
    # performance, fairness, robustness, comparison with production, drift per column and for the label
    assert set(shown) == {"run_id", "holdout_rows", "performance", "fairness", "robustness",
                          "comparison_with_production", "data_drift", "target_drift"}
    assert {"roc_auc", "brier", "precision", "recall"} <= set(shown["performance"])
    assert shown["fairness"]["by_group"] and "roc_auc_delta" in shown["comparison_with_production"]
    assert all(set(c) == {"score", "drifted"} for c in shown["data_drift"]["columns"].values())
    assert set(results["get_quality_checks"]) == {"run_id", "passed", "checks"}
    assert result["decided_by"] == "agent_guard"  # the plain answer


def test_the_evaluation_view_keeps_every_metric_and_no_reference(passing):
    evaluation, _ = passing
    shown = evidence.evaluation(evaluation)
    for section in ("performance", "fairness", "robustness", "target_drift"):
        assert shown[section] == evaluation[section]
    drift, full = shown["data_drift"], evaluation["data_drift"]
    assert drift["threshold"] == 0.1 and sorted(sum(drift["columns_by_method"].values(), [])) == sorted(full["columns"])
    for name, column in full["columns"].items():
        assert drift["columns"][name] == {"score": column["score"], "drifted": column["drifted"]}
        assert name in drift["columns_by_method"][column["method"]]
    comparison = dict(evaluation["comparison"])
    assert comparison.pop("production_run_id") == PRODUCTION_RUN_ID and comparison.pop("production_model")
    assert shown["comparison_with_production"] == comparison
    text_ = json.dumps(shown)
    for reference in ("bucket", "version_id", "sha256", "fingerprint", ".parquet", PRODUCTION_RUN_ID):
        assert reference not in text_


def test_without_a_production_model_the_view_says_so():
    evaluation, _ = qa_evaluation(credit_table(1500), GATE, production=False)
    assert evidence.evaluation(evaluation)["comparison_with_production"] == {
        "production_model": "none yet: this would be the first model in production"}
