"""Unit tests (no network) for the data agent (agents/data_agent.py) and the stage decision
it leads to (agents/decision.py): the gate floor, fail closed, escalation, the tool rules
of Block E. The LLM is the deterministic fake (tests/fake_llm.py); evidence comes from the
shared tools on synthetic tables."""
import pytest

from agents import data_agent, definitions
from agents.llm import LLMError
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from tests.fake_llm import FakeLLM, call, diligent_data_agent, text, tool_results
from tests.fakes import credit_table
from tools import data
from tools.quality_gate import evaluate_data, load_gate

GATE = load_gate()
SCENARIOS = load_config()["scenarios"]
UPLOAD = "upload-01"


def evidence(df):
    return evaluate_data(df, GATE), data.profile(df)


def decide(df, replies, **fake):
    gate_result, profile = evidence(df)
    llm = FakeLLM(replies, **fake)
    return data_agent.decide(gate_result, upload_id=UPLOAD, profile=profile, make_chat=FakeLLM.factory(llm)), llm


def faulty(name):
    return apply_scenario(credit_table(2000), SCENARIOS[name], data.TARGET, data.SENSITIVE)


def test_proceed_on_a_passing_upload():
    result, llm = decide(credit_table(2000), diligent_data_agent(UPLOAD))
    assert result["decision"] == "proceed" and result["decided_by"] == "data_agent"
    assert result["reason"] == "data agent: proceed: Every check passed."
    assert result["details"] == {"agent_decision": "proceed", "agent_status": "decided", "gate_passed": True,
                                 "floor_applied": False, "failed_rules": [], "concerns": 0}
    assert result["concerns"] == [] and result["llm"]["calls"] == 3
    assert llm.num_ctx == definitions.AGENTS["data"]["num_ctx"]
    agent = result["agent"]
    assert agent["agent"] == "data" and agent["status"] == "decided" and agent["rationale"] == "Every check passed."
    assert agent["definition_sha256"] == definitions.hashes("data")["definition_sha256"]
    assert agent["llm"] == FakeLLM.RUNTIME and len(agent["llm_calls"]) == 3
    assert [c["tool"] for c in agent["tool_calls"]] == ["get_data_profile", "get_quality_checks", "submit_decision"]


def test_the_agent_stops_a_failing_upload_itself():
    result, _ = decide(faulty("fault-missing-values"), diligent_data_agent(UPLOAD))
    assert result["decision"] == "stop" and result["decided_by"] == "data_agent"
    assert result["details"]["failed_rules"] == ["max_missing_ratio"] and not result["details"]["floor_applied"]


def test_the_gate_is_a_floor_the_agent_cannot_pass():
    replies = [call("get_data_profile", upload_id=UPLOAD), call("get_quality_checks", upload_id=UPLOAD),
               call("submit_decision", upload_id=UPLOAD, decision="proceed", rationale="Looks usable to me.")]
    result, _ = decide(faulty("fault-duplicates"), replies)
    assert result["decision"] == "stop" and result["decided_by"] == "quality_gate"
    assert result["details"]["agent_decision"] == "proceed" and result["details"]["floor_applied"]
    assert result["reason"] == ("data gate failed (max_duplicate_ratio); the data agent chose proceed: "
                                "Looks usable to me.")


def test_escalate_continues_with_the_concerns_for_the_approver():
    def men_few(profile):
        share = profile["sensitive_share"]["1"]
        return f"Group 1 is only {share:.0%} of the rows." if share < 0.2 else None

    result, _ = decide(faulty("fault-biased-sample"), diligent_data_agent(UPLOAD, concern_when=men_few))
    assert result["decision"] == "proceed" and result["decided_by"] == "data_agent"
    assert result["details"]["agent_decision"] == "escalate" and result["details"]["concerns"] == 1
    (concern,) = result["concerns"]
    assert concern["raised_by"] == "data_agent" and concern["concern"].startswith("Group 1 is only")
    assert set(concern) == {"concern", "raised_by", "at"}  # the run record's concern fields
    assert result["agent"]["concerns"] == [concern["concern"]]


def test_escalate_without_a_concern_is_refused():
    replies = [call("get_data_profile", upload_id=UPLOAD), call("get_quality_checks", upload_id=UPLOAD),
               call("submit_decision", upload_id=UPLOAD, decision="escalate", rationale="Unsure."),
               call("raise_concern", upload_id=UPLOAD, message="The age range looks narrow."),
               call("submit_decision", upload_id=UPLOAD, decision="escalate", rationale="See the concern.")]
    result, llm = decide(credit_table(2000), replies)
    refused = result["agent"]["tool_calls"][2]
    assert not refused["ok"] and "escalate needs at least one concern" in refused["error"]
    assert result["details"]["agent_decision"] == "escalate" and len(result["concerns"]) == 1


def test_a_decision_before_the_evidence_is_refused():
    replies = [call("submit_decision", upload_id=UPLOAD, decision="proceed", rationale="Fine."),
               call("get_data_profile", upload_id=UPLOAD),
               call("submit_decision", upload_id=UPLOAD, decision="proceed", rationale="Fine."),
               call("get_quality_checks", upload_id=UPLOAD),
               call("submit_decision", upload_id=UPLOAD, decision="proceed", rationale="Fine.")]
    result, llm = decide(credit_table(2000), replies)
    errors = [c["error"] for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert errors == ["read the evidence first: call get_data_profile and get_quality_checks",
                      "read the evidence first: call get_quality_checks"]
    assert result["decision"] == "proceed"


def test_every_tool_checks_the_upload_id():
    for tool in definitions.AGENTS["data"]["tools"]:
        assert "upload_id" in tool["required"], tool["name"]
    replies = [call("get_data_profile", upload_id="upload-02"), call("get_data_profile", upload_id=UPLOAD),
               call("get_quality_checks", upload_id=UPLOAD),
               call("raise_concern", upload_id="upload-1", message="x"),
               call("submit_decision", upload_id="upload-07", decision="stop", rationale="x"),
               call("submit_decision", upload_id=UPLOAD, decision="proceed", rationale="Checked.")]
    result, llm = decide(credit_table(2000), replies)
    refused = [c for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert [c["tool"] for c in refused] == ["get_data_profile", "raise_concern", "submit_decision"]
    assert all("this review is for upload 'upload-01'" in c["error"] for c in refused)
    assert result["concerns"] == [] and result["decision"] == "proceed"


def test_results_hold_what_the_descriptions_promise():
    replies = [call("get_data_profile", upload_id=UPLOAD), call("get_quality_checks", upload_id=UPLOAD),
               lambda messages: text(str(tool_results(messages)))]
    result, llm = decide(credit_table(2000), replies)
    results = tool_results(llm.requests[-1]["messages"])
    profile = results["get_data_profile"]["profile"]
    assert {"rows", "columns", "dtypes", "numeric"} <= set(profile)  # size, columns and types, statistics
    checks = results["get_quality_checks"]
    assert set(checks) == {"upload_id", "passed", "checks"}
    assert all(set(c) == {"rule", "status", "value", "threshold", "detail"} for c in checks["checks"])
    assert result["decision"] == "stop" and result["decided_by"] == "agent_guard"  # the plain answer


def test_an_unreachable_llm_stops_the_run():
    result, _ = decide(credit_table(2000), [], runtime_error="Ollama /api/tags: URLError: refused")
    assert result["decision"] == "stop" and result["decided_by"] == "agent_guard"
    assert result["reason"] == ("the data agent did not decide, run stopped (fail closed): LLM unavailable: "
                                "Ollama /api/tags: URLError: refused")
    assert result["llm"] == {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}
    assert result["agent"]["llm"] is None and result["details"]["agent_status"] == "failed"


def test_an_agent_failure_on_a_failing_upload_is_still_the_gate_floor():
    result, _ = decide(faulty("fault-schema-change"), [LLMError("Ollama /api/chat: TimeoutError: timed out")])
    assert result["decision"] == "stop" and result["decided_by"] == "quality_gate"
    assert "the data agent did not decide: LLM call failed" in result["reason"]


@pytest.mark.parametrize("replies, error", [
    ([text("The data looks fine, proceed.")], "plain answer where a tool call was expected"),
    ([call("get_data_profile", upload_id=UPLOAD)] * 12, "no decision after 10 LLM calls (limit 10)"),
])
def test_an_agent_that_does_not_decide_fails_closed(replies, error):
    result, _ = decide(credit_table(2000), replies)
    assert result["decision"] == "stop" and result["decided_by"] == "agent_guard"
    assert error in result["reason"] and result["details"]["agent_decision"] is None
