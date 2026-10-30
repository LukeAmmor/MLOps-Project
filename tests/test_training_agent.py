"""Unit tests (no network) for the training agent (agents/training_agent.py): no gate, so
no floor; fail closed; escalation; the Block E tool rules. The LLM is the deterministic fake
(tests/fake_llm.py); the evidence is what tools.training.train returns on a synthetic table."""
import json

import pytest

from agents import definitions, training_agent
from agents.llm import LLMError
from tests.fake_llm import FakeLLM, call, diligent_training_agent, text, tool_results
from tests.fakes import QA_RUN_ID, credit_table
from tools.training import train

RUN = QA_RUN_ID


@pytest.fixture(scope="module")
def trained():
    _, metrics, params = train(credit_table(1500))
    return metrics, params


def decide(trained, replies):
    metrics, params = trained
    llm = FakeLLM(replies)
    return training_agent.decide(run_id=RUN, metrics=metrics, params=params, make_chat=FakeLLM.factory(llm)), llm


def test_proceed_after_reading_the_training_results(trained):
    result, llm = decide(trained, diligent_training_agent(RUN))
    assert result["decision"] == "proceed" and result["decided_by"] == "training_agent"
    assert result["details"] == {"agent_decision": "proceed", "agent_status": "decided", "gate_passed": True,
                                 "floor_applied": False, "failed_rules": [], "concerns": 0}
    assert result["agent"]["definition_sha256"] == definitions.hashes("training")["definition_sha256"]
    assert llm.num_ctx == definitions.NUM_CTX
    json.dumps(result, allow_nan=False)


def test_the_results_are_the_metrics_and_the_configuration(trained):
    metrics, params = trained
    _, llm = decide(trained, [call("get_training_results", run_id=RUN), lambda messages: text("done")])
    results = tool_results(llm.requests[-1]["messages"])["get_training_results"]
    assert results == {"run_id": RUN, "metrics": metrics, "configuration": params}
    # cross-validated AUC (mean, spread), training AUC, rows, positive label rate; model, features, columns left out
    assert {"cv_roc_auc_mean", "cv_roc_auc_std", "train_roc_auc", "train_rows", "train_positive_rate"} <= set(metrics)
    assert {"model", "features", "excluded_columns", "seed"} <= set(params)
    assert "holdout" not in json.dumps(results)  # the holdout belongs to QA


def test_the_agent_can_stop_a_run_there_is_no_floor_to_pass(trained):
    replies = [call("get_training_results", run_id=RUN),
               call("submit_decision", run_id=RUN, decision="stop", rationale="Overfits badly.")]
    result, _ = decide(trained, replies)
    assert result["decision"] == "stop" and result["decided_by"] == "training_agent"
    assert result["reason"] == "training agent: stop: Overfits badly."


def test_escalate_continues_with_the_concern(trained):
    result, _ = decide(trained, diligent_training_agent(RUN, concern_when=lambda r: "The fit is much better on "
                                                                                    "the training data."))
    assert result["decision"] == "proceed" and result["details"]["agent_decision"] == "escalate"
    assert [c["raised_by"] for c in result["concerns"]] == ["training_agent"]


def test_a_decision_before_the_evidence_and_a_wrong_run_id_are_refused(trained):
    replies = [call("submit_decision", run_id=RUN, decision="proceed", rationale="Fine."),
               call("get_training_results", run_id="agentic-20261030T120000Z-ffffff"),
               call("get_training_results", run_id=RUN),
               call("submit_decision", run_id=RUN, decision="proceed", rationale="Fine.")]
    result, _ = decide(trained, replies)
    errors = [c["error"] for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert errors[0] == "read the evidence first: call get_training_results"
    assert errors[1].startswith("unknown run id") and result["decision"] == "proceed"


def test_an_agent_that_does_not_decide_stops_the_run(trained):
    for replies, error in (([text("The model is fine.")], "plain answer where a tool call was expected"),
                           ([LLMError("Ollama /api/chat: TimeoutError: timed out")], "LLM call failed")):
        result, _ = decide(trained, replies)
        assert result["decision"] == "stop" and result["decided_by"] == "agent_guard"
        assert error in result["reason"] and result["details"]["gate_passed"]
