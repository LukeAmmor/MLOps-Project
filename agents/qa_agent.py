"""QA agent: reads the evaluation of a candidate model, decides request_approval, escalate or
stop, and writes the plain-language summary the human approver reads.

Its evidence tools (agents/definitions.py "qa") are views of what the QA step computed for
this run: the evaluation on the holdout (performance, fairness, robustness, comparison with
production) with the drift summaries, without storage references (agents/evidence.py
evaluation); and the QA gate result, of which it sees only the rules that ran. Never the
HTML reports: they stay for humans.

The QA gate is its floor: when it failed, the candidate is stopped whatever the agent
decides. The approval summary is kept in the run record (outputs.agent.approval_summary),
and the approval interface shows it next to the evidence.
"""
from agents import evidence, stage_agent

AGENT = "qa"


def tools(run_id: str, evaluation: dict, gate_result: dict):
    return stage_agent.tools(AGENT, id_field="run_id", subject=run_id, evidence={
        "get_evaluation": lambda: evidence.evaluation(evaluation),
        "get_quality_checks": lambda: evidence.visible_gate(gate_result),
    })


def decide(gate_result: dict, *, run_id: str, evaluation: dict, make_chat) -> dict:
    """The QA stage's decision (agents/decision.py), on top of the QA gate."""
    return stage_agent.decide(AGENT, forward="request_approval", gate_result=gate_result, task={"run_id": run_id},
                              tools=tools(run_id, evaluation, gate_result), make_chat=make_chat)
