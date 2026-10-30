"""Data agent: reads the evidence on a new upload and decides proceed, escalate or stop.

Its tools (agents/definitions.py "data") are views of what the data step's shared tools
computed for this upload: the profile (tools.data.profile) and the data gate result
(tools.quality_gate.evaluate_data), of which it sees only the rules that ran
(agents/evidence.py). They read nothing else (agents/stage_agent.py), so the run record's
data stage shows exactly the evidence the agent had (outputs.profile).

The data gate is its floor: when it failed, the upload is stopped whatever the agent decides.
"""
from agents import evidence, stage_agent

AGENT = "data"


def tools(upload_id: str, profile: dict, gate_result: dict):
    return stage_agent.tools(AGENT, id_field="upload_id", subject=upload_id, evidence={
        "get_data_profile": lambda: {"profile": profile},
        "get_quality_checks": lambda: evidence.visible_gate(gate_result),
    })


def decide(gate_result: dict, *, upload_id: str, profile: dict, make_chat) -> dict:
    """The data stage's decision (agents/decision.py), on top of the data gate."""
    return stage_agent.decide(AGENT, forward="proceed", gate_result=gate_result, task={"upload_id": upload_id},
                              tools=tools(upload_id, profile, gate_result), make_chat=make_chat)
