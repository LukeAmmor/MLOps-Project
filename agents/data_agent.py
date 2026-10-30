"""Data agent: reads the evidence on a new upload and decides proceed, escalate or stop.

Its tools (agents/definitions.py "data") are views of what the data step's shared tools
computed for this upload: the profile (tools.data.profile) and the data gate result
(tools.quality_gate.evaluate_data), of which it sees only the rules that ran
(agents/evidence.py). They read nothing else: no storage, no file, no gate config. So the
run record's data stage shows exactly the evidence the agent had (outputs.profile).

Tool rules (Block E): every tool checks the upload ID it is given; results hold what the
descriptions promise; submit_decision is refused until both evidence tools have been read,
and escalate until at least one concern has been raised.
"""
from agents import definitions, evidence
from agents.decision import stage_decision
from agents.graph import Limits, Tool, ToolError, not_started, run_agent
from agents.llm import LLMError

AGENT = "data"
EVIDENCE_TOOLS = {"get_data_profile", "get_quality_checks"}


def tools(upload_id: str, profile: dict, gate_result: dict) -> list[Tool]:
    read: set[str] = set()
    concerns: list[str] = []

    def checked(arguments: dict) -> None:
        if arguments["upload_id"] != upload_id:
            raise ToolError(f"unknown upload id {arguments['upload_id']!r}: this review is for upload {upload_id!r}")

    def get_data_profile(arguments: dict) -> dict:
        checked(arguments)
        read.add("get_data_profile")
        return {"upload_id": upload_id, "profile": profile}

    def get_quality_checks(arguments: dict) -> dict:
        checked(arguments)
        read.add("get_quality_checks")
        return {"upload_id": upload_id} | evidence.visible_gate(gate_result)

    def raise_concern(arguments: dict) -> dict:
        checked(arguments)
        concerns.append(arguments["message"])
        return {"upload_id": upload_id, "recorded": True, "concerns_raised": len(concerns)}

    def submit_decision(arguments: dict) -> dict:
        checked(arguments)
        if read != EVIDENCE_TOOLS:
            raise ToolError("read the evidence first: call " + " and ".join(sorted(EVIDENCE_TOOLS - read)))
        if arguments["decision"] == "escalate" and not concerns:
            raise ToolError("escalate needs at least one concern: call raise_concern first")
        return {"upload_id": upload_id, "recorded": True, "decision": arguments["decision"]}

    run = {"get_data_profile": get_data_profile, "get_quality_checks": get_quality_checks,
           "raise_concern": raise_concern, "submit_decision": submit_decision}
    return [Tool.bind(d, run[d["name"]]) for d in definitions.AGENTS[AGENT]["tools"]]


def review(upload_id: str, profile: dict, gate_result: dict, make_chat) -> tuple[dict, dict]:
    """(review, runtime). `make_chat(num_ctx)` returns the LLM client (a fake in tests)."""
    spec = definitions.AGENTS[AGENT]
    try:
        chat = make_chat(spec["num_ctx"])
        runtime = chat.runtime()
    except LLMError as e:
        return not_started(f"LLM unavailable: {e}"), None
    result = run_agent(system_prompt=definitions.system_prompt(AGENT), task=spec["task"].format(upload_id=upload_id),
                       tools=tools(upload_id, profile, gate_result), chat=chat, limits=Limits(**spec["limits"]))
    return result, runtime


def decide(gate_result: dict, *, upload_id: str, profile: dict, make_chat) -> dict:
    """The data stage's decision (agents/decision.py), on top of the data gate."""
    result, runtime = review(upload_id, profile, gate_result, make_chat)
    record = {"agent": AGENT, **definitions.hashes(AGENT), "llm": runtime}
    return stage_decision(agent=AGENT, review=result, forward="proceed", gate_result=gate_result, record=record)
