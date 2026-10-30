"""What every stage agent shares: its tools, built around the evidence its stage hands it,
the Block E tool rules, the review loop and the stage decision.

Each agent module (data_agent, training_agent, qa_agent) names its evidence tools and what
each returns; this module binds them, with raise_concern, write_approval_summary (QA only)
and submit_decision, to the definitions in agents/definitions.py. The tools read nothing
but what the stage handed over: no storage, no file, no gate config. Tool rules:

  1. every tool checks the ID it is given (the upload or the run under review) and
     refuses any other with a clear error;
  2. each evidence tool returns what its description promises: the ID and the evidence;
  3. a plain answer where a call was expected stops the review (agents/graph.py);
  4. submit_decision is refused until every evidence tool has been read, and escalate
     until a concern has been raised. An agent that writes the approval summary must
     write it before it asks for approval or escalates, and cannot write it before the
     evidence was read: an approval request never goes out without its evidence.
"""
from typing import Callable

from agents import definitions
from agents.decision import stage_decision
from agents.graph import Limits, Tool, ToolError, not_started, run_agent
from agents.llm import LLMError

SUMMARY_TOOL = "write_approval_summary"


def tools(agent: str, *, id_field: str, subject: str, evidence: dict[str, Callable[[], dict]]) -> list[Tool]:
    """The tools of `agent` for one review of `subject`. `evidence`: evidence tool name ->
    function returning its result (the ID is added)."""
    definitions_ = definitions.AGENTS[agent]["tools"]
    noun = id_field.removesuffix("_id")
    writes_summary = any(d["name"] == SUMMARY_TOOL for d in definitions_)
    read: set[str] = set()
    concerns: list[str] = []
    summaries: list[str] = []

    def checked(arguments: dict) -> None:
        if arguments[id_field] != subject:
            raise ToolError(f"unknown {noun} id {arguments[id_field]!r}: this review is for {noun} {subject!r}")

    def evidence_read() -> None:
        unread = sorted(set(evidence) - read)
        if unread:
            raise ToolError("read the evidence first: call " + " and ".join(unread))

    def reader(name: str) -> Callable[[dict], dict]:
        def run(arguments: dict) -> dict:
            checked(arguments)
            read.add(name)
            return {id_field: subject} | evidence[name]()
        return run

    def raise_concern(arguments: dict) -> dict:
        checked(arguments)
        concerns.append(arguments["message"])
        return {id_field: subject, "recorded": True, "concerns_raised": len(concerns)}

    def write_approval_summary(arguments: dict) -> dict:
        checked(arguments)
        evidence_read()
        summaries.append(arguments["summary"])
        return {id_field: subject, "recorded": True}

    def submit_decision(arguments: dict) -> dict:
        checked(arguments)
        evidence_read()
        decision = arguments["decision"]
        if decision == "escalate" and not concerns:
            raise ToolError("escalate needs at least one concern: call raise_concern first")
        if writes_summary and decision != "stop" and not summaries:
            raise ToolError(f"{decision} needs the approval summary: call {SUMMARY_TOOL} first")
        return {id_field: subject, "recorded": True, "decision": decision}

    run = {name: reader(name) for name in evidence} | {
        "raise_concern": raise_concern, SUMMARY_TOOL: write_approval_summary, "submit_decision": submit_decision}
    missing = {d["name"] for d in definitions_} - set(run)
    if missing:
        raise ValueError(f"{agent} agent: no function for tools {sorted(missing)}")
    return [Tool.bind(d, run[d["name"]]) for d in definitions_]


def review(agent: str, *, task: dict, tools: list[Tool], make_chat) -> tuple[dict, dict | None]:
    """(review, LLM runtime). `make_chat(num_ctx)` returns the LLM client (a fake in tests)."""
    spec = definitions.AGENTS[agent]
    try:
        chat = make_chat(spec["num_ctx"])
        runtime = chat.runtime()
    except LLMError as e:
        return not_started(f"LLM unavailable: {e}"), None
    result = run_agent(system_prompt=definitions.system_prompt(agent), task=spec["task"].format(**task),
                       tools=tools, chat=chat, limits=Limits(**spec["limits"]))
    return result, runtime


def decide(agent: str, *, forward: str, gate_result: dict | None, task: dict, tools: list[Tool], make_chat) -> dict:
    """The stage decision (agents/decision.py) after one review by `agent`."""
    result, runtime = review(agent, task=task, tools=tools, make_chat=make_chat)
    record = {"agent": agent, **definitions.hashes(agent), "llm": runtime}
    return stage_decision(agent=agent, review=result, forward=forward, gate_result=gate_result, record=record)
