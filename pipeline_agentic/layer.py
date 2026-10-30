"""Decision layer of the agentic pipeline: LLM agents, one per decision point.

The counterpart of pipeline_classic/rules.py, with the same functions and arguments: the
shared stages (pipeline_classic/steps.py) call these instead of the fixed rules, and
nothing else changes. Each agent runs inside its stage's step container, with that step's
identity, and sees only the evidence the stage hands it. Each function returns the stage
decision (agents/decision.py: gate floor, fail closed) plus what the run record keeps of
the agent: its concerns, its LLM usage, and its review (stage outputs, "agent").

Block I: the data agent. The training and QA agents come in Block J, the release agent in
Block K; until then their decision points are not available in this pipeline.
"""
from agents import data_agent
from agents.llm import OllamaChat

DECIDED_BY = "llm_agents"  # default only: every agent decision names who made it


def make_chat(num_ctx: int) -> OllamaChat:
    """The LLM client for one agent (the unit tests replace it with a fake LLM)."""
    return OllamaChat.from_env(num_ctx=num_ctx)


def after_data_gate(gate_result: dict, evidence: dict) -> dict:
    """Data step, on the raw upload: the data agent decides on top of the data gate."""
    return data_agent.decide(gate_result, upload_id=evidence["upload_id"], profile=evidence["profile"],
                             make_chat=make_chat)


def after_training(metrics: dict, evidence: dict) -> dict:
    raise NotImplementedError("the training agent comes in Phase 4 Block J")


def after_qa_gate(gate_result: dict, evidence: dict) -> dict:
    raise NotImplementedError("the QA agent comes in Phase 4 Block J")


def after_canary_checks(checks: list[dict]) -> dict:
    raise NotImplementedError("the release agent comes in Phase 4 Block K")
