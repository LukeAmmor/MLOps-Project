"""Decision layer of the agentic pipeline: LLM agents, one per decision point.

The counterpart of pipeline_classic/rules.py, with the same functions and arguments: the
shared stages (pipeline_classic/steps.py) call these instead of the fixed rules, and
nothing else changes. Each agent runs inside its stage's step container, with that step's
identity, and sees only the evidence the stage hands it. Each function returns the stage
decision (agents/decision.py: gate floor, fail closed) plus what the run record keeps of
the agent: its concerns, its LLM usage, and its review (stage outputs, "agent").

The data, training and QA agents (Blocks I and J), and the release agent (Block K), which
decides the release of a run this pipeline produced (tools/release.py refuses any other).
"""
from agents import data_agent, definitions, qa_agent, release_agent, training_agent
from agents.llm import OllamaChat

DECIDED_BY = "llm_agents"  # default only: every agent decision names who made it
PIPELINE = "agentic"


def decision_layer() -> dict:
    """The run record's decision_layer: every agent's definition hashes."""
    return definitions.decision_layer()


def make_chat(num_ctx: int) -> OllamaChat:
    """The LLM client for one agent (the unit tests replace it with a fake LLM)."""
    return OllamaChat.from_env(num_ctx=num_ctx)


def after_data_gate(gate_result: dict, evidence: dict) -> dict:
    """Data step, on the raw upload: the data agent decides on top of the data gate."""
    return data_agent.decide(gate_result, upload_id=evidence["upload_id"], profile=evidence["profile"],
                             make_chat=make_chat)


def after_training(metrics: dict, evidence: dict) -> dict:
    """Training step, after the fit: the training agent decides (no gate at training)."""
    return training_agent.decide(run_id=evidence["run_id"], metrics=metrics, params=evidence["params"],
                                 make_chat=make_chat)


def after_qa_gate(gate_result: dict, evidence: dict) -> dict:
    """QA step, on the holdout: the QA agent decides on top of the QA gate and writes the
    approval summary."""
    return qa_agent.decide(gate_result, run_id=evidence["run_id"], evaluation=evidence["evaluation"],
                           make_chat=make_chat)


def after_canary_checks(checks: list[dict], evidence: dict) -> dict:
    """Release step, after the canary checks (a failed check has already rolled the canary
    back): the release agent decides promote or rollback on top of the checks and writes
    the release summary."""
    return release_agent.decide(checks, context=evidence, make_chat=make_chat)
