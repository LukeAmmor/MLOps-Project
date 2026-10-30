"""What each agent of the agentic pipeline is given apart from the evidence: its system
prompt, task, tools and limits, and the LLM settings.

Standard library only: the host-side orchestrator imports it to record the hashes in every
run record (decision_layer), and the agents in the step containers build their requests
from it, so both read the same definition.

Prompts state the agent's role and general responsibilities only, never a fault scenario
(blinding; tests/test_agent_visibility.py checks the wording). They are frozen before
Phase 5: a later change gets a new version (a new prompts/<agent>.v<N>.md file, a new
version number here) and a logged reason.

Hashes recorded per agent: prompt_sha256 (the prompt file) and definition_sha256 (canonical
JSON of everything the agent is given apart from the evidence: prompt, task, tools, LLM
settings, context size, limits).
"""
import hashlib
import json
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts"
LAYER_MODULE = "pipeline_agentic/layer.py"

# Block E recommendation, accepted by the owner (2026-10-26): thinking off, greedy decoding.
# The seed is fixed (it only matters if sampling ever changes); num_predict caps a runaway
# reply, and a reply cut there fails the agent. The context size is set per agent (num_ctx).
LLM = {"model": "qwen3.5:9b", "think": False, "options": {"temperature": 0, "seed": 2026, "num_predict": 1024}}


def _upload_id() -> dict:
    return {"type": "string", "description": "The upload under review, exactly as given in the task."}


def _run_id() -> dict:
    return {"type": "string", "description": "The pipeline run under review, exactly as given in the task."}


def _deployment_id() -> dict:
    return {"type": "string", "description": "The release under review, exactly as given in the task."}


# Every agent: the same limits and context size. One num_ctx for all of them also keeps
# Ollama from reloading the model between stages (it reloads when num_ctx changes).
LIMITS = {"max_llm_calls": 10, "max_calls_per_message": 4, "timeout_s": 300, "call_timeout_s": 120}
NUM_CTX = 8192


RAISE_CONCERN = ("Record one concern for the person who approves the model: a problem in the evidence they should "
                 "know about. One concern per call.")
CONCERN_MESSAGE = {"type": "string", "description": "The concern in one or two sentences, citing the evidence."}
RATIONALE = {"type": "string", "description": "Why, in a few sentences, citing the evidence."}
QUALITY_CHECKS = ("Results of the automated quality checks that ran on the {subject}: whether it passed, and for each "
                  "check its status (pass or fail), measured value, threshold and a short detail.")


# Tool definitions as the model sees them. Every parameter is a string; "enum" restricts its
# values. A terminal tool ends the agent's review. agents/stage_agent.py binds each name to its
# function, around the evidence the agent's module hands it (agents/data_agent.py, ...).
AGENTS = {
    "data": {
        "version": 1,
        "prompt": "data.v1.md",
        "task": "A new upload has arrived: {upload_id}. Review it and decide.",
        "num_ctx": 8192,
        "limits": {"max_llm_calls": 10, "max_calls_per_message": 4, "timeout_s": 300, "call_timeout_s": 120},
        "tools": [
            {"name": "get_data_profile",
             "description": "Profile of the upload, computed on the raw table before any cleaning: its size, its "
                            "columns and their types, and summary statistics.",
             "properties": {"upload_id": _upload_id()},
             "required": ["upload_id"], "terminal": False},
            {"name": "get_quality_checks",
             "description": "Results of the automated quality checks that ran on the upload: whether it passed, "
                            "and for each check its status (pass or fail), measured value, threshold and a short "
                            "detail.",
             "properties": {"upload_id": _upload_id()},
             "required": ["upload_id"], "terminal": False},
            {"name": "raise_concern",
             "description": "Record one concern for the person who approves the model: a problem in the evidence "
                            "they should know about. One concern per call.",
             "properties": {"upload_id": _upload_id(),
                            "message": {"type": "string",
                                        "description": "The concern in one or two sentences, citing the evidence."}},
             "required": ["upload_id", "message"], "terminal": False},
            {"name": "submit_decision",
             "description": "Your final decision on the upload, with its rationale. Call it once, last: it ends "
                            "the review.",
             "properties": {"upload_id": _upload_id(),
                            "decision": {"type": "string", "enum": ["proceed", "escalate", "stop"],
                                         "description": "proceed: fit for training; escalate: usable, but a person "
                                                        "must review your concerns before the model reaches "
                                                        "production; stop: must not be used for training."},
                            "rationale": {"type": "string",
                                          "description": "Why, in a few sentences, citing the evidence."}},
             "required": ["upload_id", "decision", "rationale"], "terminal": True},
        ],
    },
    "training": {
        "version": 1,
        "prompt": "training.v1.md",
        "task": "A model has just been trained in pipeline run {run_id}. Review the training run and decide.",
        "num_ctx": NUM_CTX,
        "limits": LIMITS,
        "tools": [
            {"name": "get_training_results",
             "description": "Results of the training run, measured on the training data only: cross-validated ROC "
                            "AUC (mean and spread over the folds), ROC AUC on the training data itself, the number "
                            "of training rows and the positive label rate; and the configuration it was trained "
                            "with: model type, input features, columns left out, seed and settings.",
             "properties": {"run_id": _run_id()},
             "required": ["run_id"], "terminal": False},
            {"name": "raise_concern", "description": RAISE_CONCERN,
             "properties": {"run_id": _run_id(), "message": CONCERN_MESSAGE},
             "required": ["run_id", "message"], "terminal": False},
            {"name": "submit_decision",
             "description": "Your final decision on the trained model, with its rationale. Call it once, last: it "
                            "ends the review.",
             "properties": {"run_id": _run_id(),
                            "decision": {"type": "string", "enum": ["proceed", "escalate", "stop"],
                                         "description": "proceed: the model goes on to evaluation; escalate: it "
                                                        "goes on, but a person must review your concerns before "
                                                        "the model reaches production; stop: it must not go on."},
                            "rationale": RATIONALE},
             "required": ["run_id", "decision", "rationale"], "terminal": True},
        ],
    },
    "qa": {
        "version": 1,
        "prompt": "qa.v1.md",
        "task": "A candidate model from pipeline run {run_id} has been evaluated. Review it and decide.",
        "num_ctx": NUM_CTX,
        "limits": LIMITS,
        "tools": [
            {"name": "get_evaluation",
             "description": "Evaluation of the candidate model by the QA step. On a fixed held-out set of clients "
                            "it never saw in training: its performance (ranking quality, calibration, and results "
                            "at its decision threshold), its fairness metrics (the same results for each value of "
                            "the attribute used for fairness checks, and the largest gaps between them), its "
                            "robustness (what perturbed copies of the held-out inputs do to its results), and its "
                            "comparison with the current production model on the same clients. Also the drift of "
                            "its training data from the reference data, per column and for the label.",
             "properties": {"run_id": _run_id()},
             "required": ["run_id"], "terminal": False},
            {"name": "get_quality_checks", "description": QUALITY_CHECKS.format(subject="candidate"),
             "properties": {"run_id": _run_id()},
             "required": ["run_id"], "terminal": False},
            {"name": "raise_concern", "description": RAISE_CONCERN,
             "properties": {"run_id": _run_id(), "message": CONCERN_MESSAGE},
             "required": ["run_id", "message"], "terminal": False},
            {"name": "write_approval_summary",
             "description": "Write the summary that the person who approves the model reads before deciding: what "
                            "was checked, what the results mean, and anything they should weigh. Call it once, "
                            "after reading the evidence and before you request approval or escalate.",
             "properties": {"run_id": _run_id(),
                            "summary": {"type": "string",
                                        "description": "A short paragraph in plain language for a reader who is not "
                                                       "a data scientist, citing the evidence."}},
             "required": ["run_id", "summary"], "terminal": False},
            {"name": "submit_decision",
             "description": "Your final decision on the candidate model, with its rationale. Call it once, last: it "
                            "ends the review.",
             "properties": {"run_id": _run_id(),
                            "decision": {"type": "string", "enum": ["request_approval", "escalate", "stop"],
                                         "description": "request_approval: put it before the person who approves "
                                                        "models for production; escalate: put it before them, but "
                                                        "they must review your concerns first; stop: it must not "
                                                        "reach production."},
                            "rationale": RATIONALE},
             "required": ["run_id", "decision", "rationale"], "terminal": True},
        ],
    },
    "release": {
        "version": 1,
        "prompt": "release.v1.md",
        "task": "The approved model of pipeline run {run_id} is being released to clients as {deployment_id}. "
                "Review the release and decide.",
        "num_ctx": NUM_CTX,
        "limits": LIMITS,
        "tools": [
            {"name": "get_deployment",
             "description": "The release under review: the model being released, the version of the service that "
                            "served clients before it, how the new version was started next to it and how much of "
                            "the traffic it receives, and where the new version stands now.",
             "properties": {"deployment_id": _deployment_id()},
             "required": ["deployment_id"], "terminal": False},
            {"name": "get_release_checks",
             "description": "Results of the automated checks that ran on the new version, in order, stopping at the "
                            "first one that failed: whether all of them passed, and for each check its target, "
                            "status (pass or fail), a short summary and its details.",
             "properties": {"deployment_id": _deployment_id()},
             "required": ["deployment_id"], "terminal": False},
            {"name": "raise_concern",
             "description": "Record one concern for the people responsible for the service: a problem in the "
                            "evidence they should know about. One concern per call.",
             "properties": {"deployment_id": _deployment_id(), "message": CONCERN_MESSAGE},
             "required": ["deployment_id", "message"], "terminal": False},
            {"name": "write_release_summary",
             "description": "Write the release summary that the people responsible for the service read: what was "
                            "checked, what the results mean, and what happens to the new version. Call it once, "
                            "after reading the evidence and before you decide.",
             "properties": {"deployment_id": _deployment_id(),
                            "summary": {"type": "string",
                                        "description": "A short paragraph in plain language for a reader who is not "
                                                       "an engineer, citing the evidence."}},
             "required": ["deployment_id", "summary"], "terminal": False},
            {"name": "submit_decision",
             "description": "Your final decision on the new version, with its rationale. Call it once, last: it "
                            "ends the review.",
             "properties": {"deployment_id": _deployment_id(),
                            "decision": {"type": "string", "enum": ["promote", "rollback"],
                                         "description": "promote: the new version replaces the current one for all "
                                                        "clients; rollback: the new version is removed and the "
                                                        "current one keeps serving all clients."},
                            "rationale": RATIONALE},
             "required": ["deployment_id", "decision", "rationale"], "terminal": True},
        ],
    },
}


def system_prompt(agent: str) -> str:
    return (PROMPTS / AGENTS[agent]["prompt"]).read_text(encoding="utf-8")


def definition(agent: str) -> dict:
    """Everything `agent` is given apart from the evidence."""
    spec = AGENTS[agent]
    return {"agent": agent, "version": spec["version"], "system_prompt": system_prompt(agent), "task": spec["task"],
            "tools": spec["tools"], "llm": LLM, "num_ctx": spec["num_ctx"], "limits": spec["limits"]}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hashes(agent: str) -> dict:
    spec = AGENTS[agent]
    canonical = json.dumps(definition(agent), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"version": spec["version"], "prompt": f"agents/prompts/{spec['prompt']}",
            "prompt_sha256": _sha256((PROMPTS / spec["prompt"]).read_bytes()),
            "definition_sha256": _sha256(canonical.encode("utf-8"))}


def decision_layer(agents=None) -> dict:
    """The run record's decision_layer for the agentic pipeline."""
    names = sorted(AGENTS) if agents is None else agents
    return {"kind": "llm_agents", "module": LAYER_MODULE, "llm": LLM, "agents": {a: hashes(a) for a in names}}
