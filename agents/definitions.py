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


# Tool definitions as the model sees them. Every parameter is a string; "enum" restricts its
# values. A terminal tool ends the agent's review. Each agent binds its own functions to these
# names (agents/data_agent.py).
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
