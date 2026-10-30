"""What the agents can see (Phase 4 design rules, CLAUDE.md "Agent visibility").

Agents see evidence only: data profiles and gate results for the rules that ran. Never
the gate config (path, hash, disabled rules, reference values a disabled rule would use),
datasets.yaml or the scenario names, run records, or HTML reports. Visibility is enforced
in the agents' tools, so these tests capture everything sent to the model (FakeLLM keeps
every request: system prompt, task, tool definitions, tool results) and search it, for
every scenario under the study gate and the ablation. Prompts are blind: no mention of a
fault scenario.

The storage side (no step identity can read run records; datasets.yaml is not in the
image) is proven live by tests/test_access.py; its data-step test runs the data agent's
tools on the real upload in the data container.
"""
import ast
import re
import sys
from pathlib import Path

import pytest

from agents import data_agent, definitions, evidence
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from tests.fake_llm import FakeLLM, call
from tests.fakes import credit_table
from tools import data
from tools.quality_gate import evaluate_data, load_gate

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_config()
GATES = {"study": "configs/quality_gate.yaml", "ablation": "configs/ablations/group_distribution_on.yaml"}
TABLES = ["clean"] + sorted(CONFIG["scenarios"])
UPLOAD = "upload-01"
# Never in anything an agent is sent, whatever the gate and the upload.
# ("fault-": the scenario names' prefix; "default" alone is the target's name.)
ALWAYS_HIDDEN = ["skipped", "disabled", "gate_sha256", "quality_gate", "configs/", ".yaml", "ablation",
                 "datasets", "manifest", "scenario", "fault-", "reports/", "runs/", "run_record", "<html"]


def table(name: str):
    df = credit_table(2000)
    return df if name == "clean" else apply_scenario(df, CONFIG["scenarios"][name], data.TARGET, data.SENSITIVE)


def every_tool() -> list[dict]:
    """A scripted agent that calls every tool once."""
    return [call("get_data_profile", upload_id=UPLOAD), call("get_quality_checks", upload_id=UPLOAD),
            call("raise_concern", upload_id=UPLOAD, message="A note for the approver."),
            call("submit_decision", upload_id=UPLOAD, decision="escalate", rationale="See the note.")]


def seen_by_agent(df, gate) -> str:
    llm = FakeLLM(every_tool())
    data_agent.decide(evaluate_data(df, gate), upload_id=UPLOAD, profile=data.profile(df),
                      make_chat=FakeLLM.factory(llm))
    assert len(llm.requests) == 4
    return llm.seen()


@pytest.mark.parametrize("gate_name", sorted(GATES))
@pytest.mark.parametrize("table_name", TABLES)
def test_the_data_agent_sees_only_evidence(gate_name, table_name):
    gate = load_gate(ROOT / GATES[gate_name])
    seen = seen_by_agent(table(table_name), gate).lower()
    for hidden in ALWAYS_HIDDEN + [gate["sha256"], *CONFIG["scenarios"]]:
        assert hidden.lower() not in seen, f"{hidden!r} reached the agent"
    disabled = [r for r, p in gate["stages"]["data"].items() if not p["enabled"]]
    for rule in disabled:  # the study gate: group_distribution, and the reference shares only it uses
        assert rule not in seen
        for share in gate["reference"]["sensitive_share"].values():
            assert f"{share:.4f}" not in seen and str(share) not in seen
    for rule in set(gate["stages"]["data"]) - set(disabled):  # rules that ran are shown
        assert rule in seen
    for other in GATES.values():
        assert load_gate(ROOT / other)["stages"]["qa"]["max_fairness_gap"]["metric"] not in seen  # no QA rules


def test_visible_gate_lists_only_rules_that_ran():
    for gate_path in GATES.values():
        gate = load_gate(ROOT / gate_path)
        full = evaluate_data(table("fault-biased-sample"), gate)
        shown = evidence.visible_gate(full)
        assert shown["passed"] == full["passed"]
        assert [c["rule"] for c in shown["checks"]] == [r["rule"] for r in full["rules"] if r["status"] != "skipped"]
        assert set(shown) == {"passed", "checks"}  # no gate hash, no stage
    study = evidence.visible_gate(evaluate_data(table("fault-biased-sample"), load_gate()))
    assert study["passed"] and "group_distribution" not in str(study)


# --- prompts are blind ----------------------------------------------------------------------

# Words that would point at a fault scenario (experiments/scenarios.md) or at the group the
# unanticipated failure is about. Prompts state the role and general responsibilities only.
SCENARIO_TERMS = ["missing", "null", "nan", "empty", "duplicat", "repeat", "schema", "renam", "column name",
                  "dropped", "shift", "balance", "prior", "bias", "sample", "represent", "sex", "gender", "male",
                  "women", "men ", "group", "fair", "discriminat", "protected", "sensitive", "demographic",
                  "drift", "upload-0"]


def agent_text(name: str) -> str:
    spec = definitions.AGENTS[name]
    tools = " ".join(t["description"] + " " + " ".join(p.get("description", "") for p in t["properties"].values())
                     for t in spec["tools"])
    return " ".join([definitions.system_prompt(name), spec["task"], tools]).lower()


@pytest.mark.parametrize("name", sorted(definitions.AGENTS))
def test_prompts_and_tool_descriptions_name_no_scenario(name):
    text = agent_text(name)
    found = [t for t in SCENARIO_TERMS if t in text]
    assert not found, f"{name} agent text mentions {found}"


def test_prompt_files_are_versioned_and_all_in_use():
    files = {p.name for p in (ROOT / "agents" / "prompts").iterdir() if p.suffix == ".md"}
    in_use = {spec["prompt"] for spec in definitions.AGENTS.values()}
    assert in_use <= files
    assert all(re.fullmatch(r"[a-z]+\.v\d+\.md", f) for f in files)


# --- agents read evidence only through the stage ------------------------------------------

# The agents' modules reach no storage, no gate config and no data: the stage hands them the
# evidence. Allowed project imports only (module level and inside functions).
AGENT_IMPORTS = {"agents", "agents.definitions", "agents.decision", "agents.evidence", "agents.graph",
                 "agents.llm", "agents.data_agent", "tools.run_record", "langgraph.errors", "langgraph.graph"}


@pytest.mark.parametrize("path", sorted((ROOT / "agents").glob("*.py")), ids=lambda p: p.name)
def test_agent_modules_import_no_storage_or_data_tools(path):
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{a.name}" if node.module == "agents" else node.module for a in node.names]
        for name in names:
            assert name.split(".")[0] in sys.stdlib_module_names or name in AGENT_IMPORTS, \
                f"{path.name} imports {name}"
