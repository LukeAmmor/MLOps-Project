"""What the agents can see (Phase 4 design rules, CLAUDE.md "Agent visibility").

Agents see evidence only: data profiles, training metrics, the QA evaluation and gate
results for the rules that ran, the release checks. Never the gate config (path, hash,
disabled rules, reference values a disabled rule would use), datasets.yaml or the scenario
names, run records, HTML reports, or where anything is stored; the release agent never sees
the human approval, the image's fault label or another run's id. Visibility is enforced in the agents'
tools, so these tests capture everything sent to the model (FakeLLM keeps every request:
system prompt, task, tool definitions, tool results) and search it, for every scenario
under the study gate and the ablation (QA: the uploads that can reach it). Prompts are
blind: no mention of a fault scenario.

The storage side (no step identity can read run records; datasets.yaml is not in the
image) is proven live by tests/test_access.py; it also runs the data agent's tools on the
real upload in the data container and the QA agent's on a real evaluation in the QA one.
"""
import ast
import re
import sys
from pathlib import Path

import pytest

from agents import data_agent, definitions, evidence, qa_agent, training_agent
from pipeline_agentic import layer
from pipeline_classic import rules, steps
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from tests.fake_llm import FakeLLM, call, calls, diligent_release_agent
from tests.fakes import (
    COMMIT,
    PRODUCTION_RUN_ID,
    QA_RUN_ID,
    FakeCluster,
    MemoryS3,
    candidate,
    credit_table,
    image,
    qa_evaluation,
)
from tools import release
from tools import data
from tools.quality_gate import evaluate_data, load_gate
from tools.training import dump_model, train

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


# --- the training and QA agents -------------------------------------------------------------

# Never in what the QA agent is sent: where things are stored, other runs' ids, the data
# stage's rules.
QA_HIDDEN = ["bucket", "version_id", "sha256", ".parquet", "fingerprint", PRODUCTION_RUN_ID, "classic-",
             "required_schema", "max_missing_ratio", "max_duplicate_ratio", "label_distribution", "group_distribution"]
# The uploads that can reach QA under some gate: the data gate stops the others.
QA_TABLES = ["clean", "fault-biased-sample", "fault-label-shift"]


def every_qa_tool() -> list[dict]:
    return [calls(("get_evaluation", {"run_id": QA_RUN_ID}), ("get_quality_checks", {"run_id": QA_RUN_ID})),
            call("raise_concern", run_id=QA_RUN_ID, message="A note for the approver."),
            call("write_approval_summary", run_id=QA_RUN_ID, summary="A summary."),
            call("submit_decision", run_id=QA_RUN_ID, decision="escalate", rationale="See the note.")]


@pytest.mark.parametrize("gate_name", sorted(GATES))
@pytest.mark.parametrize("table_name", QA_TABLES)
def test_the_qa_agent_sees_only_evidence(gate_name, table_name):
    gate = load_gate(ROOT / GATES[gate_name])
    evaluation, gate_result = qa_evaluation(table(table_name), gate)
    llm = FakeLLM(every_qa_tool())
    qa_agent.decide(gate_result, run_id=QA_RUN_ID, evaluation=evaluation, make_chat=FakeLLM.factory(llm))
    assert len(llm.requests) == 4
    seen = llm.seen().lower()
    for hidden in ALWAYS_HIDDEN + QA_HIDDEN + [gate["sha256"], *CONFIG["scenarios"]]:
        assert hidden.lower() not in seen, f"{hidden!r} reached the agent"
    for rule in gate["stages"]["qa"]:  # every QA rule is enabled in both gates: all are shown
        assert rule in seen


def test_the_training_agent_sees_only_its_metrics_and_parameters():
    _, metrics, params = train(credit_table(1500))
    llm = FakeLLM([call("get_training_results", run_id=QA_RUN_ID),
                   call("submit_decision", run_id=QA_RUN_ID, decision="proceed", rationale="Fine.")])
    training_agent.decide(run_id=QA_RUN_ID, metrics=metrics, params=params, make_chat=FakeLLM.factory(llm))
    seen = llm.seen().lower()
    for hidden in ALWAYS_HIDDEN + QA_HIDDEN + ["holdout"]:  # the holdout belongs to QA
        assert hidden.lower() not in seen, f"{hidden!r} reached the agent"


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
                  "women", "men ", "group", "share", "fair", "discriminat", "protected", "sensitive", "demographic",
                  "drift", "upload-0"]
# The QA agent's tool descriptions may name what its tools return: the fairness metrics and
# the drift summaries the course requires at QA, whose rule names (max_fairness_gap,
# target_drift) its gate results show anyway. Chosen by the owner (2026-10-30). Its prompt
# keeps the full list, and so does every other agent.
ALLOWED_IN_TOOLS = {"qa": {"fair", "drift"}}
# Words that would point at a failing-deployment scenario (serving/faults/), for every agent.
# ("fault" as a word only: "default" is the target's name.)
DEPLOYMENT_TERMS = ["crash", "broken", "invert", "deliberate", "wrong score", "wrong_score", "inject", "1 - p"]
FAULT_WORD = re.compile(r"\bfault")


def tool_text(name: str) -> str:
    return " ".join(t["description"] + " " + " ".join(p.get("description", "") for p in t["properties"].values())
                    for t in definitions.AGENTS[name]["tools"]).lower()


@pytest.mark.parametrize("name", sorted(definitions.AGENTS))
def test_prompts_and_tool_descriptions_name_no_scenario(name):
    prompt = " ".join([definitions.system_prompt(name), definitions.AGENTS[name]["task"]]).lower()
    found = [t for t in SCENARIO_TERMS + DEPLOYMENT_TERMS if t in prompt] + FAULT_WORD.findall(prompt)
    assert not found, f"{name} agent prompt or task mentions {found}"
    allowed = ALLOWED_IN_TOOLS.get(name, set())
    found = [t for t in SCENARIO_TERMS + DEPLOYMENT_TERMS if t in tool_text(name) and t not in allowed]
    assert not found + FAULT_WORD.findall(tool_text(name)), f"{name} agent tool descriptions mention {found}"


def test_the_qa_allowance_is_used_and_nothing_more():
    assert {t for t in SCENARIO_TERMS if t in tool_text("qa")} == ALLOWED_IN_TOOLS["qa"]


def test_prompt_files_are_versioned_and_all_in_use():
    files = {p.name for p in (ROOT / "agents" / "prompts").iterdir() if p.suffix == ".md"}
    in_use = {spec["prompt"] for spec in definitions.AGENTS.values()}
    assert in_use <= files
    assert all(re.fullmatch(r"[a-z]+\.v\d+\.md", f) for f in files)


# --- the release agent ------------------------------------------------------------------------

RELEASE_RUN = "agentic-20261030T120000Z-abc123"
APPROVER, APPROVAL_REASON = "Approver-Name-Q", "Reason-Text-Q"


@pytest.fixture(scope="module")
def release_models():
    return {seed: dump_model(train(credit_table(1200, seed=seed))[0]) for seed in (1, 2)}


@pytest.mark.parametrize("kind, fault", [("good", None), ("wrong_scores", "wrong_scores"), ("crash", "crash")])
def test_the_release_agent_sees_only_evidence(release_models, monkeypatch, kind, fault):
    # Production (another run) serves; the approved agentic run is released, its image healthy
    # or one of the failing-deployment scenarios, labelled as such in the release's image field.
    s3 = MemoryS3()
    candidate(s3, PRODUCTION_RUN_ID, release_models[1])
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": release_models[1], "git_commit": COMMIT},
                           image("b"): {"kind": kind, "model_bytes": release_models[2], "git_commit": COMMIT}})
    first = {"ref": image("a"), "git_commit": COMMIT, "fault": None}
    release.deploy(s3, cluster, deployment_id="deploy-20261030T120000Z-000000", run_id=PRODUCTION_RUN_ID, image=first,
                   requested={"by": "t", "via": "manual", "target": PRODUCTION_RUN_ID},
                   decide=steps._release_decider(rules), sleep=lambda _: None)
    candidate(s3, RELEASE_RUN, release_models[2], approver=APPROVER, reason=APPROVAL_REASON)
    deployment_id = "deploy-20261030T130000Z-0a0b0c"
    llm = FakeLLM(diligent_release_agent(deployment_id))
    monkeypatch.setattr(layer, "make_chat", FakeLLM.factory(llm))
    report = release.deploy(s3, cluster, deployment_id=deployment_id, run_id=RELEASE_RUN,
                            image={"ref": image("b"), "git_commit": COMMIT, "fault": fault},
                            requested={"by": "t", "via": "manual", "target": RELEASE_RUN},
                            decide=steps._release_decider(layer), pipeline="agentic", sleep=lambda _: None)
    assert report["decision"]["decided_by"] == "release_agent"
    seen = llm.seen()
    assert RELEASE_RUN in seen and deployment_id in seen
    hidden = [w for w in ALWAYS_HIDDEN + [APPROVER, APPROVAL_REASON, PRODUCTION_RUN_ID, "wrong_scores", "deliberate",
                                          "candidates/", "deployments/", "version_id", "bucket"]
              if w in seen]
    assert not hidden and not FAULT_WORD.findall(seen.lower())


# --- agents read evidence only through the stage ------------------------------------------

# The agents' modules reach no storage, no gate config and no data: the stage hands them the
# evidence. Allowed project imports only (module level and inside functions).
AGENT_IMPORTS = {"agents", "agents.definitions", "agents.decision", "agents.evidence", "agents.graph",
                 "agents.llm", "agents.stage_agent", "agents.data_agent", "agents.training_agent", "agents.qa_agent",
                 "tools.run_record", "langgraph.errors", "langgraph.graph"}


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
