"""Unit tests (no network) for the agentic pipeline: one stage implementation shared with
the classic pipeline, the data, training and QA stages decided by their agents (in-memory
S3, fake LLM, MLflow stubbed), and the host orchestrator (fake runner): the classic
orchestrator's code with the agents' layer, every agent stage checked against this
commit's definitions. The release agent: tests/test_release_agent.py."""
import inspect
import io
import json
import sys

import pytest

import tools.training
from agents import definitions
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from pipeline_agentic import layer
from pipeline_agentic import run as agentic_run
from pipeline_agentic import steps as agentic_steps
from pipeline_classic import rules, steps
from pipeline_classic import run as classic_run
from tests.fake_llm import FakeLLM, diligent_data_agent, diligent_qa_agent, diligent_training_agent
from tests.fakes import MemoryS3, credit_table
from tools import data, registry
from tools import run_record as rr
from tools.datasets import to_parquet_bytes
from tools.quality_gate import load_gate
from tools.storage import put_versioned
from tools.training import dump_model, train

GATE = load_gate()
GATE_REF = {"path": "configs/quality_gate.yaml", "sha256": GATE["sha256"]}
CODE = {"git_commit": "f" * 40, "git_dirty": False, "image_id": "sha256:" + "b" * 64}
RUN_ID = "agentic-20261030T120000Z-abc123"
SCENARIOS = load_config()["scenarios"]


# --- one stage implementation, two decision layers ------------------------------------------

DECISION_POINTS = ["after_data_gate", "after_training", "after_qa_gate", "after_canary_checks"]


@pytest.mark.parametrize("name", DECISION_POINTS)
def test_both_layers_offer_the_same_decision_points(name):
    classic, agentic = inspect.signature(getattr(rules, name)), inspect.signature(getattr(layer, name))
    assert list(classic.parameters) == list(agentic.parameters)


def test_the_agentic_steps_are_the_classic_stages():
    assert set(agentic_steps.STAGES) <= set(steps.STAGES)
    assert agentic_steps.STAGES == ("data", "training", "register", "qa", "record_gate_decision", "release_deploy")


def test_each_layer_names_its_pipeline_and_its_record():
    assert (rules.PIPELINE, layer.PIPELINE) == ("classic", "agentic")
    assert rules.decision_layer() == classic_run.DECISION_LAYER
    assert layer.decision_layer() == definitions.decision_layer()


@pytest.mark.parametrize("stage", ["approve", "release_prepare", "release_rollback", "release_status"])
def test_the_agentic_entry_point_offers_only_pipeline_stages(monkeypatch, stage):
    monkeypatch.setenv("PIPELINE_STEP", steps.STEP_OF[stage])
    monkeypatch.setattr(sys, "argv", ["steps", stage])
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert agentic_steps.main() == 2


# --- the stages, decided by the agents ------------------------------------------------------

@pytest.fixture
def s3(monkeypatch):
    store = MemoryS3()
    monkeypatch.setattr(steps, "s3_client", lambda: store)
    return store


def use_llm(monkeypatch, replies) -> FakeLLM:
    llm = FakeLLM(replies)
    monkeypatch.setattr(layer, "make_chat", FakeLLM.factory(llm))
    return llm


def upload(s3, df, upload_id="upload-01"):
    put_versioned(s3, data.UPLOAD_BUCKET, data.UPLOAD_KEY_TEMPLATE.format(upload_id=upload_id),
                  to_parquet_bytes(df), {"upload-id": upload_id})


def tool_result(agent: dict, index: int = 2) -> dict:
    """A tool result in the agent's transcript (0: the task, 1: the first calls, 2: their first result)."""
    return json.loads(agent["transcript"][index]["content"])


def test_agentic_data_stage_cleans_and_stores_a_passing_upload(s3, monkeypatch):
    upload(s3, credit_table(2000))
    use_llm(monkeypatch, diligent_data_agent("upload-01"))
    result = steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF}, layer)
    assert result["decision"]["decision"] == "proceed" and result["decision"]["decided_by"] == "data_agent"
    assert set(result["decision"]) == {"decision", "reason", "decided_by", "details"}  # the run record's fields
    assert result["outputs"]["cleaning"]["rows_out"] == 2000
    assert s3.keys("processed-data") == ["clean/upload-01/credit_default.parquet"]
    assert result["llm"]["calls"] == 3 and result["concerns"] == []
    agent = result["outputs"]["agent"]
    assert agent["status"] == "decided" and agent["definition_sha256"] == definitions.hashes("data")["definition_sha256"]
    assert tool_result(agent)["profile"] == result["outputs"]["profile"]  # the record shows what the agent saw
    json.dumps(result, allow_nan=False)


def test_agentic_data_stage_stops_a_faulty_upload_and_stores_nothing(s3, monkeypatch):
    df = apply_scenario(credit_table(2000), SCENARIOS["fault-missing-values"], data.TARGET, data.SENSITIVE)
    upload(s3, df)
    use_llm(monkeypatch, diligent_data_agent("upload-01"))
    result = steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF}, layer)
    assert result["decision"]["decision"] == "stop" and "processed" not in result["outputs"]
    assert s3.keys("processed-data") == [] and not result["gate"]["passed"]


def test_agentic_training_stage_is_decided_by_the_training_agent(s3, monkeypatch):
    processed = data.store_clean(s3, "upload-01", credit_table(1500), "u" * 64)
    mlflow_run = {"experiment": "credit-default", "experiment_id": "1", "run_id": "m" * 32,
                  "artifact": "model/model.skops"}
    monkeypatch.setattr(tools.training, "log_to_mlflow", lambda **kwargs: mlflow_run)
    use_llm(monkeypatch, diligent_training_agent(RUN_ID))
    result = steps.run("training", {"run_id": RUN_ID, "pipeline": "agentic", "author": "tester",
                                    "dataset_id": "upload-01", "upload_sha256": "u" * 64, "processed": processed},
                       layer)
    assert result["decision"]["decision"] == "proceed" and result["decision"]["decided_by"] == "training_agent"
    assert result["outputs"]["mlflow"] == mlflow_run and result["llm"]["calls"] == 2
    seen = tool_result(result["outputs"]["agent"])
    assert seen["metrics"] == result["outputs"]["metrics"] and seen["configuration"] == result["outputs"]["params"]


def test_agentic_qa_stage_requests_approval_with_the_summary(s3, monkeypatch):
    train_df = credit_table(1500)
    processed = data.store_clean(s3, "upload-01", train_df, "u" * 64)
    for name, df in (("canonical", credit_table(3000, seed=7)), ("holdout", credit_table(1200, seed=8))):
        put_versioned(s3, data.REFERENCE_BUCKET, data.REFERENCE_KEYS[name], to_parquet_bytes(df))
    metadata = {"pipeline": "agentic", "author": "tester", "git_commit": "f" * 40,
                "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": processed}}
    registry.register_candidate(s3, run_id=RUN_ID, model_bytes=dump_model(train(train_df)[0]), metadata=metadata)
    use_llm(monkeypatch, diligent_qa_agent(RUN_ID, summary="A first model that ranks clients well."))

    qa = steps.run("qa", {"run_id": RUN_ID, "gate": GATE_REF}, layer)
    assert qa["gate"]["passed"] and qa["decision"]["decision"] == "request_approval"
    assert qa["decision"]["decided_by"] == "qa_agent"
    agent = qa["outputs"]["agent"]
    assert agent["approval_summary"] == "A first model that ranks clients well."
    assert tool_result(agent)["performance"] == qa["outputs"]["evaluation"]["performance"]
    assert "<html" not in json.dumps(agent).lower()  # the HTML reports stay for humans

    steps.run("record_gate_decision", {"run_id": RUN_ID, "decision": qa["decision"],
                                       "reports": qa["outputs"]["reports"]}, layer)
    assert registry.status(s3, RUN_ID) == "awaiting_approval"


def test_the_classic_stage_result_is_unchanged(s3):
    upload(s3, credit_table(2000))
    result = steps.run("data", {"run_id": RUN_ID.replace("agentic", "classic"), "upload_id": "upload-01",
                                "gate": GATE_REF})
    assert set(result) == {"outputs", "decision", "gate", "artifacts", "cpu_s", "step_runtime_s"}
    assert "agent" not in result["outputs"] and result["decision"]["decided_by"] == "fixed_rules"


# --- the orchestrator (host side), with a fake runner ---------------------------------------

AGENT_OF = {"data": "data", "training": "training", "qa": "qa"}
USAGE = {"calls": 3, "input_tokens": 3000, "output_tokens": 300, "latency_s": 9.5}


def fake_runner(stop_at=None, fail_at=None, wrong_definition_at=None, concern_at=(), decided_by=None):
    """Plays the stages as the agentic steps would; records the calls."""
    calls = []
    ref = {"bucket": "b", "key": "k", "version_id": "1", "sha256": "c" * 64}

    def run(stage, step, inputs):
        calls.append((stage, step, inputs))
        times = {"started_at": rr.utc_now(), "ended_at": rr.utc_now()}
        if stage == fail_at:
            return {"status": "failed", "result": None, "error": "Traceback\nRuntimeError: boom"} | times
        outputs = {"data": {"upload": ref, "processed": ref},
                   "training": {"mlflow": {"run_id": "m", "artifact": "a"}, "model_sha256": "d" * 64},
                   "register": {"candidate": ref},
                   "qa": {"reports": [{"kind": "evaluation", "bucket": "reports", "key": "qa/k", "sha256": "e" * 64}]},
                   "record_gate_decision": {}}[stage]
        result = {"outputs": outputs, "decision": None, "gate": None, "cpu_s": 1.0, "step_runtime_s": 2.0,
                  "artifacts": outputs.get("reports", [])}
        if stage in AGENT_OF:
            agent = AGENT_OF[stage]
            go = "request_approval" if stage == "qa" else "proceed"
            result["decision"] = {"decision": "stop" if stage == stop_at else go, "reason": f"{agent} agent said so",
                                  "decided_by": decided_by or f"{agent}_agent", "details": {}}
            result["outputs"]["agent"] = {"agent": agent, **definitions.hashes(agent)}
            if stage == wrong_definition_at:
                result["outputs"]["agent"]["definition_sha256"] = "0" * 64
            if decided_by == "fixed_rules":
                del result["outputs"]["agent"]
            result["llm"] = USAGE
            result["concerns"] = ([{"concern": f"a note from {agent}", "raised_by": f"{agent}_agent",
                                    "at": rr.utc_now()}] if stage in concern_at else [])
        if stage in ("data", "qa"):
            result["gate"] = {"stage": stage, "passed": True, "gate_sha256": GATE["sha256"],
                              "rules": [{"rule": "x", "status": "pass", "detail": "d"}]}
        return {"status": "completed", "result": result, "error": None} | times

    return run, calls


def run_pipeline(**kwargs):
    runner, calls = fake_runner(**kwargs)
    record = agentic_run.execute(upload_id="upload-01", gate=GATE_REF, author="tester", via="manual", code=CODE,
                                 runner=runner)
    return rr.validate(record), [(stage, step) for stage, step, _ in calls], calls


def test_a_full_agentic_run_ends_awaiting_approval_with_the_concerns():
    record, stages, calls = run_pipeline(concern_at=("data", "qa"))
    assert stages == [("data", "data"), ("training", "training"), ("register", "registry"), ("qa", "qa"),
                      ("record_gate_decision", "registry")]
    assert record["pipeline"] == "agentic" and record["run_id"].startswith("agentic-")
    assert record["decision_layer"] == definitions.decision_layer()
    assert set(record["decision_layer"]["agents"]) == {"data", "training", "qa", "release"}
    assert record["outcome"] == {"status": "awaiting_approval", "stage": "qa", "reason": "qa agent said so"}
    assert [d["decided_by"] for d in record["decisions"]] == ["data_agent", "training_agent", "qa_agent"]
    assert [(c["stage"], c["raised_by"]) for c in record["concerns"]] == [("data", "data_agent"), ("qa", "qa_agent")]
    assert [s["llm"] for s in record["stages"] if s["stage"] in AGENT_OF] == [USAGE] * 3
    assert calls[1][2]["pipeline"] == "agentic"  # MLflow and the registry record which pipeline trained it


def test_the_training_agent_can_stop_the_run():
    record, stages, _ = run_pipeline(stop_at="training")
    assert stages == [("data", "data"), ("training", "training")]
    assert record["outcome"]["status"] == "stopped" and record["outcome"]["stage"] == "training"
    assert record["candidate"] is None


def test_a_qa_stop_still_records_the_gate_decision():
    record, stages, _ = run_pipeline(stop_at="qa")
    assert stages[-1] == ("record_gate_decision", "registry") and record["outcome"]["status"] == "stopped"


@pytest.mark.parametrize("stage", ["data", "training", "qa"])
def test_a_stage_from_another_agent_definition_fails_the_run(stage):
    record, stages, _ = run_pipeline(wrong_definition_at=stage)
    assert stages[-1][0] == stage and record["outcome"]["status"] == "failed"
    expected = definitions.hashes(stage)["definition_sha256"]
    assert record["outcome"]["reason"] == (f"stage {stage} failed: {stage}: the {stage} agent ran definition "
                                           f"{'0' * 64}, this commit records {expected}")
    before = {"data": [], "training": ["data"], "qa": ["data", "training"]}[stage]
    assert [d["stage"] for d in record["decisions"]] == before  # the failed stage's decision is not recorded


def test_a_stage_decided_without_an_agent_fails_the_run():
    record, _, _ = run_pipeline(decided_by="fixed_rules")
    assert record["outcome"]["status"] == "failed" and record["outcome"]["stage"] == "data"
    assert "its decision comes from no agent of this pipeline (fixed_rules)" in record["outcome"]["reason"]


def test_failures_stop_the_agentic_run_like_the_classic_one():
    record, stages, _ = run_pipeline(fail_at="register")
    assert stages[-1] == ("register", "registry")
    assert record["outcome"] == {"status": "failed", "stage": "register",
                                 "reason": "stage register failed: RuntimeError: boom"}


def test_the_agentic_command_line_is_the_classic_one():
    source = inspect.getsource(agentic_run.main)
    assert "classic.main(" in source and agentic_run.STEPS_MODULE == "pipeline_agentic.steps"


def test_image_paths_include_the_agents():
    assert {"agents", "pipeline_agentic"} <= set(classic_run.IMAGE_PATHS)
