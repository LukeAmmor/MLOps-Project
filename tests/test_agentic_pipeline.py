"""Unit tests (no network) for the agentic pipeline: one stage implementation shared with
the classic pipeline, the data stage decided by the data agent (in-memory S3, fake LLM),
and the host orchestrator (fake runner)."""
import inspect
import io
import json
import sys

import pytest

from agents import definitions
from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from pipeline_agentic import layer
from pipeline_agentic import run as agentic_run
from pipeline_agentic import steps as agentic_steps
from pipeline_classic import rules, steps
from pipeline_classic import run as classic_run
from tests.fake_llm import FakeLLM, call, diligent_data_agent
from tests.fakes import MemoryS3, credit_table
from tools import data
from tools import run_record as rr
from tools.datasets import to_parquet_bytes
from tools.quality_gate import load_gate
from tools.storage import put_versioned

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
    assert agentic_steps.STAGES == ("data", "training", "register", "qa", "record_gate_decision")


def test_agents_not_built_yet_are_refused():
    for name, args in (("after_training", ({}, {})), ("after_qa_gate", ({}, {})), ("after_canary_checks", ([],))):
        with pytest.raises(NotImplementedError, match="Block [JK]"):
            getattr(layer, name)(*args)


@pytest.mark.parametrize("stage", ["approve", "release_deploy", "release_status"])
def test_the_agentic_entry_point_offers_only_pipeline_stages(monkeypatch, stage):
    monkeypatch.setenv("PIPELINE_STEP", steps.STEP_OF[stage])
    monkeypatch.setattr(sys, "argv", ["steps", stage])
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert agentic_steps.main() == 2


# --- the data stage, decided by the data agent ---------------------------------------------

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
    # The record shows what the agent saw: the profile it read is the stage's profile.
    profile_result = json.loads(agent["transcript"][2]["content"])
    assert profile_result["profile"] == result["outputs"]["profile"]
    json.dumps(result, allow_nan=False)


def test_agentic_data_stage_stops_a_faulty_upload_and_stores_nothing(s3, monkeypatch):
    df = apply_scenario(credit_table(2000), SCENARIOS["fault-missing-values"], data.TARGET, data.SENSITIVE)
    upload(s3, df)
    use_llm(monkeypatch, diligent_data_agent("upload-01"))
    result = steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF}, layer)
    assert result["decision"]["decision"] == "stop" and "processed" not in result["outputs"]
    assert s3.keys("processed-data") == [] and not result["gate"]["passed"]


def test_the_classic_stage_result_is_unchanged(s3):
    upload(s3, credit_table(2000))
    result = steps.run("data", {"run_id": RUN_ID.replace("agentic", "classic"), "upload_id": "upload-01",
                                "gate": GATE_REF})
    assert set(result) == {"outputs", "decision", "gate", "artifacts", "cpu_s", "step_runtime_s"}
    assert "agent" not in result["outputs"] and result["decision"]["decided_by"] == "fixed_rules"


# --- the orchestrator (host side), with a fake runner ---------------------------------------

def fake_runner(monkeypatch, s3, replies):
    """Runs the stage in-process, as the data container would (in-memory S3, fake LLM)."""
    use_llm(monkeypatch, replies)
    seen = []

    def run(stage, step, inputs):
        seen.append((stage, step, inputs))
        times = {"started_at": rr.utc_now()}
        result = json.loads(json.dumps(steps.run(stage, inputs, layer)))
        return {"status": "completed", "result": result, "error": None, "ended_at": rr.utc_now()} | times

    return run, seen


def test_execute_stage_builds_the_run_record_so_far(s3, monkeypatch):
    def concern(profile):
        return "Note for the approver." if profile["rows"] else None

    upload(s3, credit_table(2000))
    runner, seen = fake_runner(monkeypatch, s3, diligent_data_agent("upload-01", concern_when=concern))
    record, result = agentic_run.execute_stage(stage="data", upload_id="upload-01", gate=GATE_REF, author="tester",
                                               via="manual", code=CODE, runner=runner)
    assert seen[0][:2] == ("data", "data") and seen[0][2]["run_id"] == record["run_id"]
    assert record["pipeline"] == "agentic" and record["run_id"].startswith("agentic-")
    assert record["decision_layer"] == definitions.decision_layer()
    (stage,) = record["stages"]
    assert stage["llm"]["calls"] == 4 and stage["outputs"]["agent"]["decision"] == "escalate"
    assert record["decisions"][0]["decided_by"] == "data_agent" and record["decisions"][0]["decision"] == "proceed"
    assert record["concerns"] == [{"stage": "data", "concern": "Note for the approver.", "raised_by": "data_agent",
                                   "at": record["concerns"][0]["at"]}]
    assert record["dataset"]["sha256"] and record["gate"]["results"]["data"]["passed"]
    assert record["outcome"] is None  # not a complete run: never validated or stored
    json.dumps(record, allow_nan=False)


def test_a_record_finished_from_the_agentic_stage_validates(s3, monkeypatch):
    """The shape the run record will have when Block J completes the run: schema unchanged."""
    df = apply_scenario(credit_table(2000), SCENARIOS["fault-duplicates"], data.TARGET, data.SENSITIVE)
    upload(s3, df)
    runner, _ = fake_runner(monkeypatch, s3, [call("get_data_profile", upload_id="upload-01"),
                                              call("get_quality_checks", upload_id="upload-01"),
                                              call("submit_decision", upload_id="upload-01", decision="proceed",
                                                   rationale="Fine.")])
    record, _ = agentic_run.execute_stage(stage="data", upload_id="upload-01", gate=GATE_REF, author="tester",
                                          via="manual", code=CODE, runner=runner)
    rr.finish(record, "stopped", stage="data", reason=record["decisions"][-1]["reason"])
    assert rr.validate(record)["decisions"][0]["decided_by"] == "quality_gate"


def test_a_definition_mismatch_fails_the_run(s3, monkeypatch):
    upload(s3, credit_table(2000))
    runner, _ = fake_runner(monkeypatch, s3, diligent_data_agent("upload-01"))
    monkeypatch.setattr(definitions, "decision_layer", lambda: {
        "kind": "llm_agents", "agents": {"data": {"definition_sha256": "0" * 64}}})
    with pytest.raises(classic_run.PipelineError, match="this commit records 0000"):
        agentic_run.execute_stage(stage="data", upload_id="upload-01", gate=GATE_REF, author="tester", via="manual",
                                  code=CODE, runner=runner)


def test_a_failed_stage_is_recorded_without_a_decision():
    def runner(stage, step, inputs):
        return {"status": "failed", "result": None, "error": "Traceback\nRuntimeError: boom",
                "started_at": rr.utc_now(), "ended_at": rr.utc_now()}

    record, result = agentic_run.execute_stage(stage="data", upload_id="upload-01", gate=GATE_REF, author="tester",
                                               via="manual", code=CODE, runner=runner)
    assert record["stages"][0]["status"] == "failed" and record["decisions"] == [] and result == {}


def test_image_paths_include_the_agents():
    assert {"agents", "pipeline_agentic"} <= set(classic_run.IMAGE_PATHS)
