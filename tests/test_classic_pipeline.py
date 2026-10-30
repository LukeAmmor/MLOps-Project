"""Unit tests (no network) for the classic pipeline: the fixed rules, the orchestrator's
stage sequencing (fake runner), the in-container stages (in-memory S3), and the rule
that the host-side modules need only the standard library."""
import ast
import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from pipeline_classic import rules, steps
from pipeline_classic.run import execute
from tests.fakes import MemoryS3, credit_table
from tools import data, registry
from tools import run_record as rr
from tools.datasets import to_parquet_bytes
from tools.quality_gate import evaluate_data, load_gate
from tools.storage import put_versioned
from tools.training import dump_model, train

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = load_config()["scenarios"]
GATE = load_gate()
GATE_REF = {"path": "configs/quality_gate.yaml", "sha256": GATE["sha256"]}
CODE = {"git_commit": "f" * 40, "git_dirty": False, "image_id": "sha256:" + "b" * 64}


def fault(name: str, n: int = 2000) -> pd.DataFrame:
    return apply_scenario(credit_table(n), SCENARIOS[name], data.TARGET, data.SENSITIVE)


# --- rules ----------------------------------------------------------------------------------

def test_data_rule_follows_the_gate_and_names_the_failed_rule():
    passed = rules.after_data_gate(evaluate_data(credit_table(2000), GATE))
    assert passed["decision"] == "proceed" and "1 skipped" in passed["reason"]
    stopped = rules.after_data_gate(evaluate_data(fault("fault-duplicates"), GATE))
    assert stopped["decision"] == "stop" and stopped["details"]["failed_rules"] == ["max_duplicate_ratio"]
    assert stopped["reason"].startswith("data gate failed: max_duplicate_ratio (")


def test_qa_rule_requests_approval_or_stops():
    result = {"stage": "qa", "passed": True, "rules": [{"rule": "min_roc_auc", "status": "pass"}]}
    assert rules.after_qa_gate(result)["decision"] == "request_approval"
    failing = {"stage": "qa", "passed": False,
               "rules": [{"rule": "target_drift", "status": "fail", "detail": "drift"}]}
    assert rules.after_qa_gate(failing)["decision"] == "stop"
    assert rules.after_training({"cv_roc_auc_mean": 0.78})["decision"] == "proceed"


# --- orchestrator, with a fake runner --------------------------------------------------------

def gate_result(stage: str, passed: bool) -> dict:
    return {"stage": stage, "passed": passed, "gate_sha256": GATE["sha256"],
            "rules": [{"rule": "x", "status": "pass" if passed else "fail", "detail": "d"}]}


def fake_runner(stop_at=None, fail_at=None):
    """Plays the stages like steps.py would; records the calls."""
    calls = []
    ref = {"bucket": "b", "key": "k", "version_id": "1", "sha256": "c" * 64}

    def run(stage, step, inputs):
        calls.append((stage, step, inputs))
        times = {"started_at": rr.utc_now(), "ended_at": rr.utc_now()}
        if stage == fail_at:
            return {"status": "failed", "result": None, "error": "Traceback\nRuntimeError: boom"} | times
        decision = None
        if stage in ("data", "training", "qa"):
            go = "request_approval" if stage == "qa" else "proceed"
            decision = {"decision": "stop" if stage == stop_at else go, "reason": f"{stage} said so",
                        "decided_by": rules.DECIDED_BY, "details": {}}
        outputs = {"data": {"upload": ref, "processed": ref},
                   "training": {"mlflow": {"run_id": "m", "artifact": "a"}, "model_sha256": "d" * 64},
                   "register": {"candidate": ref},
                   "qa": {"reports": [{"kind": "evaluation", "bucket": "reports", "key": "qa/k", "sha256": "e" * 64}]},
                   "record_gate_decision": {}}[stage]
        gate = gate_result(stage, stage != stop_at) if stage in ("data", "qa") else None
        result = {"outputs": outputs, "decision": decision, "gate": gate, "cpu_s": 1.0, "step_runtime_s": 2.0,
                  "artifacts": outputs.get("reports", [])}
        return {"status": "completed", "result": result, "error": None} | times

    return run, calls


def run_pipeline(**kwargs):
    runner, calls = fake_runner(**kwargs)
    record = execute(upload_id="upload-01", gate=GATE_REF, author="tester", via="manual", code=CODE, runner=runner)
    return rr.validate(record), [(stage, step) for stage, step, _ in calls], calls


def test_full_run_ends_awaiting_approval():
    record, stages, calls = run_pipeline()
    assert stages == [("data", "data"), ("training", "training"), ("register", "registry"), ("qa", "qa"),
                      ("record_gate_decision", "registry")]
    assert record["outcome"] == {"status": "awaiting_approval", "stage": "qa", "reason": "qa said so"}
    assert [d["decision"] for d in record["decisions"]] == ["proceed", "proceed", "request_approval"]
    assert record["candidate"]["sha256"] == "c" * 64 and record["dataset"]["sha256"] == "c" * 64
    assert record["artifacts"] and record["gate"]["results"]["qa"]["passed"]
    assert all(inputs["run_id"] == record["run_id"] for _, _, inputs in calls)
    assert calls[-1][2]["decision"]["decision"] == "request_approval"


def test_data_stop_ends_the_run_at_once():
    record, stages, _ = run_pipeline(stop_at="data")
    assert stages == [("data", "data")]
    assert record["outcome"]["status"] == "stopped" and record["outcome"]["stage"] == "data"
    assert record["candidate"] is None and record["gate"]["results"]["qa"] is None


def test_qa_stop_still_records_the_gate_decision():
    record, stages, _ = run_pipeline(stop_at="qa")
    assert stages[-1] == ("record_gate_decision", "registry")
    assert record["outcome"]["status"] == "stopped" and record["outcome"]["stage"] == "qa"


@pytest.mark.parametrize("stage", ["data", "training", "register", "qa", "record_gate_decision"])
def test_any_failure_stops_the_pipeline(stage):
    record, stages, _ = run_pipeline(fail_at=stage)
    assert stages[-1][0] == stage
    assert record["outcome"] == {"status": "failed", "stage": stage, "reason": f"stage {stage} failed: RuntimeError: boom"}
    if stage == "data":
        assert record["dataset"]["sha256"] is None


# --- stages, in-memory S3 ----------------------------------------------------------------------

RUN_ID = "classic-20261024T153012Z-abc123"


@pytest.fixture
def s3(monkeypatch):
    store = MemoryS3()
    monkeypatch.setattr(steps, "s3_client", lambda: store)
    return store


def upload(s3, df, upload_id="upload-01"):
    put_versioned(s3, data.UPLOAD_BUCKET, data.UPLOAD_KEY_TEMPLATE.format(upload_id=upload_id),
                  to_parquet_bytes(df), {"upload-id": upload_id})


def test_data_stage_cleans_and_stores_a_passing_upload(s3):
    upload(s3, credit_table(2000))
    result = steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF})
    assert result["decision"]["decision"] == "proceed" and result["decision"]["decided_by"] == "fixed_rules"
    assert result["gate"]["passed"] and result["outputs"]["cleaning"]["rows_out"] == 2000
    assert s3.keys("processed-data") == ["clean/upload-01/credit_default.parquet"]
    assert result["cpu_s"] > 0 and result["step_runtime_s"] > 0
    json.dumps(result, allow_nan=False)


def test_data_stage_stops_a_faulty_upload_and_stores_nothing(s3):
    upload(s3, fault("fault-schema-change"))
    result = steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF})
    assert result["decision"]["decision"] == "stop" and "required_schema" in result["decision"]["reason"]
    assert "processed" not in result["outputs"] and s3.keys("processed-data") == []
    assert "credit_limit" in result["outputs"]["profile"]["columns"]


def test_gate_must_be_the_hashed_file_under_configs(s3):
    upload(s3, credit_table(100))
    with pytest.raises(ValueError, match="sha256 in the image"):
        steps.run("data", {"run_id": RUN_ID, "upload_id": "upload-01", "gate": GATE_REF | {"sha256": "0" * 64}})
    with pytest.raises(ValueError, match="under configs/"):
        steps.load_gate_ref({"path": "../etc/passwd", "sha256": "0" * 64})


def test_qa_stage_and_gate_decision_end_to_end(s3):
    train_df = credit_table(3000, seed=0)
    processed = data.store_clean(s3, "upload-01", train_df, "u" * 64)
    canonical = credit_table(4000, seed=7)
    for name, df in (("canonical", canonical), ("holdout", credit_table(1200, seed=8))):
        put_versioned(s3, data.REFERENCE_BUCKET, data.REFERENCE_KEYS[name], to_parquet_bytes(df))
    model_bytes = dump_model(train(train_df)[0])
    meta = {"pipeline": "classic", "author": "tester", "git_commit": "f" * 40,
            "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": processed}}
    # A production model already exists: the candidate is compared with it.
    prod_run = "classic-20261024T100000Z-aaaaaa"
    registry.register_candidate(s3, run_id=prod_run, model_bytes=model_bytes, metadata=meta)
    registry.record_gate_decision(s3, prod_run, gate_result={"stage": "qa", "passed": True},
                                  decision={"decision": "request_approval"}, holdout={}, reports=[])
    registry.record_approval(s3, prod_run, decision="approve", approver="A. Person", reason="first model")
    registry.register_candidate(s3, run_id=RUN_ID, model_bytes=model_bytes, metadata=meta)

    qa = steps.run("qa", {"run_id": RUN_ID, "gate": GATE_REF})
    evaluation = qa["outputs"]["evaluation"]
    assert evaluation["comparison"]["production_run_id"] == prod_run
    assert evaluation["comparison"]["roc_auc_delta"] == 0  # same model
    assert set(evaluation) >= {"performance", "fairness", "robustness", "data_drift", "target_drift"}
    assert qa["gate"]["stage"] == "qa" and [r["kind"] for r in qa["artifacts"]] == [
        "evaluation", "qa_gate", "data_drift_report", "target_drift_report"]
    assert all(k.startswith(f"qa/{RUN_ID}/") for k in s3.keys("reports"))
    json.dumps(qa, allow_nan=False)

    recorded = steps.run("record_gate_decision", {"run_id": RUN_ID, "decision": qa["decision"],
                                                  "reports": qa["outputs"]["reports"]})
    expected = "awaiting_approval" if qa["gate"]["passed"] else "rejected_by_gate"
    assert registry.status(s3, RUN_ID) == expected
    assert recorded["outputs"]["holdout"]["roc_auc"] == evaluation["performance"]["roc_auc"]


def test_stage_refuses_the_wrong_step_identity(monkeypatch):
    monkeypatch.setenv("PIPELINE_STEP", "data")
    monkeypatch.setattr(sys, "argv", ["steps", "approve"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert steps.main() == 2


# --- host side --------------------------------------------------------------------------------

# The orchestrator runs on the host, where only the standard library is available.
HOST_MODULES = ["tools/run_record.py", "tools/approval.py", "pipeline_classic/run.py", "pipeline_classic/approve.py",
                "pipeline_classic/release.py", "pipeline_classic/notify.py", "pipeline_classic/rules.py",
                "pipeline_classic/__init__.py", "tools/__init__.py", "pipeline_agentic/run.py",
                "pipeline_agentic/__init__.py", "agents/definitions.py", "agents/__init__.py"]
PROJECT_STDLIB_ONLY = {"tools", "tools.run_record", "tools.approval", "pipeline_classic", "pipeline_classic.run",
                       "pipeline_classic.rules", "pipeline_classic.notify", "agents", "agents.definitions"}


@pytest.mark.parametrize("path", HOST_MODULES)
def test_host_side_modules_import_only_the_standard_library(path):
    tree = ast.parse((ROOT / path).read_text())
    for node in tree.body:  # module level only: function-level imports run in containers
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            top = name.split(".")[0]
            assert top in sys.stdlib_module_names or name in PROJECT_STDLIB_ONLY or (
                name.rsplit(".", 1)[0] in PROJECT_STDLIB_ONLY), f"{path} imports {name} at module level"


def test_host_upload_id_check_mirrors_the_data_step():
    from pipeline_classic import run as host_run

    assert host_run.UPLOAD_ID_PATTERN.pattern == data._UPLOAD_ID.pattern


CI_ENV = {"CI": "true", "GITHUB_ACTOR": "LukeAmmor", "GITHUB_SERVER_URL": "https://github.com",
          "GITHUB_REPOSITORY": "LukeAmmor/MLOps-Project", "GITHUB_RUN_ID": "42"}


def test_trigger_names_the_github_user_and_links_the_ci_run(monkeypatch):
    from pipeline_classic import run as host_run

    for key, value in CI_ENV.items():
        monkeypatch.setenv(key, value)
    assert host_run.trigger() == {"by": "LukeAmmor", "via": "ci",
                                  "ci_run": "https://github.com/LukeAmmor/MLOps-Project/actions/runs/42"}
    assert host_run.trigger("Amine Ammor")["by"] == "Amine Ammor"
    monkeypatch.delenv("GITHUB_RUN_ID")  # CI without a run to link: refuse rather than invent one
    with pytest.raises(host_run.PipelineError, match="no GitHub Actions run"):
        host_run.trigger()
    monkeypatch.setenv("CI", "false")
    assert host_run.trigger("tester") == {"by": "tester", "via": "manual"}


def test_a_ci_run_record_keeps_the_link_to_its_ci_run():
    runner, _ = fake_runner()
    record = execute(upload_id="upload-01", gate=GATE_REF, author="LukeAmmor", via="ci", code=CODE, runner=runner,
                     ci_run="https://github.com/LukeAmmor/MLOps-Project/actions/runs/42")
    assert rr.validate(record)["trigger"]["ci_run"].endswith("/runs/42")
