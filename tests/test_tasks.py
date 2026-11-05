"""Unit tests (no network) for the in-container tasks (pipeline/tasks.py): the gate file
check, the registry's gate-decision task (in-memory S3), the run-id check and the rule
that a task runs only in its own step's container. The release tasks are tested with
the release tools (tests/test_release.py), approve with the approval (tests/test_approval.py)."""
import io
import json
import sys

import pytest

from pipeline import tasks
from tests.fakes import MemoryS3, credit_table
from tools import registry
from tools import run_record as rr
from tools.quality_gate import load_gate
from tools.storage import put_json
from tools.training import dump_model, train

RUN_ID = "classic-20261024T153012Z-abc123"
GATE = load_gate()
GATE_REF = {"path": "configs/phase5/quality_gate.yaml", "sha256": GATE["sha256"]}


@pytest.fixture
def s3(monkeypatch):
    store = MemoryS3()
    monkeypatch.setattr(tasks, "s3_client", lambda: store)
    return store


def test_gate_must_be_the_hashed_file_under_configs():
    assert tasks.load_gate_ref(GATE_REF)["sha256"] == GATE["sha256"]
    with pytest.raises(ValueError, match="sha256 in the image"):
        tasks.load_gate_ref(GATE_REF | {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="under configs/"):
        tasks.load_gate_ref({"path": "../etc/passwd", "sha256": "0" * 64})


def qa_reports(s3, *, passed: bool) -> list[dict]:
    """An evaluation and a QA gate result as QA stores them, by hand (the QA stage that
    computed them went in Phase 6 Block 1; Block L rebuilds it)."""
    evaluation = {"performance": {"roc_auc": 0.78, "pr_auc": 0.52}, "fairness": {"equalized_odds_difference": 0.04},
                  "comparison": {"production_run_id": "classic-20261024T100000Z-aaaaaa", "roc_auc_delta": 0.01},
                  "prediction_fingerprint": "f" * 64}
    gate = {"stage": "qa", "passed": passed, "gate_sha256": GATE["sha256"], "rules": []}
    return [put_json(s3, "reports", f"qa/{RUN_ID}/{kind}.json", document) | {"kind": kind}
            for kind, document in (("evaluation", evaluation), ("qa_gate", gate))]


@pytest.fixture(scope="module")
def model_bytes():
    return dump_model(train(credit_table(1200, seed=3))[0])


@pytest.mark.parametrize("passed, decision, status", [(True, "request_approval", "awaiting_approval"),
                                                      (False, "stop", "rejected_by_gate")])
def test_record_gate_decision_stores_the_holdout_summary(s3, model_bytes, passed, decision, status):
    registry.register_candidate(s3, run_id=RUN_ID, model_bytes=model_bytes,
                                metadata={"pipeline": "classic", "author": "t", "git_commit": "f" * 40,
                                          "dataset": {"id": "upload-01"}})
    reports = qa_reports(s3, passed=passed)
    result = tasks.run("record_gate_decision", {"run_id": RUN_ID, "reports": reports,
                                                "decision": {"decision": decision, "reason": "r", "details": {}}})
    assert registry.status(s3, RUN_ID) == status
    assert result["outputs"]["holdout"] == {"roc_auc": 0.78, "pr_auc": 0.52, "equalized_odds_difference": 0.04,
                                            "roc_auc_delta_vs_production": 0.01, "prediction_fingerprint": "f" * 64}
    assert result["cpu_s"] > 0 and result["step_runtime_s"] > 0 and result["artifacts"] == []
    json.dumps(result, allow_nan=False)


def test_record_gate_decision_refuses_a_report_changed_since_qa(s3, model_bytes):
    registry.register_candidate(s3, run_id=RUN_ID, model_bytes=model_bytes,
                                metadata={"pipeline": "classic", "author": "t", "git_commit": "f" * 40,
                                          "dataset": {"id": "upload-01"}})
    reports = qa_reports(s3, passed=True)
    reports[0] = reports[0] | {"sha256": "0" * 64}
    with pytest.raises(ValueError, match="changed since QA wrote it"):
        tasks.run("record_gate_decision", {"run_id": RUN_ID, "reports": reports,
                                           "decision": {"decision": "request_approval", "reason": "r", "details": {}}})
    assert registry.status(s3, RUN_ID) == "candidate"


def test_tasks_check_the_run_id_except_release_tasks(s3):
    with pytest.raises(rr.RunRecordError):
        tasks.run("approve", {"run_id": "../production", "decision": "approve", "approver": "A", "reason": "r"})
    assert tasks.RELEASE_TASKS == {"release_prepare", "release_deploy", "release_rollback", "release_failed",
                                   "release_status"}  # they check their own ids (tools/release.py)


def test_every_task_has_a_step():
    assert set(tasks.TASKS) == set(tasks.STEP_OF)
    assert set(tasks.STEP_OF.values()) == {"data", "registry", "release", tasks.GRAPH_STEPS}
    assert tasks.GRAPH_STEPS == {"data", "training", "qa", "registry", "release"}   # never setup or recorder
    assert tasks.STEP_OF["advance"] == tasks.STEP_OF["check_decision"] == tasks.GRAPH_STEPS


@pytest.mark.parametrize("step, task", [("data", "approve"), ("qa", "release_deploy"), (None, "register"),
                                        ("recorder", "advance"), ("setup", "check_decision"), (None, "advance")])
def test_task_refuses_the_wrong_step_identity(monkeypatch, step, task):
    if step:
        monkeypatch.setenv("PIPELINE_STEP", step)
    else:
        monkeypatch.delenv("PIPELINE_STEP", raising=False)
    monkeypatch.setattr(sys, "argv", ["tasks", task])
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert tasks.main() == 2


def test_unknown_task_is_refused(monkeypatch):
    monkeypatch.setenv("PIPELINE_STEP", "data")
    monkeypatch.setattr(sys, "argv", ["tasks", "data"])  # the old credit stage: gone
    assert tasks.main() == 2
