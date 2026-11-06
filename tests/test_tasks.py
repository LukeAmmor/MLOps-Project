"""Unit tests (no network) for the in-container tasks (pipeline/tasks.py): the run-id check
and the rule that a task runs only in its own step's container. The graph tasks are tested
with the flow (tests/test_flow.py). The release tasks are tested with
the release tools (tests/test_release.py), approve with the approval (tests/test_approval.py)."""
import io
import sys

import pytest

from pipeline import tasks
from tests.fakes import MemoryS3
from tools import run_record as rr

RUN_ID = "classic-20261024T153012Z-abc123"


@pytest.fixture
def s3(monkeypatch):
    store = MemoryS3()
    monkeypatch.setattr(tasks, "s3_client", lambda: store)
    return store


def test_tasks_check_the_run_id_except_release_tasks(s3):
    with pytest.raises(rr.RunRecordError):
        tasks.run("approve", {"run_id": "../production", "decision": "approve", "approver": "A", "reason": "r"})
    assert tasks.RELEASE_TASKS == {"release_prepare", "release_deploy", "release_rollback", "release_failed",
                                   "release_status"}  # they check their own ids (tools/release.py)


def test_every_task_has_a_step():
    assert set(tasks.TASKS) == set(tasks.STEP_OF)
    assert set(tasks.STEP_OF.values()) == {"data", "registry", "release", "relay", tasks.GRAPH_STEPS}
    assert tasks.STEP_OF["relay_sync"] == "relay" and "relay" not in tasks.GRAPH_STEPS   # never runs the graph
    assert tasks.GRAPH_STEPS == {"data", "training", "qa", "registry", "release"}   # never setup or recorder
    assert tasks.STEP_OF["advance"] == tasks.STEP_OF["check_decision"] == tasks.GRAPH_STEPS


@pytest.mark.parametrize("step, task", [("data", "approve"), ("qa", "release_deploy"), (None, "approve"),
                                        ("relay", "advance"), ("data", "relay_sync"),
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
