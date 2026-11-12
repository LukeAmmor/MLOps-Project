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
    assert tasks.RELEASE_TASKS == {"release_prepare", "release_rollback", "release_restore", "release_retire", "release_failed",
                                   "release_status"}  # they check their own ids (tools/release.py)


def test_every_task_has_a_step():
    assert set(tasks.TASKS) == set(tasks.STEP_OF)
    assert set(tasks.STEP_OF.values()) == {"data", "registry", "release", "relay", tasks.GRAPH_STEPS}
    assert tasks.STEP_OF["relay_sync"] == "relay" and "relay" not in tasks.GRAPH_STEPS   # never runs the graph
    assert tasks.GRAPH_STEPS == {"data", "training", "qa", "registry", "release"}   # never setup or recorder
    assert tasks.STEP_OF["advance"] == tasks.STEP_OF["check_decision"] == tasks.GRAPH_STEPS
    assert tasks.STEP_OF["family_production"] == "registry"   # the model step's identity cannot read the registry


@pytest.mark.parametrize("step, task", [("data", "approve"), ("qa", "release_rollback"), (None, "approve"),
                                        ("relay", "advance"), ("data", "relay_sync"), ("training", "family_production"),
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


# --- find_dataset: a dataset already stored, by name or SHA-256 (the Pipeline workflow) --------------

def stored_file(s3, name: str, data: bytes) -> dict:
    from pipeline.ingest import load_csv, store_raw

    _, info = load_csv(data, name)
    return store_raw(s3, data, info)


GOOD = b"a,b\n1,2\n3,4\n"


def test_find_dataset_by_name_and_by_sha(s3):
    ref = stored_file(s3, "cancer.csv", GOOD)
    for wanted in ("cancer.csv", ref["sha256"], f"  {ref['sha256']}  "):
        found = tasks.TASKS["find_dataset"]({"dataset": wanted})["outputs"]
        assert found["status"] == "found" and found["name"] == "cancer.csv"
        assert {found["dataset"][k] for k in ("key", "sha256", "version_id")} == {ref["key"], ref["sha256"], ref["version_id"]}
        assert found["dataset"]["info"]["sha256"] == ref["sha256"]


def test_find_dataset_says_when_there_is_none(s3):
    found = tasks.TASKS["find_dataset"]({"dataset": "nothing.csv"})["outputs"]
    assert found["status"] == "not_found" and "nothing.csv" in found["reason"]


def test_find_dataset_refuses_a_name_used_by_two_files(s3):
    stored_file(s3, "cancer.csv", GOOD)
    stored_file(s3, "cancer.csv", b"a,b\n5,6\n7,8\n")
    found = tasks.TASKS["find_dataset"]({"dataset": "cancer.csv"})["outputs"]
    assert found["status"] == "ambiguous" and "give the SHA-256" in found["reason"]


def test_find_dataset_ignores_access_probes(s3):
    s3.put_object(Bucket="raw-data", Key="datasets/_access-probe/x.csv", Body=b"x", Metadata={})
    assert tasks.TASKS["find_dataset"]({"dataset": "x.csv"})["outputs"]["status"] == "not_found"


def test_find_dataset_needs_no_run_id(monkeypatch, s3):
    monkeypatch.setenv("PIPELINE_STEP", "data")
    assert tasks.run("find_dataset", {"dataset": "nothing.csv"})["outputs"]["status"] == "not_found"
