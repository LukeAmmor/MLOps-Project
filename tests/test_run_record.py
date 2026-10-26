"""Unit tests for the run record schema (tools/run_record.py), shared by both pipelines."""
import copy
import json
from datetime import datetime, timezone

import pytest

from tools import run_record as rr

SHA = "a" * 64
GATE = {"path": "configs/quality_gate.yaml", "sha256": SHA}
CODE = {"git_commit": "f" * 40, "git_dirty": False, "image_id": "sha256:" + "b" * 64}
T = ["2026-10-24T10:00:0%d.000Z" % i for i in range(10)]


def gate_result(stage: str, passed: bool = True) -> dict:
    return {"stage": stage, "passed": passed, "gate_sha256": SHA,
            "rules": [{"rule": "r", "status": "pass" if passed else "fail", "value": 1, "threshold": 0, "detail": ""}]}


def new_record() -> dict:
    return rr.start(run_id=rr.new_run_id("classic"), pipeline="classic",
                    decision_layer={"kind": "fixed_rules"}, trigger={"by": "tester", "via": "manual"},
                    code=CODE, gate=GATE, started_at=T[0],
                    dataset={"id": "upload-01", "bucket": "raw-data", "key": "k", "version_id": "1", "sha256": SHA})


def stage(record, name, i, status="completed", error=None):
    rr.add_stage(record, stage=name, step=name, status=status, started_at=T[i], ended_at=T[i + 1],
                 outputs={"n": 1}, error=error, cpu_s=0.5, step_runtime_s=0.9)


def decide(record, name, decision, i):
    rr.add_decision(record, stage=name, decision=decision, reason=f"{decision} because", decided_by="fixed_rules",
                    at=T[i])


def awaiting() -> dict:
    record = new_record()
    record["gate"]["results"] = {"data": gate_result("data"), "qa": gate_result("qa")}
    stage(record, "data", 0)
    decide(record, "data", "proceed", 1)
    stage(record, "training", 1)
    decide(record, "training", "proceed", 2)
    stage(record, "qa", 2)
    decide(record, "qa", "request_approval", 3)
    record["candidate"] = {"bucket": "models", "key": "m", "version_id": "1", "sha256": SHA}
    record["artifacts"].append({"kind": "evaluation", "bucket": "reports", "key": "qa/x", "sha256": SHA})
    return rr.finish(record, "awaiting_approval", stage="qa", reason="QA gate passed", ended_at=T[5])


def stopped_at_data() -> dict:
    record = new_record()
    record["gate"]["results"]["data"] = gate_result("data", passed=False)
    stage(record, "data", 0)
    decide(record, "data", "stop", 1)
    return rr.finish(record, "stopped", stage="data", reason="data gate failed", ended_at=T[2])


def failed_at_training() -> dict:
    record = new_record()
    record["gate"]["results"]["data"] = gate_result("data")
    stage(record, "data", 0)
    decide(record, "data", "proceed", 1)
    stage(record, "training", 1, status="failed", error="Traceback...\nValueError: boom")
    return rr.finish(record, "failed", stage="training", reason="stage training failed: boom", ended_at=T[3])


@pytest.mark.parametrize("build", [awaiting, stopped_at_data, failed_at_training])
def test_valid_records_pass_and_round_trip(build):
    record = build()
    assert rr.validate(record) is record
    assert rr.validate(json.loads(json.dumps(record))) == record
    assert record["stages"][0]["llm"] == rr.ZERO_LLM and record["concerns"] == []


def test_run_ids_are_unique_shaped_and_say_nothing_about_the_data():
    now = datetime(2026, 10, 24, 15, 30, 12, tzinfo=timezone.utc)
    ids = {rr.new_run_id("classic", now) for _ in range(50)}
    assert len(ids) == 50
    assert all(i.startswith("classic-20261024T153012Z-") and rr.check_run_id(i) for i in ids)
    assert rr.record_key("classic-20261024T153012Z-abc123") == "runs/classic-20261024T153012Z-abc123/run_record.json"
    for bad in ["../x", "classic-20261024T153012Z-abc123/../y", "manual-20261024T153012Z-abc123", "", None]:
        with pytest.raises(rr.RunRecordError):
            rr.check_run_id(bad)
    with pytest.raises(rr.RunRecordError):
        rr.new_run_id("scripted")


def broken(build, edit):
    record = copy.deepcopy(build())
    edit(record)
    return record


@pytest.mark.parametrize("build, edit, message", [
    (awaiting, lambda r: r.pop("concerns"), "fields must be exactly"),
    (awaiting, lambda r: r.update(extra=1), "fields must be exactly"),
    (awaiting, lambda r: r["decisions"][0].update(decision="maybe"), "decision must be one of"),
    (awaiting, lambda r: r["decisions"][0].update(decision="stop"), "only the last decision"),
    (awaiting, lambda r: r.update(candidate=None), "has a candidate model"),
    (awaiting, lambda r: r["gate"]["results"]["qa"].update(passed=False), "passed the QA gate"),
    (awaiting, lambda r: r["gate"]["results"]["qa"].update(gate_sha256="c" * 64), "different gate file"),
    (awaiting, lambda r: r["stages"][1].update(started_at=T[0]), "times out of order"),
    (awaiting, lambda r: r["stages"].append(dict(r["stages"][0])), "times out of order|repeat"),
    (awaiting, lambda r: r["outcome"].update(status="done"), "outcome.status"),
    (awaiting, lambda r: r["code"].update(git_commit="abc"), "full commit hash"),
    (awaiting, lambda r: r["trigger"].update(via="cron"), "trigger.via"),
    (awaiting, lambda r: r["trigger"].update(via="ci"), "trigger: fields must be exactly"),  # no CI link
    (awaiting, lambda r: r["trigger"].update(ci_run="https://github.com/o/r/actions/runs/1"), "trigger: fields"),
    (awaiting, lambda r: r["trigger"].update(via="ci", ci_run="run 1"), "ci_run must link"),
    (awaiting, lambda r: r.update(run_id="agentic-20261024T153012Z-abc123"), "start with the pipeline"),
    (awaiting, lambda r: r["stages"][0]["outputs"].update(x=float("nan")), "Out of range float"),
    (awaiting, lambda r: r["decisions"][0].update(stage="deploy"), "did not run"),
    (stopped_at_data, lambda r: r["decisions"][0].update(decision="proceed"), "stop decision"),
    (stopped_at_data, lambda r: r["outcome"].update(stage="qa"), "did not run"),
    (failed_at_training, lambda r: r["stages"][1].update(error=None), "error must be set exactly when failed"),
    (failed_at_training, lambda r: r["outcome"].update(status="stopped"), "no failed stage|stop decision"),
])
def test_inconsistent_records_are_rejected(build, edit, message):
    with pytest.raises((rr.RunRecordError, ValueError), match=message):
        rr.validate(broken(build, edit))


def test_approval_record():
    approval = {"schema_version": rr.SCHEMA_VERSION, "run_id": "classic-20261024T153012Z-abc123",
                "decision": "approve", "approver": "A. Person", "reason": "checked the reports",
                "at": T[0], "registry": {}}
    assert rr.validate_approval(approval)
    with pytest.raises(rr.RunRecordError, match="decision"):
        rr.validate_approval(approval | {"decision": "promote"})
    with pytest.raises(rr.RunRecordError, match="approver"):
        rr.validate_approval(approval | {"approver": " "})


def test_recorder_writes_each_record_once(monkeypatch):
    from tests.fakes import MemoryS3
    from tools import storage
    from tools.storage import AlreadyExistsError

    s3 = MemoryS3(readable=False)  # the recorder is write-only
    monkeypatch.setattr(storage, "s3_client", lambda: s3)
    record = awaiting()
    stored = rr.write("record", record)
    assert stored["key"] == rr.record_key(record["run_id"])
    with pytest.raises(AlreadyExistsError):
        rr.write("record", record)
    with pytest.raises(rr.RunRecordError):
        rr.write("record", record | {"outcome": None})


def test_a_ci_run_links_to_the_ci_run_that_started_it():
    record = awaiting()
    record["trigger"] = {"by": "LukeAmmor", "via": "ci",
                         "ci_run": "https://github.com/LukeAmmor/MLOps-Project/actions/runs/123"}
    assert rr.validate(record)["trigger"]["ci_run"].endswith("/runs/123")
