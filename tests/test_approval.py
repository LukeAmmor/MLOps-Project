"""The one approval path (tools/approval.py), used by the command line (host/approve.py): the
registry decision first, then the approval record, each written once. The Block H interface
that also called it was replaced in Block M; ui_decide keeps its in-process wiring (both writes
in one store) as a second caller, so the path stays checked independently of the containers."""
import json
import sys

import pytest

from host import approve
from tests.fakes import MemoryS3
from tools import approval, registry
from tools import run_record as rr
from tools.storage import get_json, put_json

RUN = "classic-20261030T005550Z-c97b5d"


def awaiting(s3, run_id=RUN):
    """A candidate that passed the QA gate and waits for a person."""
    key = lambda name: registry.candidate_key(run_id, name)  # noqa: E731
    put_json(s3, "models", key("metadata.json"), {"model": {"bucket": "models", "key": key("model.skops")},
                                                   "dataset": {"id": "upload-02"}, "git_commit": "c" * 40})
    put_json(s3, "models", key("gate_decision.json"), {"status": "awaiting_approval"})
    return s3


def ui_decide(s3, run_id=RUN, **kwargs):
    """The shared path with both writes in one store (as the Block H interface called it)."""
    args = {"decision": "approve", "approver": "Amine Ammor", "reason": "checks and reports read"} | kwargs
    return approval.decide(run_id, decision=args["decision"], approver=args["approver"].strip(),
                           reason=args["reason"].strip(),
                           record_decision=lambda run, **kw: registry.record_approval(s3, run, **kw),
                           store_record=lambda document: rr.write("approval", document, s3=s3))


def test_interface_approval_records_both_facts_and_moves_production():
    s3 = awaiting(MemoryS3())
    result = ui_decide(s3)
    assert result["production"]["key"] == "production.json"
    assert registry.status(s3, RUN) == "approved" and registry.get_production(s3)["run_id"] == RUN
    record, _ = get_json(s3, "reports", rr.approval_key(RUN))
    assert record["decision"] == "approve" and record["approver"] == "Amine Ammor"
    assert record["registry"]["approval"]["key"] == registry.candidate_key(RUN, "approval.json")
    assert result["approval_record"]["key"] == rr.approval_key(RUN)


def test_interface_rejection_leaves_production_alone():
    s3 = awaiting(MemoryS3())
    result = ui_decide(s3, decision="reject", reason="drift report looks wrong")
    assert result["production"] is None and registry.get_production(s3) is None
    assert registry.status(s3, RUN) == "rejected"


def test_names_and_reasons_are_trimmed_and_required():
    s3 = awaiting(MemoryS3())
    with pytest.raises(registry.RegistryError, match="name"):
        ui_decide(s3, approver="   ")
    with pytest.raises(registry.RegistryError, match="reason"):
        ui_decide(s3, reason="\n")
    assert registry.status(s3, RUN) == "awaiting_approval"  # nothing written
    ui_decide(s3, approver="  Amine Ammor ", reason=" ok  ")
    assert registry.read_approval(s3, RUN)["approver"] == "Amine Ammor"


def test_a_decision_is_written_once():
    s3 = awaiting(MemoryS3())
    ui_decide(s3)
    with pytest.raises(registry.RegistryError, match="approved, not awaiting_approval"):
        ui_decide(s3, decision="reject")


@pytest.mark.parametrize("setup", ["nothing", "stopped_at_qa"])
def test_only_a_run_awaiting_approval_can_be_decided(setup):
    s3 = MemoryS3()
    if setup == "stopped_at_qa":
        put_json(s3, "models", registry.candidate_key(RUN, "gate_decision.json"), {"status": "rejected_by_gate"})
    with pytest.raises(registry.RegistryError, match="not awaiting_approval"):
        ui_decide(s3)
    assert s3.keys("reports") == []


def test_invalid_run_ids_are_refused_before_anything_is_written():
    s3 = awaiting(MemoryS3())
    with pytest.raises(rr.RunRecordError):
        ui_decide(s3, run_id="../production")
    assert registry.status(s3, RUN) == "awaiting_approval"


def test_command_line_and_interface_store_the_same_records(monkeypatch, capsys):
    # The command line runs each step in its own container; here both steps write to an
    # in-memory store, as the interface does. The stored documents must be the same.
    cli, ui = awaiting(MemoryS3()), awaiting(MemoryS3())
    monkeypatch.setattr(registry, "utc_now", lambda: "2026-10-30T12:00:00.000Z")  # same time, same hashes
    monkeypatch.setattr(approve, "record_in_registry",
                        lambda run_id, **kw: registry.record_approval(cli, run_id, **kw))
    monkeypatch.setattr(approve, "store_with_recorder", lambda kind, doc: rr.write(kind, doc, s3=cli))
    monkeypatch.setattr(sys, "argv", ["approve", RUN, "--decision", "approve", "--approver", "Amine Ammor",
                                      "--reason", "checks and reports read"])
    assert approve.main() == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    ui_result = ui_decide(ui)
    assert printed.keys() == ui_result.keys()

    for bucket, key in (("reports", rr.approval_key(RUN)), ("models", registry.candidate_key(RUN, "approval.json")),
                        ("models", registry.PRODUCTION_KEY)):
        assert get_json(cli, bucket, key)[0] == get_json(ui, bucket, key)[0]
    assert cli.keys("models") == ui.keys("models") and cli.keys("reports") == ui.keys("reports")


def test_both_callers_go_through_the_shared_function():
    assert approve.decide is approval.decide
