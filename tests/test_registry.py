"""Unit tests (no network) for the model registry (tools/registry.py): candidates,
gate decisions, the human approval and the production pointer."""
import numpy as np
import pytest

from tests.fakes import MemoryS3, credit_model_bytes, credit_table, gate_decision, gate_metrics, gate_result
from tools import registry
from tools.storage import IntegrityError, get_json, put_json
from tools.model_file import predict_scores

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"


@pytest.fixture(scope="module")
def model_bytes():
    return credit_model_bytes(1500)


def metadata(run_id: str) -> dict:
    return {"pipeline": "classic", "author": "tester", "git_commit": "f" * 40,
            "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": {"sha256": "p" * 64}},
            "mlflow": {"run_id": "m"}, "training": {"metrics": {"cv_roc_auc_mean": 0.8}}}


def record_gate(s3, run_id, passed=True, option=None, metrics=None, **kwargs):
    return registry.record_gate_decision(
        s3, run_id, gate_result=gate_result(passed),
        decision=gate_decision(option or ("approve_registration" if passed else "stop")),
        metrics=metrics or gate_metrics(), **kwargs)


def candidate(s3, run_id, model_bytes, passed=True, is_test=False):
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes,
                                metadata=metadata(run_id) | {"is_test": is_test})
    record_gate(s3, run_id, passed, is_test=is_test)


def test_register_and_load_candidate(model_bytes):
    s3 = MemoryS3()
    assert registry.status(s3, RUN_A) == "unknown"
    refs = registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    assert refs["model"]["key"] == f"candidates/{RUN_A}/model.skops" and refs["model"]["format"] == "skops"
    assert registry.status(s3, RUN_A) == "candidate"
    meta, model = registry.load_candidate(s3, RUN_A)
    assert meta["run_id"] == RUN_A and meta["model"] == refs["model"] and meta["author"] == "tester"
    df = credit_table(50, seed=9)
    assert np.isfinite(predict_scores(model, df)).all()
    with pytest.raises(registry.RegistryError, match="already registered"):
        registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))


def test_tampered_model_is_refused(model_bytes):
    s3 = MemoryS3()
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    s3.versions[("models", f"candidates/{RUN_A}/model.skops")][-1]["Body"] = model_bytes[:-1] + b"x"
    with pytest.raises(IntegrityError):
        registry.load_candidate(s3, RUN_A)


def test_approval_promotes_and_keeps_history(model_bytes):
    s3 = MemoryS3()
    assert registry.get_production(s3) is None and registry.load_production(s3) == (None, None)
    candidate(s3, RUN_A, model_bytes)
    assert registry.status(s3, RUN_A) == "awaiting_approval"
    result = registry.record_approval(s3, RUN_A, decision="approve", approver="A. Person", reason="reports checked")
    assert registry.status(s3, RUN_A) == "approved" and result["production"]["key"] == "production.json"
    pointer, model = registry.load_production(s3)
    assert pointer["run_id"] == RUN_A and pointer["approved_by"] == "A. Person" and pointer["previous_run_id"] is None

    candidate(s3, RUN_B, model_bytes)
    registry.record_approval(s3, RUN_B, decision="approve", approver="A. Person", reason="better")
    assert registry.get_production(s3)["previous_run_id"] == RUN_A
    history = s3.versions[("models", "production.json")]
    assert [get_json(s3, "models", "production.json", v["VersionId"])[0]["run_id"] for v in history] == [RUN_A, RUN_B]


def test_no_path_to_production_without_a_passed_gate(model_bytes):
    s3 = MemoryS3()
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    with pytest.raises(registry.RegistryError, match="candidate, not awaiting_approval"):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A. Person", reason="r")
    candidate(s3, RUN_B, model_bytes, passed=False)
    assert registry.status(s3, RUN_B) == "rejected_by_gate"
    with pytest.raises(registry.RegistryError, match="rejected_by_gate"):
        registry.record_approval(s3, RUN_B, decision="approve", approver="A. Person", reason="r")
    assert registry.get_production(s3) is None


def test_gate_pass_without_an_approval_request_is_not_approvable(model_bytes):
    s3 = MemoryS3()  # e.g. an agent stops a run whose gate passed
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    record_gate(s3, RUN_A, True, option="stop")
    assert registry.status(s3, RUN_A) == "rejected_by_gate"


@pytest.mark.parametrize("task_type", ["binary", "multiclass", "regression"])
def test_gate_decision_for_every_task_type(model_bytes, task_type):
    s3 = MemoryS3()
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    ref = record_gate(s3, RUN_A, metrics=gate_metrics(task_type), is_test=True)
    stored, _ = get_json(s3, "models", ref["key"])
    assert stored["metrics"]["task_type"] == task_type and stored["status"] == "awaiting_approval"
    assert stored["decision"]["by"] == "Owner" and stored["is_test"] is True
    assert registry.status(s3, RUN_A) == "awaiting_approval"


def test_a_test_run_cannot_be_approved_into_production(model_bytes):
    s3 = MemoryS3()
    candidate(s3, RUN_A, model_bytes, is_test=True)
    with pytest.raises(registry.RegistryError, match="test run"):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A. Person", reason="r")
    assert registry.get_production(s3) is None and registry.status(s3, RUN_A) == "awaiting_approval"
    registry.record_approval(s3, RUN_A, decision="reject", approver="A. Person", reason="test run")
    assert registry.status(s3, RUN_A) == "rejected"   # a test run can be cleared


def test_reject_and_double_decisions(model_bytes):
    s3 = MemoryS3()
    candidate(s3, RUN_A, model_bytes)
    result = registry.record_approval(s3, RUN_A, decision="reject", approver="A. Person", reason="not convinced")
    assert result["production"] is None and registry.status(s3, RUN_A) == "rejected"
    assert registry.get_production(s3) is None
    with pytest.raises(registry.RegistryError, match="rejected, not awaiting_approval"):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A. Person", reason="changed my mind")
    with pytest.raises(registry.RegistryError, match="written once"):
        record_gate(s3, RUN_A)


@pytest.mark.parametrize("kwargs, message", [
    ({"decision": "promote", "approver": "A", "reason": "r"}, "approve or reject"),
    ({"decision": "approve", "approver": " ", "reason": "r"}, "approver"),
    ({"decision": "approve", "approver": "A", "reason": ""}, "reason"),
])
def test_approval_needs_a_decision_a_name_and_a_reason(model_bytes, kwargs, message):
    s3 = MemoryS3()
    candidate(s3, RUN_A, model_bytes)
    with pytest.raises(registry.RegistryError, match=message):
        registry.record_approval(s3, RUN_A, **kwargs)


def test_gate_decision_needs_a_candidate_a_gate_result_metrics_and_a_person(model_bytes):
    s3 = MemoryS3()
    with pytest.raises(registry.RegistryError, match="no registered candidate"):
        record_gate(s3, RUN_A)
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    bad = [({"gate_result": {"passed": True, "rules": []}}, "not a gate result"),
           ({"metrics": gate_metrics() | {"task_type": "ranking"}}, "task_type"),
           ({"metrics": gate_metrics() | {"baseline": {}}}, "baseline must hold the primary metric"),
           ({"decision": gate_decision(by=" ")}, "who chose it")]
    for change, message in bad:
        args = {"gate_result": gate_result(), "decision": gate_decision(), "metrics": gate_metrics()} | change
        with pytest.raises(registry.RegistryError, match=message):
            registry.record_gate_decision(s3, RUN_A, **args)
    assert registry.status(s3, RUN_A) == "candidate"


def approved_with_record(s3, model_bytes, approver="Elmine Sidi Mohamed"):
    candidate(s3, RUN_A, model_bytes)
    result = registry.record_approval(s3, RUN_A, decision="approve", approver=approver, reason="baseline")
    # The recorder's copy of the approval, next to the run record (written by run_record.write).
    put_json(s3, "reports", f"runs/{RUN_A}/approval.json", {"run_id": RUN_A, "approver": approver}, new=True)
    return result


def correct(s3, **overrides):
    kwargs = {"corrected_approver": "Amine Ammor", "corrected_by": "Amine Ammor", "reason": "wrong name recorded",
              "written_by": "operator (setup credentials)"} | overrides
    return registry.record_approver_correction(s3, RUN_A, **kwargs)


def test_approver_correction_is_added_next_to_the_approval_and_applied_by_readers(model_bytes):
    s3 = MemoryS3()
    approved_with_record(s3, model_bytes)
    refs = correct(s3)
    assert [r["key"] for r in refs] == [f"candidates/{RUN_A}/approval_correction.json",
                                        f"runs/{RUN_A}/approval_correction.json"]
    correction, _ = get_json(s3, "models", refs[0]["key"])
    assert correction["recorded_value"] == "Elmine Sidi Mohamed" and correction["corrected_value"] == "Amine Ammor"
    assert {c["key"] for c in correction["corrects"]} == {f"candidates/{RUN_A}/approval.json",
                                                          f"runs/{RUN_A}/approval.json", "production.json"}
    assert get_json(s3, "reports", refs[1]["key"])[0] == correction
    # Nothing recorded is rewritten ...
    assert get_json(s3, "models", f"candidates/{RUN_A}/approval.json")[0]["approver"] == "Elmine Sidi Mohamed"
    assert len(s3.versions[("models", "production.json")]) == 1
    # ... but every reader uses the corrected name and keeps the recorded one.
    approval = registry.read_approval(s3, RUN_A)
    assert approval["approver"] == "Amine Ammor" and approval["recorded_approver"] == "Elmine Sidi Mohamed"
    production = registry.get_production(s3)
    assert production["approved_by"] == "Amine Ammor" and production["approved_by_recorded"] == "Elmine Sidi Mohamed"
    assert registry.load_production(s3)[0]["approved_by"] == "Amine Ammor"
    assert registry.status(s3, RUN_A) == "approved"


def test_uncorrected_approvals_read_as_recorded(model_bytes):
    s3 = MemoryS3()
    approved_with_record(s3, model_bytes, approver="A. Person")
    assert registry.read_approval(s3, RUN_A)["approver"] == "A. Person"
    assert "approved_by_recorded" not in registry.get_production(s3)
    assert registry.read_approval(s3, RUN_B) is None


def test_corrections_are_written_once_and_must_change_something(model_bytes):
    s3 = MemoryS3()
    approved_with_record(s3, model_bytes)
    with pytest.raises(registry.RegistryError, match="already"):
        correct(s3, corrected_approver="Elmine Sidi Mohamed")
    with pytest.raises(registry.RegistryError, match="needs"):
        correct(s3, corrected_by=" ")
    correct(s3)
    with pytest.raises(registry.RegistryError, match="written once"):
        correct(s3, corrected_approver="Someone Else")


def test_a_correction_that_does_not_match_the_record_is_refused(model_bytes):
    s3 = MemoryS3()
    approved_with_record(s3, model_bytes)
    correct(s3)
    key = f"candidates/{RUN_A}/approval_correction.json"
    forged, _ = get_json(s3, "models", key)
    forged["recorded_value"] = "Not The Recorded Name"
    put_json(s3, "models", key, forged)  # a new version, as a careless manual write would make
    with pytest.raises(registry.RegistryError, match="does not match"):
        registry.read_approval(s3, RUN_A)


def test_corrections_need_setup_credentials(monkeypatch):
    monkeypatch.setenv("PIPELINE_STEP", "registry")
    monkeypatch.setattr("sys.argv", ["registry", "correct-approver", RUN_A, "--corrected", "x", "--corrected-by", "x",
                                     "--reason", "x", "--written-by", "x"])
    assert registry.main() == 2
