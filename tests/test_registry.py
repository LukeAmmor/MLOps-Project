"""Unit tests (no network) for the model registry (tools/registry.py): candidates,
gate decisions, the human approval and the production pointer."""
import numpy as np
import pytest

from tests.fakes import MemoryS3, credit_table
from tools import registry
from tools.storage import IntegrityError, get_json, put_json
from tools.training import dump_model, predict_scores, train

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"


@pytest.fixture(scope="module")
def model_bytes():
    return dump_model(train(credit_table(1500))[0])


def metadata(run_id: str) -> dict:
    return {"pipeline": "classic", "author": "tester", "git_commit": "f" * 40,
            "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": {"sha256": "p" * 64}},
            "mlflow": {"run_id": "m"}, "training": {"metrics": {"cv_roc_auc_mean": 0.8}}}


def gate(passed: bool) -> dict:
    return {"stage": "qa", "passed": passed, "gate_sha256": "g" * 64,
            "rules": [{"rule": "min_roc_auc", "status": "pass" if passed else "fail"}]}


def decision(passed: bool) -> dict:
    return {"decision": "request_approval" if passed else "stop", "reason": "r", "decided_by": "fixed_rules",
            "details": {}}


def candidate(s3, run_id, model_bytes, passed=True):
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes, metadata=metadata(run_id))
    registry.record_gate_decision(s3, run_id, gate_result=gate(passed), decision=decision(passed),
                                  holdout={"roc_auc": 0.8}, reports=[])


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
    registry.record_gate_decision(s3, RUN_A, gate_result=gate(True), decision=decision(False), holdout={}, reports=[])
    assert registry.status(s3, RUN_A) == "rejected_by_gate"


def test_reject_and_double_decisions(model_bytes):
    s3 = MemoryS3()
    candidate(s3, RUN_A, model_bytes)
    result = registry.record_approval(s3, RUN_A, decision="reject", approver="A. Person", reason="not convinced")
    assert result["production"] is None and registry.status(s3, RUN_A) == "rejected"
    assert registry.get_production(s3) is None
    with pytest.raises(registry.RegistryError, match="rejected, not awaiting_approval"):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A. Person", reason="changed my mind")
    with pytest.raises(registry.RegistryError, match="written once"):
        registry.record_gate_decision(s3, RUN_A, gate_result=gate(True), decision=decision(True), holdout={},
                                      reports=[])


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


def test_gate_decision_needs_a_candidate_and_a_qa_result(model_bytes):
    s3 = MemoryS3()
    with pytest.raises(registry.RegistryError, match="no registered candidate"):
        registry.record_gate_decision(s3, RUN_A, gate_result=gate(True), decision=decision(True), holdout={},
                                      reports=[])
    registry.register_candidate(s3, run_id=RUN_A, model_bytes=model_bytes, metadata=metadata(RUN_A))
    with pytest.raises(registry.RegistryError, match="not a QA gate result"):
        registry.record_gate_decision(s3, RUN_A, gate_result=gate(True) | {"stage": "data"},
                                      decision=decision(True), holdout={}, reports=[])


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
