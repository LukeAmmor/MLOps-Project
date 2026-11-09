"""Model registry in the models bucket, shared by both pipelines. Only the registry
step writes it; QA and release read it.

    candidates/<run_id>/model.skops         the trained model (skops, SHA-256 in metadata)
    candidates/<run_id>/metadata.json       dataset hashes, git commit, MLflow run, training
                                            metrics, author, registration time
    candidates/<run_id>/gate_decision.json  gate result, test metrics (any task type), the gate decision
    candidates/<run_id>/approval.json       the human decision (approve / reject)
    candidates/<run_id>/approval_correction.json  correction of a recorded approval
                                            (operator only, setup credentials)
    production/<family>.json                pointer to the production model of one family
                                            (tools/family.py; version history = its promotions)
    production.json                         the pointer from before families: models with no
                                            input schema only, left as it was

Every fact is its own object, written once (the server refuses a second write),
so the status of a candidate is derived from which objects exist, never stored
as a mutable field. The bucket is versioned and no identity may delete: the
version history of production.json is the history of promotions, and a rollback
is a new version pointing at an earlier candidate.

A recorded approval is never rewritten. If it holds a mistake (e.g. the
approver's name), the operator adds a correction next to it, and every reader
here (read_approval, status, get_production) applies it, keeping the recorded
value alongside. The registry identity is denied writing corrections.
"""
import json
import os
import sys

from tools import family as families
from tools.run_record import SCHEMA_VERSION, check_run_id, utc_now
from tools.storage import AlreadyExistsError, exists, get_json, get_verified, iter_objects, put_json, put_versioned
from tools.model_file import MODEL_FORMAT, load_model

BUCKET = "models"
PRODUCTION_KEY = "production.json"
PRODUCTION_PREFIX = "production/"
CORRECTION_FILE = "approval_correction.json"

STATUSES = ("unknown", "candidate", "awaiting_approval", "rejected_by_gate", "approved", "rejected")


class RegistryError(Exception):
    """The registry refuses the operation (wrong state, mismatched hash, double write)."""


def candidate_key(run_id: str, name: str) -> str:
    return f"candidates/{check_run_id(run_id)}/{name}"


def _put_once(s3, key: str, document: dict, run_id: str, bucket: str = BUCKET) -> dict:
    try:
        stored = put_json(s3, bucket, key, document, {"run-id": run_id}, new=True)
    except AlreadyExistsError:
        raise RegistryError(f"s3://{bucket}/{key} already exists: registry facts are written once") from None
    return {"bucket": bucket, "key": key, "version_id": stored["version_id"], "sha256": stored["sha256"]}


# --- candidates ----------------------------------------------------------------------------

def register_candidate(s3, *, run_id: str, model_bytes: bytes, metadata: dict) -> dict:
    """Store the model and its metadata. Returns refs of both."""
    key = candidate_key(run_id, "model.skops")
    if exists(s3, BUCKET, candidate_key(run_id, "metadata.json")):
        raise RegistryError(f"run {run_id} already registered a candidate")
    stored = put_versioned(s3, BUCKET, key, model_bytes, {"run-id": run_id, "format": MODEL_FORMAT})
    model = {"bucket": BUCKET, "key": key, "version_id": stored["version_id"], "sha256": stored["sha256"],
             "format": MODEL_FORMAT}
    document = metadata | {"run_id": run_id, "model": model, "registered_at": utc_now()}
    return {"model": model, "metadata": _put_once(s3, candidate_key(run_id, "metadata.json"), document, run_id)}


def load_candidate(s3, run_id: str) -> tuple[dict, object]:
    """(metadata, model); the model file must match the hash recorded at registration."""
    metadata, _ = get_json(s3, BUCKET, candidate_key(run_id, "metadata.json"))
    ref = metadata["model"]
    data, info = get_verified(s3, ref["bucket"], ref["key"], ref["version_id"])
    if info["sha256"] != ref["sha256"]:
        raise RegistryError(f"candidate {run_id}: model sha256 {info['sha256']} != registered {ref['sha256']}")
    return metadata, load_model(data)


GATE_TASKS = ("binary", "multiclass", "regression")


def record_gate_decision(s3, run_id: str, *, gate_result: dict, decision: dict, metrics: dict,
                         is_test: bool = False) -> dict:
    """The quality gate result (pipeline/gate.py), the person's decision at the gate, and the
    test metrics of the model and of its Dummy baseline, for any task type:
    metrics = {"task_type", "primary_metric", "model": {...}, "baseline": {...}, "groups"}.
    awaiting_approval when the gate passed and the person approved registration."""
    if not exists(s3, BUCKET, candidate_key(run_id, "metadata.json")):
        raise RegistryError(f"run {run_id} has no registered candidate")
    if not isinstance(gate_result.get("passed"), bool) or not isinstance(gate_result.get("rules"), list) \
            or not {"path", "sha256"} <= set(gate_result.get("gate") or {}):
        raise RegistryError("gate_result is not a gate result (passed, rules, gate file)")
    if metrics.get("task_type") not in GATE_TASKS:
        raise RegistryError(f"metrics.task_type must be one of {GATE_TASKS}")
    primary = metrics.get("primary_metric")
    for side in ("model", "baseline"):
        if not isinstance(metrics.get(side), dict) or primary not in metrics[side]:
            raise RegistryError(f"metrics.{side} must hold the primary metric {primary!r}")
    if not decision.get("option") or not str(decision.get("by") or "").strip():
        raise RegistryError("the gate decision needs the option chosen and who chose it")
    awaiting = gate_result["passed"] and decision["option"] == "approve_registration"
    document = {
        "run_id": run_id,
        "status": "awaiting_approval" if awaiting else "rejected_by_gate",
        "gate": gate_result,
        "decision": decision,
        "metrics": metrics,
        "is_test": bool(is_test),
        "recorded_at": utc_now(),
    }
    return _put_once(s3, candidate_key(run_id, "gate_decision.json"), document, run_id)


def _correction(s3, run_id: str) -> dict | None:
    key = candidate_key(run_id, CORRECTION_FILE)
    return get_json(s3, BUCKET, key)[0] if exists(s3, BUCKET, key) else None


def _corrected_approver(recorded: str, correction: dict | None) -> dict:
    """{"approver": name to use, "recorded_approver": name as recorded (if corrected)}."""
    if correction is None:
        return {"approver": recorded}
    if correction["field"] != "approver" or correction["recorded_value"] != recorded:
        raise RegistryError(f"correction for run {correction['run_id']} does not match the recorded approval")
    return {"approver": correction["corrected_value"], "recorded_approver": recorded,
            "correction": {k: correction[k] for k in ("corrected_by", "reason", "at")}}


def read_approval(s3, run_id: str) -> dict | None:
    """The human decision on a candidate, with any operator correction applied."""
    key = candidate_key(run_id, "approval.json")
    if not exists(s3, BUCKET, key):
        return None
    approval, _ = get_json(s3, BUCKET, key)
    return approval | _corrected_approver(approval["approver"], _correction(s3, run_id))


def status(s3, run_id: str) -> str:
    approval = read_approval(s3, run_id)
    if approval is not None:
        return "approved" if approval["decision"] == "approve" else "rejected"
    if exists(s3, BUCKET, candidate_key(run_id, "gate_decision.json")):
        gate_decision, _ = get_json(s3, BUCKET, candidate_key(run_id, "gate_decision.json"))
        return gate_decision["status"]
    if exists(s3, BUCKET, candidate_key(run_id, "metadata.json")):
        return "candidate"
    return "unknown"


# --- human approval and production -----------------------------------------------------------

def family_key(family: str) -> str:
    return f"{PRODUCTION_PREFIX}{families.check_name(family)}.json"


def record_approval(s3, run_id: str, *, decision: str, approver: str, reason: str, family: str | None = None) -> dict:
    """Record a human decision on a candidate awaiting approval; on approve, point production at
    it: the pointer of its family (`family`, the name the release step gave it). A candidate with no
    input schema has no family and moves the old production.json, as before families. There is no
    other way into production: a candidate that failed the gate, or was never judged by it, cannot
    be approved, and neither can a test run (is_test in its metadata)."""
    if decision not in ("approve", "reject"):
        raise RegistryError(f"decision must be approve or reject, got {decision!r}")
    if not approver.strip() or not reason.strip():
        raise RegistryError("an approval needs the approver's name and a reason")
    current = status(s3, run_id)
    if current != "awaiting_approval":
        raise RegistryError(f"run {run_id} is {current}, not awaiting_approval")
    metadata, identity = None, None
    if decision == "approve":   # a test run may be rejected (cleared), never approved into production
        metadata, _ = get_json(s3, BUCKET, candidate_key(run_id, "metadata.json"))
        if metadata.get("is_test"):
            raise RegistryError(f"run {run_id} is a test run: it cannot be approved into production")
        identity = families.of_metadata(metadata)
        if identity is not None and family is None:
            raise RegistryError(f"run {run_id} belongs to a model family: it enters production through its promote step")
    at = utc_now()
    approval = {"run_id": run_id, "decision": decision, "approver": approver, "reason": reason, "at": at}
    result = {"approval": _put_once(s3, candidate_key(run_id, "approval.json"), approval, run_id) | approval,
              "production": None}
    if decision == "approve":
        key = family_key(family) if identity is not None else PRODUCTION_KEY
        previous = _read_pointer(s3, key)
        pointer = {
            "run_id": run_id,
            "model": metadata["model"],
            "dataset": metadata["dataset"],
            "git_commit": metadata["git_commit"],
            "approved_by": approver,
            "approved_at": at,
            "reason": reason,
            "previous_run_id": previous["run_id"] if previous else None,
        }
        if identity is not None:
            pointer |= {"family": family, "identity": identity}
        stored = put_json(s3, BUCKET, key, pointer, {"run-id": run_id})
        result["production"] = {"bucket": BUCKET, "key": key, "version_id": stored["version_id"],
                                "sha256": stored["sha256"]}
    return result


def _read_pointer(s3, key: str) -> dict | None:
    """A production pointer, with any correction of its approval applied to approved_by."""
    if not exists(s3, BUCKET, key):
        return None
    pointer, info = get_json(s3, BUCKET, key)
    approver = _corrected_approver(pointer["approved_by"], _correction(s3, pointer["run_id"]))
    corrected = {"approved_by": approver["approver"]}
    if "recorded_approver" in approver:
        corrected |= {"approved_by_recorded": approver["recorded_approver"], "correction": approver["correction"]}
    return pointer | corrected | {"pointer_version_id": info["version_id"]}


def get_production(s3) -> dict | None:
    """The pointer from before families (models with no input schema)."""
    return _read_pointer(s3, PRODUCTION_KEY)


def get_family_production(s3, family: str) -> dict | None:
    """The production model of one family."""
    return _read_pointer(s3, family_key(family))


def family_pointers(s3) -> list[dict]:
    """The production pointer of every family that has one, by family name."""
    keys = [item["Key"] for item in iter_objects(s3, BUCKET, PRODUCTION_PREFIX)]
    return [_read_pointer(s3, key) for key in sorted(keys)]


def production_pointer_of(s3, run_id: str) -> dict | None:
    """The production pointer that names this run, if any."""
    return next((p for p in [get_production(s3), *family_pointers(s3)] if p and p["run_id"] == run_id), None)


def load_production(s3) -> tuple[dict | None, object | None]:
    """(pointer, model) of the production model, or (None, None) before the first approval."""
    pointer = get_production(s3)
    if pointer is None:
        return None, None
    ref = pointer["model"]
    data, info = get_verified(s3, ref["bucket"], ref["key"], ref["version_id"])
    if info["sha256"] != ref["sha256"]:
        raise RegistryError(f"production model sha256 {info['sha256']} != recorded {ref['sha256']}")
    return pointer, load_model(data)


# --- corrections (operator only: setup credentials) ------------------------------------------

def record_approver_correction(s3, run_id: str, *, corrected_approver: str, corrected_by: str, reason: str,
                               written_by: str) -> list[dict]:
    """Correct the approver's name of a recorded approval without rewriting it.

    Writes the same correction next to the approval in the registry and next to the
    approval record in reports/runs/ (both write-once). Needs setup credentials: the
    registry identity is denied the correction key, and only setup can read and
    write reports/runs/ besides the write-only recorder."""
    from tools.run_record import BUCKET as RECORDS_BUCKET, RUNS_PREFIX

    if not all(v.strip() for v in (corrected_approver, corrected_by, reason, written_by)):
        raise RegistryError("a correction needs the corrected name, who corrected it, a reason and the writer")
    approval_key = candidate_key(run_id, "approval.json")
    approval, info = get_json(s3, BUCKET, approval_key)
    if approval["approver"] == corrected_approver:
        raise RegistryError(f"run {run_id}: the recorded approver is already {corrected_approver!r}")
    record_key = f"{RUNS_PREFIX}{run_id}/approval.json"
    record, record_info = get_json(s3, RECORDS_BUCKET, record_key)
    corrects = [{"bucket": BUCKET, "key": approval_key, "version_id": info["version_id"], "sha256": info["sha256"]},
                {"bucket": RECORDS_BUCKET, "key": record_key, "sha256": record_info["sha256"]}]
    pointer = production_pointer_of(s3, run_id)
    if pointer:
        key = family_key(pointer["family"]) if "family" in pointer else PRODUCTION_KEY
        corrects.append({"bucket": BUCKET, "key": key, "version_id": pointer["pointer_version_id"], "field": "approved_by"})
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "field": "approver",
        "recorded_value": approval["approver"],
        "corrected_value": corrected_approver,
        "corrected_by": corrected_by,
        "written_by": written_by,
        "reason": reason,
        "at": utc_now(),
        "corrects": corrects,
    }
    return [_put_once(s3, candidate_key(run_id, CORRECTION_FILE), document, run_id),
            _put_once(s3, f"{RUNS_PREFIX}{run_id}/{CORRECTION_FILE}", document, run_id, bucket=RECORDS_BUCKET)]


def main() -> int:
    """Operator command, setup credentials only:

    docker compose ... run --rm -T setup python -m tools.registry correct-approver <run_id> \
        --corrected "Name" --corrected-by "Name" --reason "..." --written-by "..."
    """
    import argparse

    from tools.storage import s3_client

    if os.environ.get("PIPELINE_STEP"):
        print("corrections are written with setup credentials, never by a pipeline identity", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(prog="python -m tools.registry", description=main.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    correct = sub.add_parser("correct-approver")
    correct.add_argument("run_id")
    for flag in ("--corrected", "--corrected-by", "--reason", "--written-by"):
        correct.add_argument(flag, required=True)
    args = parser.parse_args()
    refs = record_approver_correction(s3_client(), check_run_id(args.run_id), corrected_approver=args.corrected,
                                      corrected_by=args.corrected_by, reason=args.reason, written_by=args.written_by)
    print(json.dumps(refs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
