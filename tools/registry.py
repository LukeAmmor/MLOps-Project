"""Model registry in the models bucket, shared by both pipelines. Only the registry
step writes it; QA and release read it.

    candidates/<run_id>/model.skops         the trained model (skops, SHA-256 in metadata)
    candidates/<run_id>/metadata.json       dataset hashes, git commit, MLflow run, training
                                            metrics, author, registration time
    candidates/<run_id>/gate_decision.json  QA gate result, holdout metrics, the decision
    candidates/<run_id>/approval.json       the human decision (approve / reject)
    production.json                         pointer to the production model

Every fact is its own object, written once (a second write is refused), so the
status of a candidate is derived from which objects exist, never stored as a
mutable field. The bucket is versioned and no identity may delete: the version
history of production.json is the history of promotions, and a rollback is a
new version pointing at an earlier candidate.
"""
from tools.run_record import check_run_id, utc_now
from tools.storage import exists, get_json, get_verified, put_json, put_versioned
from tools.training import MODEL_FORMAT, load_model

BUCKET = "models"
PRODUCTION_KEY = "production.json"

STATUSES = ("unknown", "candidate", "awaiting_approval", "rejected_by_gate", "approved", "rejected")


class RegistryError(Exception):
    """The registry refuses the operation (wrong state, mismatched hash, double write)."""


def candidate_key(run_id: str, name: str) -> str:
    return f"candidates/{check_run_id(run_id)}/{name}"


def _put_once(s3, key: str, document: dict, run_id: str) -> dict:
    if exists(s3, BUCKET, key):
        raise RegistryError(f"s3://{BUCKET}/{key} already exists: registry facts are written once")
    stored = put_json(s3, BUCKET, key, document, {"run-id": run_id})
    return {"bucket": BUCKET, "key": key, "version_id": stored["version_id"], "sha256": stored["sha256"]}


# --- MLflow (read-only for the registry identity) ----------------------------------------

def fetch_mlflow_run(mlflow_run_id: str) -> dict:
    from mlflow.tracking import MlflowClient

    run = MlflowClient().get_run(mlflow_run_id)
    return {"experiment_id": run.info.experiment_id, "params": dict(run.data.params),
            "metrics": dict(run.data.metrics), "tags": {k: v for k, v in run.data.tags.items()
                                                        if not k.startswith("mlflow.")}}


def download_mlflow_artifact(mlflow_run_id: str, artifact: str) -> bytes:
    import tempfile
    from pathlib import Path

    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        return Path(mlflow.artifacts.download_artifacts(run_id=mlflow_run_id, artifact_path=artifact,
                                                        dst_path=tmp)).read_bytes()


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


def record_gate_decision(s3, run_id: str, *, gate_result: dict, decision: dict, holdout: dict,
                         reports: list[dict]) -> dict:
    """The QA gate result and what the decision layer made of it."""
    if not exists(s3, BUCKET, candidate_key(run_id, "metadata.json")):
        raise RegistryError(f"run {run_id} has no registered candidate")
    if gate_result.get("stage") != "qa":
        raise RegistryError("gate_result is not a QA gate result")
    awaiting = gate_result["passed"] and decision["decision"] == "request_approval"
    document = {
        "run_id": run_id,
        "status": "awaiting_approval" if awaiting else "rejected_by_gate",
        "gate": gate_result,
        "decision": decision,
        "holdout": holdout,
        "reports": reports,
        "recorded_at": utc_now(),
    }
    return _put_once(s3, candidate_key(run_id, "gate_decision.json"), document, run_id)


def status(s3, run_id: str) -> str:
    if exists(s3, BUCKET, candidate_key(run_id, "approval.json")):
        approval, _ = get_json(s3, BUCKET, candidate_key(run_id, "approval.json"))
        return "approved" if approval["decision"] == "approve" else "rejected"
    if exists(s3, BUCKET, candidate_key(run_id, "gate_decision.json")):
        gate_decision, _ = get_json(s3, BUCKET, candidate_key(run_id, "gate_decision.json"))
        return gate_decision["status"]
    if exists(s3, BUCKET, candidate_key(run_id, "metadata.json")):
        return "candidate"
    return "unknown"


# --- human approval and production -----------------------------------------------------------

def record_approval(s3, run_id: str, *, decision: str, approver: str, reason: str) -> dict:
    """Record a human decision on a candidate awaiting approval; on approve, point
    production at it. There is no other way into production: a candidate that failed
    the gate, or was never judged by it, cannot be approved."""
    if decision not in ("approve", "reject"):
        raise RegistryError(f"decision must be approve or reject, got {decision!r}")
    if not approver.strip() or not reason.strip():
        raise RegistryError("an approval needs the approver's name and a reason")
    current = status(s3, run_id)
    if current != "awaiting_approval":
        raise RegistryError(f"run {run_id} is {current}, not awaiting_approval")
    at = utc_now()
    approval = {"run_id": run_id, "decision": decision, "approver": approver, "reason": reason, "at": at}
    result = {"approval": _put_once(s3, candidate_key(run_id, "approval.json"), approval, run_id) | approval,
              "production": None}
    if decision == "approve":
        metadata, _ = get_json(s3, BUCKET, candidate_key(run_id, "metadata.json"))
        previous = get_production(s3)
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
        stored = put_json(s3, BUCKET, PRODUCTION_KEY, pointer, {"run-id": run_id})
        result["production"] = {"bucket": BUCKET, "key": PRODUCTION_KEY, "version_id": stored["version_id"],
                                "sha256": stored["sha256"]}
    return result


def get_production(s3) -> dict | None:
    if not exists(s3, BUCKET, PRODUCTION_KEY):
        return None
    pointer, info = get_json(s3, BUCKET, PRODUCTION_KEY)
    return pointer | {"pointer_version_id": info["version_id"]}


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
