"""What the approval interface reads and writes, without Streamlit: unit-tested in the
pipeline image; approval_ui/app.py only lays it out.

Reads, with the interface's own storage identity (infra/iam/policies/approval-ui.json):
run records (reports/runs/), QA reports (reports/qa/), deployment reports
(reports/deployments/) and the registry facts in models/ (never a model file).
Writes only through tools.approval.decide, the command line's path: the registry
decision, then the approval record, each written once.
"""
import json
import os
import urllib.request

from tools import approval, registry
from tools import run_record as rr
from tools.storage import get_json, get_verified, iter_objects, s3_client

REPORTS = "reports"
DEPLOYMENTS_PREFIX = "deployments/"
SERVING_URL = os.environ.get("SERVING_URL", "http://host.docker.internal:8080")
# Run artifacts the interface opens: only reports, never the candidate model file.
REPORT_KINDS = ("evaluation", "data_drift_report", "target_drift_report")


def client():
    return s3_client()


def load_runs(s3) -> list[dict]:
    """Every run record, newest first."""
    records = [get_json(s3, REPORTS, obj["Key"])[0] for obj in iter_objects(s3, REPORTS, rr.RUNS_PREFIX)
               if obj["Key"].endswith("/run_record.json")]
    return sorted(records, key=lambda r: r["started_at"], reverse=True)


def load_decisions(s3, records: list[dict]) -> dict[str, dict | None]:
    """The human decision on each run that asked for one (registry, corrections applied):
    None while it waits. Runs stopped or failed never asked, and are left out."""
    return {r["run_id"]: registry.read_approval(s3, r["run_id"])
            for r in records if r["outcome"]["status"] == "awaiting_approval"}


def load_production(s3) -> dict | None:
    return registry.get_production(s3)


def load_deployments(s3) -> list[dict]:
    """Every deployment report, newest first."""
    reports = [get_json(s3, REPORTS, obj["Key"])[0] for obj in iter_objects(s3, REPORTS, DEPLOYMENTS_PREFIX)
               if obj["Key"].endswith("/report.json")]
    return sorted(reports, key=lambda r: r["started_at"], reverse=True)


def serving(deployments: list[dict]) -> dict | None:
    """What the cluster serves, as the latest release that reached it recorded it."""
    for report in deployments:
        stable = (report.get("after") or {}).get("stable")
        if stable:
            return stable | {"recorded_by": report["deployment_id"], "recorded_at": report["ended_at"]}
    return None


def service_answers(url: str = SERVING_URL, timeout: float = 2.0) -> bool:
    """Live check of the model API's public health endpoint (no credential)."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as response:
            return response.status == 200 and json.loads(response.read()).get("status") == "ok"
    except (OSError, ValueError):
        return False


def report_refs(record: dict) -> dict[str, dict]:
    """The run's reports by kind (reports bucket only)."""
    return {a["kind"]: a for a in record.get("artifacts", [])
            if a.get("kind") in REPORT_KINDS and a.get("bucket") == REPORTS}


def report_bytes(s3, ref: dict) -> bytes:
    """A report's content, checked against its recorded SHA-256."""
    if ref.get("bucket") != REPORTS or ref.get("kind") not in REPORT_KINDS:
        raise ValueError(f"not a report the interface opens: {ref.get('kind')}")
    data, _ = get_verified(s3, REPORTS, ref["key"])
    return data


def decide(s3, run_id: str, *, decision: str, approver: str, reason: str) -> dict:
    """Record the human decision exactly as the command line does (tools/approval.py)."""
    return approval.decide(
        run_id, decision=decision, approver=approver.strip(), reason=reason.strip(),
        record_decision=lambda run, **kwargs: registry.record_approval(s3, run, **kwargs),
        store_record=lambda document: rr.write("approval", document, s3=s3))
