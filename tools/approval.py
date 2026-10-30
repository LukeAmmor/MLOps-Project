"""The one way to record a human decision on a run awaiting approval, shared by the
command line (pipeline_classic/approve.py) and the approval interface (approval_ui/).

Two steps, always in this order:
  1. the registry decision (tools.registry.record_approval): refused unless the run is
     awaiting approval and the decision has a name and a reason; written once; on
     approve, models/production.json points at the candidate;
  2. the approval record built from what the registry returned, checked by
     tools.run_record.validate_approval and stored once in reports/runs/<run_id>/.

Callers differ only in the identity that performs each step: the command line runs the
registry step and the recorder in two containers; the interface holds one identity
limited to exactly these writes (infra/iam/policies/approval-ui.json). No pipeline,
classic or agentic, calls this.

Standard library only: the command line imports it on the host.
"""
from tools import run_record as rr


def decide(run_id: str, *, decision: str, approver: str, reason: str, record_decision, store_record) -> dict:
    """`record_decision(run_id, decision=, approver=, reason=)` returns the registry's result
    (tools.registry.record_approval); `store_record(approval)` stores the approval record and
    returns where. Returns what both callers report."""
    rr.check_run_id(run_id)
    registry = record_decision(run_id, decision=decision, approver=approver, reason=reason)
    approval = rr.validate_approval({
        "schema_version": rr.SCHEMA_VERSION, "run_id": run_id, "decision": decision, "approver": approver,
        "reason": reason, "at": registry["approval"]["at"], "registry": registry,
    })
    stored = store_record(approval)
    return {"run_id": run_id, "decision": decision, "approval_record": stored, "production": registry["production"]}
