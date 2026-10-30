"""Record the human decision on a run awaiting approval (host side, standard library only).

    python3 -m pipeline_classic.approve <run_id> --decision approve --approver "Full Name" --reason "..."

The registry step checks that the candidate passed the QA gate and has no decision
yet, records the approval and, on approve, points models/production.json at the
candidate. The recorder then stores reports/runs/<run_id>/approval.json next to the
run record. Both steps follow tools/approval.py, the path the approval interface
(approval_ui/) uses too. This is the only way into production, and only a person
runs it: no pipeline, classic or agentic, calls it.

Exit code: 0 recorded, 1 refused or failed.
"""
import argparse
import json
import sys

from pipeline_classic.run import COMPOSE, PipelineError, run_container, store_with_recorder
from tools import run_record as rr
from tools.approval import decide


def record_in_registry(run_id: str, *, decision: str, approver: str, reason: str) -> dict:
    """The registry decision, in the registry step's container (its identity only)."""
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", "registry", "python", "-m", "pipeline_classic.steps", "approve"]
    res = run_container(cmd, {"run_id": run_id, "decision": decision, "approver": approver, "reason": reason},
                        "approve", timeout=300)
    if res["status"] != "completed":
        raise PipelineError(f"registry refused or failed:\n{res['error']}")
    return res["result"]["outputs"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--decision", required=True, choices=sorted(rr.APPROVAL_DECISIONS))
    parser.add_argument("--approver", required=True, help="full name of the person deciding")
    parser.add_argument("--reason", required=True, help="why (kept in the registry and the approval record)")
    args = parser.parse_args()
    rr.check_run_id(args.run_id)

    result = decide(args.run_id, decision=args.decision, approver=args.approver, reason=args.reason,
                    record_decision=record_in_registry,
                    store_record=lambda approval: store_with_recorder("approval", approval))
    production = result["production"]
    print(f"{args.run_id}: {args.decision} recorded"
          + (f"; production now points at this candidate (production.json version {production['version_id']})"
             if production else ""), file=sys.stderr)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
