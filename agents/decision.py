"""From an agent's review to the stage decision in the run record, under the two rules every
agent works within:

  floor        the deterministic gate is a hard floor: when it failed, the stage stops
               whatever the agent decided (decided_by "quality_gate", unless the agent
               chose stop itself);
  fail closed  an agent that did not decide (LLM error, call or time limit, plain answer,
               a runaway of calls) stops the run (decided_by "agent_guard"), reason recorded.

An agent decides stop, escalate, or the stage's way forward ("proceed" at the data and
training stages, "request_approval" at QA; training has no gate, so no floor). The run
record keeps its decision vocabulary for both pipelines (tools/run_record.py DECISIONS):
escalate is recorded as the way forward, with details.agent_decision "escalate"; its
concerns go to the record's concerns, which the human approver sees.

Returns what the decision layer hands the shared stage (pipeline_classic/steps.py run):
the decision fields, plus "concerns", "llm" (run record usage fields) and "agent" (the
review, kept in the stage outputs, with the approval summary the QA agent wrote, if any).

The release agent (release_decision) works within the same two rules, on the canary:

  floor        the release checks: after a failed check the canary is rolled back
               (automatically, before the agent runs: tools/release.py) whatever the
               agent decided (decided_by "canary_checks", unless it chose rollback itself);
  fail closed  a release agent that did not decide rolls the canary back (agent_guard).

It decides promote or rollback, and writes the release summary. Its decision, concerns,
LLM usage and review go to the deployment report's decision (tools/release.py).
"""
GUARD = "agent_guard"
FLOOR = "quality_gate"
CHECKS_FLOOR = "canary_checks"


def concerns(review: dict) -> list[dict]:
    """The concerns the agent raised, in order, with the time of each call."""
    return [{"concern": c["arguments"]["message"].strip(), "at": c["at"]} for c in review["tool_calls"]
            if c["ok"] and c["tool"] == "raise_concern"]


def summary(review: dict, tool: str) -> str | None:
    """The summary the agent wrote with `tool` (the last one, if it wrote several), or None."""
    written = [c["arguments"]["summary"].strip() for c in review["tool_calls"] if c["ok"] and c["tool"] == tool]
    return written[-1] if written else None


def approval_summary(review: dict) -> str | None:
    return summary(review, "write_approval_summary")


def _agent_record(record: dict, review: dict, decision: str | None, rationale: str | None, raised: list[dict]) -> dict:
    return record | {"status": review["status"], "error": review["error"], "decision": decision,
                     "rationale": rationale, "concerns": [c["concern"] for c in raised],
                     "tool_calls": review["tool_calls"], "llm_calls": review["llm_calls"],
                     "transcript": review["transcript"]}


def stage_decision(*, agent: str, review: dict, forward: str, gate_result: dict | None, record: dict) -> dict:
    """`record`: what the stage outputs keep about the agent besides its review (definition
    hashes, LLM runtime)."""
    raised_by = f"{agent}_agent"
    failed_rules = [r["rule"] for r in (gate_result or {}).get("rules", []) if r["status"] == "fail"]
    gate_passed = gate_result is None or gate_result["passed"]
    decided = review["status"] == "decided"
    agent_decision = review["decision"]["decision"] if decided else None
    rationale = review["decision"]["rationale"] if decided else None

    if not gate_passed and agent_decision != "stop":
        what = f"chose {agent_decision}: {rationale}" if decided else f"did not decide: {review['error']}"
        decision, decided_by = "stop", FLOOR
        reason = f"{gate_result['stage']} gate failed ({', '.join(failed_rules)}); the {agent} agent {what}"
    elif not decided:
        decision, decided_by = "stop", GUARD
        reason = f"the {agent} agent did not decide, run stopped (fail closed): {review['error']}"
    else:
        decision, decided_by = ("stop" if agent_decision == "stop" else forward), raised_by
        reason = f"{agent} agent: {agent_decision}: {rationale}"

    raised = concerns(review)
    return {
        "decision": decision,
        "reason": reason,
        "decided_by": decided_by,
        "details": {"agent_decision": agent_decision, "agent_status": review["status"], "gate_passed": gate_passed,
                    "floor_applied": decided_by == FLOOR, "failed_rules": failed_rules, "concerns": len(raised)},
        "concerns": [c | {"raised_by": raised_by} for c in raised],
        "llm": review["usage"],
        "agent": _agent_record(record, review, agent_decision, rationale, raised)
        | {"approval_summary": approval_summary(review)},
    }


def release_decision(*, review: dict, checks: list[dict], record: dict) -> dict:
    """The release decision after the release agent's review of the canary checks.
    `record`: what the report keeps about the agent besides its review."""
    raised_by = "release_agent"
    failed = [c for c in checks if not c["passed"]]
    passed = bool(checks) and not failed
    decided = review["status"] == "decided"
    agent_decision = review["decision"]["decision"] if decided else None
    rationale = review["decision"]["rationale"] if decided else None

    if not passed and agent_decision != "rollback":
        what = f"chose {agent_decision}: {rationale}" if decided else f"did not decide: {review['error']}"
        named = ", ".join(f"{c['check']} on {c['target']}" for c in failed) or "no check ran"
        decision, decided_by = "rollback", CHECKS_FLOOR
        reason = f"canary checks failed ({named}); the release agent {what}"
    elif not decided:
        decision, decided_by = "rollback", GUARD
        reason = f"the release agent did not decide, canary rolled back (fail closed): {review['error']}"
    else:
        decision, decided_by = agent_decision, raised_by
        reason = f"release agent: {agent_decision}: {rationale}"

    raised = concerns(review)
    return {
        "decision": decision,
        "reason": reason,
        "decided_by": decided_by,
        "details": {"agent_decision": agent_decision, "agent_status": review["status"], "checks_passed": passed,
                    "floor_applied": decided_by == CHECKS_FLOOR, "failed_checks": [c["check"] for c in failed],
                    "checks": len(checks), "concerns": len(raised)},
        "concerns": [c | {"raised_by": raised_by} for c in raised],
        "llm": review["usage"],
        "agent": _agent_record(record, review, agent_decision, rationale, raised)
        | {"release_summary": summary(review, "write_release_summary")},
    }
