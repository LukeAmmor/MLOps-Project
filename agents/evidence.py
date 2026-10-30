"""What an agent may see of a gate result: the rules that ran, nothing about the gate itself.

Agent visibility is enforced here, in the agents' tools, not in storage (CLAUDE.md
decisions): an agent sees whether the stage passed and, for each rule that ran, its status,
value, threshold and detail. Disabled rules are omitted (not shown as skipped), and so are
the gate file's hash and path. The full result, skipped rules included, stays in the run
record, which no step identity can read (tests/test_agent_visibility.py, tests/test_access.py).
"""

RULE_FIELDS = ("rule", "status", "value", "threshold", "detail")


def visible_gate(gate_result: dict) -> dict:
    ran = [{k: r[k] for k in RULE_FIELDS} for r in gate_result["rules"] if r["status"] != "skipped"]
    return {"passed": all(r["status"] == "pass" for r in ran), "checks": ran}
