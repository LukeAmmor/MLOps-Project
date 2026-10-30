"""Decision layer of the classic pipeline: fixed rules, one function per decision point.

This is the only part that differs from the agentic pipeline. Both run the same
stages (pipeline_classic/steps.py), which hand each decision point to a decision
layer: this module here, pipeline_agentic/layer.py (LLM agents) there, with the same
functions and arguments. Each function returns {"decision", "reason", "details"},
recorded as is in the run record (the release decision: in the deployment report).
`evidence` is what the stage shows an agent at that point; the fixed rules ignore it.
A run is released by the layer of the pipeline that produced it (tools/release.py).

The rules only follow the quality gate: a stage stops exactly when an enabled
gate rule fails. Evidence the gate does not cover (data profile, drift report,
robustness...) is computed and recorded, but never changes a decision here.
At release, the rule follows the canary checks: promote only if all passed.
"""
DECIDED_BY = "fixed_rules"
PIPELINE = "classic"


def decision_layer() -> dict:
    """The run record's decision_layer for the classic pipeline."""
    return {"kind": "fixed_rules", "module": "pipeline_classic/rules.py"}


def _failed(gate_result: dict) -> list[dict]:
    return [r for r in gate_result["rules"] if r["status"] == "fail"]


def _summary(gate_result: dict) -> str:
    counts = {}
    for r in gate_result["rules"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))


def _stop(stage: str, gate_result: dict) -> dict:
    failed = _failed(gate_result)
    reasons = "; ".join(f"{r['rule']} ({r['detail']})" for r in failed)
    return {"decision": "stop", "reason": f"{stage} gate failed: {reasons}",
            "details": {"failed_rules": [r["rule"] for r in failed], "rule_counts": _summary(gate_result)}}


def after_data_gate(gate_result: dict, evidence: dict | None = None) -> dict:
    """Data step, on the raw upload: clean and continue only if the data gate passed."""
    if not gate_result["passed"]:
        return _stop("data", gate_result)
    return {"decision": "proceed", "reason": f"data gate passed ({_summary(gate_result)}); clean and train",
            "details": {"failed_rules": [], "rule_counts": _summary(gate_result)}}


def after_training(metrics: dict, evidence: dict | None = None) -> dict:
    """Training step: the classic pipeline judges a model only at QA, on the holdout."""
    return {"decision": "proceed",
            "reason": f"model trained (cross-validated ROC AUC {metrics['cv_roc_auc_mean']:.4f}); evaluate at QA",
            "details": {}}


def after_qa_gate(gate_result: dict, evidence: dict | None = None) -> dict:
    """QA step: ask for human approval only if the QA gate passed. Never promote."""
    if not gate_result["passed"]:
        return _stop("qa", gate_result)
    return {"decision": "request_approval",
            "reason": f"QA gate passed ({_summary(gate_result)}); waiting for human approval",
            "details": {"failed_rules": [], "rule_counts": _summary(gate_result)}}


def after_canary_checks(checks: list[dict], evidence: dict | None = None) -> dict:
    """Release step: promote the canary only if every check ran and passed; otherwise roll
    it back (a failed check has already rolled it back: tools/release.py). Release only
    ever deploys a model a person approved."""
    failed = [c for c in checks if not c["passed"]]
    if not checks or failed:
        reasons = "; ".join(f"{c['check']} on {c['target']} ({c['summary']})" for c in failed) or "no check ran"
        return {"decision": "rollback", "reason": f"canary failed: {reasons}",
                "details": {"failed_checks": [c["check"] for c in failed], "checks": len(checks)}}
    return {"decision": "promote", "reason": f"all {len(checks)} canary checks passed",
            "details": {"failed_checks": [], "checks": len(checks)}}
