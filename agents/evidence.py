"""What an agent may see: the evidence its stage computed, nothing about the gate itself and
nothing about where things are stored.

Agent visibility is enforced here, in the agents' tools, not in storage (CLAUDE.md
decisions):

  visible_gate      a gate result as the rules that ran: whether the stage passed and, for
                    each rule that ran, its status, value, threshold and detail. Disabled
                    rules are omitted (not shown as skipped), and so are the gate file's
                    hash and path. The full result, skipped rules included, stays in the
                    run record, which no step identity can read (tests/test_agent_visibility.py,
                    tests/test_access.py).
  training_results  the training step's metrics and parameters, as training computed them.
  evaluation        the QA step's evaluation (tools/evaluation.py) without its storage
                    references (model, holdout and reference files, their versions and
                    hashes), the prediction fingerprint, or the production model's run id:
                    every metric, nothing that points elsewhere. The per-column drift
                    lists each column's score and verdict, with the threshold and the
                    method of each column stated once (the same numbers, in fewer tokens:
                    the QA agent works in the same 8192-token context as the others).
"""

RULE_FIELDS = ("rule", "status", "value", "threshold", "detail")
# The QA evaluation's metric sections, shown as computed.
EVALUATION_SECTIONS = ("performance", "fairness", "robustness", "target_drift")
# Comparison fields that name or locate the production model rather than measure it.
COMPARISON_REFERENCES = ("production_run_id", "production_model")


def visible_gate(gate_result: dict) -> dict:
    ran = [{k: r[k] for k in RULE_FIELDS} for r in gate_result["rules"] if r["status"] != "skipped"]
    return {"passed": all(r["status"] == "pass" for r in ran), "checks": ran}


def training_results(metrics: dict, params: dict) -> dict:
    return {"metrics": metrics, "configuration": params}


def data_drift(summary: dict) -> dict:
    """tools/evaluation.py drift_report's summary, each column's method and threshold stated
    once; as computed if the columns do not share one threshold."""
    columns = summary["columns"]
    thresholds = {c["threshold"] for c in columns.values()}
    if len(thresholds) != 1:
        return summary
    by_method: dict[str, list[str]] = {}
    for name, column in columns.items():
        by_method.setdefault(column["method"], []).append(name)
    return {k: v for k, v in summary.items() if k != "columns"} | {
        "threshold": thresholds.pop(), "columns_by_method": by_method,
        "columns": {name: {"score": c["score"], "drifted": c["drifted"]} for name, c in columns.items()}}


def evaluation(evaluation: dict) -> dict:
    comparison = evaluation["comparison"]
    return {
        "holdout_rows": evaluation["holdout"]["rows"],
        **{section: evaluation[section] for section in EVALUATION_SECTIONS},
        "data_drift": data_drift(evaluation["data_drift"]),
        "comparison_with_production": (
            {"production_model": "none yet: this would be the first model in production"} if comparison is None
            else {k: v for k, v in comparison.items() if k not in COMPARISON_REFERENCES}),
    }
