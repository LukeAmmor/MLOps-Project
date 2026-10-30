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
  deployment,       the release under review, as the release tool computed it: the model
  release_checks    being released, what served before, the canary's size and state (and
                    the stable re-checks after an automatic rollback), the canary checks.
                    Never the human approval (approver, reason), the image's fault label,
                    storage references, or another run's id (a stable version's model is
                    "the previous model"; the run under review keeps its id).
"""
import json
import re

RULE_FIELDS = ("rule", "status", "value", "threshold", "detail")
CHECK_FIELDS = ("check", "target", "passed", "summary", "details")
RUN_ID = re.compile(r"\b(?:classic|agentic)-\d{8}T\d{6}Z-[0-9a-f]{6}\b")  # tools/run_record.py RUN_ID_PATTERN
PREVIOUS_MODEL = "(the previous model)"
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


# --- release ----------------------------------------------------------------------------------

def _other_runs_hidden(document, run_id: str):
    """`document` with every run id but `run_id` replaced (check summaries name the model a
    pod serves)."""
    text = RUN_ID.sub(lambda m: m.group(0) if m.group(0) == run_id else PREVIOUS_MODEL, json.dumps(document))
    return json.loads(text)


def _serving(state: dict | None, run_id: str):
    if state is None:
        return None
    return {"model": "this same model" if state["model_run_id"] == run_id else PREVIOUS_MODEL,
            "model_sha256": state["model_sha256"], "revision": state["revision"], "replicas": state["replicas"],
            "ready_replicas": state["ready_replicas"]}


def deployment(context: dict) -> dict:
    """tools/release.py _decision_evidence, as the release agent sees it."""
    run_id, before, replicas = context["run_id"], context["before"], context["replicas"]
    stable = _serving(before["stable"], run_id)
    current = stable["ready_replicas"] if stable else 0
    rolled_back = context["automatic_rollback"]
    view = {
        "model_released": {"run_id": run_id, "model_sha256": context["model_sha256"]},
        "serving_before": stable or "nothing: this is the first version of the service",
        "rollout": {"new_version_replicas": replicas["canary"], "current_version_replicas": current,
                    "traffic_to_new_version": f"about {replicas['canary']} request in {replicas['canary'] + current} "
                                              "once it is ready" if current else "all of it once it is ready",
                    "if_promoted": f"the current version is replaced by the new one, {replicas['stable']} replicas, "
                                   "one at a time, and every replica is checked again",
                    "if_rolled_back": "the new version is scaled to 0 replicas; the current version keeps serving"},
        "new_version_now": ("removed automatically after a failed check (scaled to 0 replicas); the current version "
                            "keeps serving all clients") if rolled_back else
                           "receiving part of the traffic, waiting for your decision",
    }
    if rolled_back:
        view["current_version_checked_again"] = [{k: c[k] for k in CHECK_FIELDS} for c in rolled_back["stable_checks"]]
    return _other_runs_hidden(view, run_id)


def release_checks(checks: list[dict], run_id: str) -> dict:
    """The canary checks as they ran (stopping at the first failure)."""
    return _other_runs_hidden({"passed": bool(checks) and all(c["passed"] for c in checks),
                               "checks": [{k: c[k] for k in CHECK_FIELDS} for c in checks]}, run_id)
