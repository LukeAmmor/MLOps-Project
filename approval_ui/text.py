"""Plain-language view of runs, checks and releases for the approval interface, for a
viewer who is not an engineer. Pure functions of the records (no storage, no Streamlit).

Gate results list only the rules that ran, with the measured value and the limit an
approver needs; the gate configuration itself (file, hash, switched-off rules) is never
shown, as in the Discord messages. Every run and release names the pipeline that produced
it. Runs of the agentic pipeline also carry each agent's decision and rationale, the
concerns the agents raised and the summary the QA agent wrote for the approver; their
releases, the release agent's decision, concerns and release summary. All are shown as the
agents wrote them (classic runs and releases have none).
"""
from datetime import datetime

# Run status: key -> (icon, label). Order of the keys is the order of urgency.
STATUS = {
    "decide": ("⏳", "Waiting for a decision"),
    "release": ("🟡", "Approved, waiting for release"),
    "serving": ("🟢", "Approved, in production"),
    "approved": ("✅", "Approved, since replaced"),
    "rejected": ("🚫", "Rejected by the approver"),
    "stopped": ("🛑", "Stopped by the checks"),
    "failed": ("❌", "Failed (technical error)"),
}

STAGES = {"data": "Data checks", "training": "Training", "register": "Registration", "qa": "Model checks",
          "record_gate_decision": "Gate decision"}

# Who made a decision or raised a concern (run record decided_by / raised_by, deployment
# report decision.decided_by), in words.
DECIDERS = {"data_agent": "the data agent", "training_agent": "the training agent", "qa_agent": "the QA agent",
            "release_agent": "the release agent",
            "agent_guard": "the safety guard, because an agent did not reach a decision",
            "quality_gate": "the automatic checks", "fixed_rules": "the automatic checks",
            "canary_checks": "the release checks"}

PIPELINES = {"classic": ("Classic", "Classic pipeline: fixed rules decide"),
             "agentic": ("Agentic", "Agentic pipeline: AI agents decide, within the automatic checks")}

# When the recorded decision is not the agent's own (decision.decided_by), in words.
OVERRIDES = {"quality_gate": "The automatic checks stopped the run anyway: an agent can never pass a failed check.",
             "agent_guard": "The safety guard stopped the run: the agent reached no decision.",
             "canary_checks": "The release checks rolled the new version back anyway: an agent can never promote "
                              "after a failed check."}

# An agent's own decision (outputs.agent.decision), in words.
AGENT_DECISIONS = {"proceed": "go on", "escalate": "go on, with concerns for the approver", "stop": "stop",
                   "request_approval": "ask for approval", "promote": "promote", "rollback": "roll back"}

# Rule -> (plain name, what it measures). Rules not listed are shown by their id.
RULES = {
    "required_schema": ("Expected columns", "The file has exactly the columns the model needs."),
    "max_missing_ratio": ("Missing values", "Share of empty cells in the worst column."),
    "max_duplicate_ratio": ("Repeated rows", "Share of rows that repeat an earlier row."),
    "label_distribution": ("Share of defaults", "Share of clients who defaulted, against the reference data."),
    "group_distribution": ("Mix of men and women", "Largest change in the share of men or women, against the reference data."),
    "min_roc_auc": ("Prediction quality", "How well the model ranks risky clients above safe ones on a fixed "
                    "test set of 6,000 clients (ROC AUC: 0.5 is guessing, 1 is perfect)."),
    "max_auc_regression": ("Not worse than production", "Prediction quality compared with the model in production."),
    "max_fairness_gap": ("Fair to men and women", "Gap between men and women in how often the model is wrong "
                         "(equalized odds difference: 0 is equal)."),
    "target_drift": ("Stable default rate", "How far the share of defaults in the new data moved from the "
                     "reference (0 is no change)."),
    "max_robustness_drop": ("Robust to noisy data", "Largest drop in prediction quality when the test data is "
                            "slightly disturbed."),
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def when(iso: str) -> str:
    """'30 Oct 2026, 00:55 UTC' (records are in UTC)."""
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%d %b %Y, %H:%M UTC")


def seconds(s: float | None) -> str:
    if s is None:
        return ""
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.1f} min"


def pipeline_label(document: dict, long: bool = False) -> str:
    """The pipeline that produced a run record or a deployment report ("" if none)."""
    labels = PIPELINES.get(document.get("pipeline") or "")
    return (labels[1] if long else labels[0]) if labels else ""


def decider(decided_by: str) -> str:
    if decided_by.startswith("operator:"):
        return f"an operator ({decided_by.removeprefix('operator:')})"
    return DECIDERS.get(decided_by, decided_by)


def started_by(trigger: dict) -> str:
    how = {"ci": "GitHub Actions", "manual": "By hand"}.get(trigger.get("via"), trigger.get("via", "?"))
    return f"{how} · {trigger.get('by', '?')}"


def run_status(record: dict, decision: dict | None, production: dict | None, serving: dict | None) -> str:
    outcome = record["outcome"]["status"]
    if outcome != "awaiting_approval":
        return "failed" if outcome == "failed" else "stopped"
    if decision is None:
        return "decide"
    if decision["decision"] != "approve":
        return "rejected"
    run_id = record["run_id"]
    if production and production["run_id"] == run_id:
        return "serving" if serving and serving.get("model_run_id") == run_id else "release"
    return "approved"


def status_label(key: str) -> str:
    icon, label = STATUS[key]
    return f"{icon} {label}"


def ran(record: dict, stage: str) -> list[dict]:
    """Rules of one stage's gate that ran (switched-off rules are not shown)."""
    results = (record["gate"].get("results") or {}).get(stage) or {}
    return [r for r in results.get("rules", []) if r["status"] != "skipped"]


def rule_name(rule: str) -> str:
    return RULES.get(rule, (rule, ""))[0]


def measured_and_limit(rule: dict) -> tuple[str, str]:
    """The measured value and the limit, in words."""
    name, value, limit = rule["rule"], rule["value"], rule["threshold"]
    if value is None or limit is None:
        return (str(value), str(limit))
    if name == "required_schema":
        return (f"{int(value)} column differences", "none allowed")
    if name in ("max_missing_ratio", "max_duplicate_ratio"):
        return (pct(value), f"at most {pct(limit)}")
    if name == "label_distribution":
        return (f"{pct(value)} defaulted", f"within {100 * limit:.0f} points of the reference")
    if name == "group_distribution":
        return (f"changed by {100 * value:.1f} points", f"at most {100 * limit:.0f} points")
    if name == "min_roc_auc":
        return (f"{value:.3f}", f"at least {limit:.2f}")
    if name == "max_auc_regression":  # value: production minus candidate
        change = "better" if value <= 0 else "worse"
        return (f"{abs(value):.3f} {change} than production", f"at most {limit:.2f} worse")
    if name in ("max_fairness_gap", "target_drift"):
        return (f"{value:.3f}", f"at most {limit:.2f}")
    if name == "max_robustness_drop":
        return (f"drops by {value:.4f}", f"at most {limit:.2f}")
    return (f"{value:.4g}" if isinstance(value, float) else str(value), str(limit))


def check_rows(record: dict, stage: str) -> list[dict]:
    """One row per rule that ran in this stage, for the checks table."""
    rows = []
    for rule in ran(record, stage):
        measured, limit = measured_and_limit(rule)
        rows.append({"": "✅" if rule["status"] == "pass" else "❌", "Check": rule_name(rule["rule"]),
                     "Result": measured, "Limit": limit, "What it measures": RULES.get(rule["rule"], ("", ""))[1]})
    return rows


def failed_checks(record: dict) -> list[str]:
    stage = record["outcome"]["stage"]
    return [rule_name(r["rule"]) for r in ran(record, stage) if r["status"] == "fail"]


def concerns(record: dict) -> list[dict]:
    """The concerns the agents raised for the approver, in order: who, at which step, what."""
    return [{"by": DECIDERS.get(c["raised_by"], c["raised_by"]), "stage": STAGES.get(c["stage"], c["stage"]),
             "concern": c["concern"]} for c in record.get("concerns", [])]


def counted(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n != 1 else ''}"


def approval_summary(record: dict) -> str | None:
    """The plain-language summary the QA agent wrote for the approver, if any."""
    qa = next((s for s in record["stages"] if s["stage"] == "qa"), None)
    return (((qa or {}).get("outputs") or {}).get("agent") or {}).get("approval_summary")


def stopped_by(record: dict) -> str:
    decisions = record.get("decisions") or []
    return decider(decisions[-1]["decided_by"]) if decisions else "a rule"


def agent_decisions(record: dict) -> list[dict]:
    """Each agent's own decision and rationale, stage by stage, and what was recorded when the
    automatic checks or the safety guard overrode it (agentic runs only)."""
    recorded = {d["stage"]: d for d in record.get("decisions") or []}
    out = []
    for stage in record["stages"]:
        agent = (stage.get("outputs") or {}).get("agent")
        if not agent:
            continue
        decided_by = (recorded.get(stage["stage"]) or {}).get("decided_by")
        out.append({"stage": STAGES.get(stage["stage"], stage["stage"]),
                    "agent": DECIDERS.get(f"{agent['agent']}_agent", agent["agent"]),
                    "decision": AGENT_DECISIONS.get(agent.get("decision"), agent.get("decision"))
                    if agent.get("decision") else "no decision",
                    "rationale": agent.get("rationale") or agent.get("error") or "",
                    "override": OVERRIDES.get(decided_by)})
    return out


def short_reason(record: dict) -> str:
    """One line for the run list."""
    outcome = record["outcome"]
    raised = len(record.get("concerns", []))
    if outcome["status"] == "awaiting_approval":
        count = sum(len(ran(record, s)) for s in ("data", "qa"))
        return f"All {count} checks passed" + (f" · ⚠️ {counted(raised, 'concern')}" if raised else "")
    if outcome["status"] == "stopped":
        failed = failed_checks(record)
        return ", ".join(failed) if failed else f"Stopped by {stopped_by(record)}"
    return f"Technical error during {STAGES.get(outcome['stage'], outcome['stage']).lower()}"


def summary(record: dict, status: str, decision: dict | None) -> str:
    """A short paragraph saying what happened and what is expected of the viewer."""
    outcome = record["outcome"]
    if outcome["status"] == "stopped":
        stage = STAGES.get(outcome["stage"], outcome["stage"]).lower()
        failed = failed_checks(record)
        if failed:
            what = " and ".join(f"**{f.lower()}**" for f in failed) + " outside the allowed limit"
        else:  # an agent stopped it, every check that ran having passed
            what = f"stopped by {stopped_by(record)}, although no automatic check failed"
        return (f"The pipeline stopped at the {stage}: {what}. "
                "No model from this run can reach production, so there is nothing to decide.")
    if outcome["status"] == "failed":
        return ("The pipeline could not finish because of a technical error. "
                "No model from this run can reach production.")
    sentence = f"All {sum(len(ran(record, s)) for s in ('data', 'qa'))} automatic checks passed."
    rules = {r["rule"]: r for r in ran(record, "qa")}
    quality, regression = rules.get("min_roc_auc"), rules.get("max_auc_regression")
    if quality and regression and quality["value"] is not None and regression["value"] is not None:
        production = quality["value"] + regression["value"]  # regression: production minus candidate
        sentence += (f" Its prediction quality is {quality['value']:.3f}, against {production:.3f} for the "
                     "model in production.")
    raised = len(record.get("concerns", []))
    if raised:
        sentence += f" The agents raised {counted(raised, 'concern')}: read them before deciding."
    follow = {
        "decide": " A person must now approve or reject it.",
        "release": " It was approved; it reaches clients when the Release workflow runs.",
        "serving": " It was approved and is the model clients get today.",
        "approved": " It was approved, and a later approved model has replaced it.",
        "rejected": " It was rejected, so it will never be deployed.",
    }
    return sentence + follow.get(status, "")


def steps(record: dict, status: str) -> list[tuple[str, str, str]]:
    """(label, icon, time) for each stage of the run, then the human decision and release."""
    icons = {"completed": "✅", "failed": "❌"}
    out = []
    stopped_at = record["outcome"]["stage"] if record["outcome"]["status"] == "stopped" else None
    for stage in record["stages"]:
        if stage["stage"] == "record_gate_decision":
            continue  # bookkeeping of the model checks, not a step a viewer needs
        icon = "🛑" if stage["stage"] == stopped_at else icons.get(stage["status"], "⚪")
        out.append((STAGES.get(stage["stage"], stage["stage"]), icon, seconds(stage["duration_s"])))
    if record["outcome"]["status"] == "awaiting_approval":
        human = {"decide": "⏳", "rejected": "🚫"}.get(status, "✅")
        out.append(("Human decision", human, ""))
        out.append(("Release", {"serving": "✅", "release": "⏳"}.get(status, "⚪"), ""))
    return out


# --- releases ---------------------------------------------------------------------------------

RELEASE = {
    ("deploy", "promoted"): ("✅", "New version live", "passed every check and now gets all traffic"),
    ("deploy", "rolled_back"): ("↩️", "Rolled back automatically", "failed a check; clients kept the previous version"),
    ("deploy", "unchanged"): ("➖", "Nothing to do", "this exact version was already live"),
    ("deploy", "refused"): ("⛔", "Refused", "the model has no recorded human approval"),
    ("deploy", "failed"): ("❌", "Failed", "technical error; clients kept the previous version"),
    ("rollback", "rolled_back"): ("↩️", "Rolled back by an operator", "returned to the previous version"),
    ("rollback", "unchanged"): ("➖", "Nothing to roll back", "no previous version to return to"),
    ("rollback", "refused"): ("⛔", "Rollback refused", ""),
    ("rollback", "failed"): ("❌", "Rollback failed", "technical error"),
}


def release_label(report: dict) -> str:
    icon, label, _ = RELEASE.get((report["kind"], report["outcome"]["status"]),
                                 ("•", report["outcome"]["status"], ""))
    return f"{icon} {label}"


def release_meaning(report: dict) -> str:
    return RELEASE.get((report["kind"], report["outcome"]["status"]), ("", "", ""))[2]


def release_decision(report: dict) -> dict | None:
    """Who decided the release and what (None if it ended before a decision)."""
    decision = report.get("decision")
    if not decision:
        return None
    return {"by": decider(decision["decided_by"]), "decision": AGENT_DECISIONS.get(decision["decision"],
                                                                                   decision["decision"])}


def release_agent(report: dict) -> dict | None:
    """The release agent's own decision, rationale, concerns and release summary (agentic
    releases only)."""
    decision = report.get("decision") or {}
    agent = decision.get("agent")
    if not agent:
        return None
    return {"decision": AGENT_DECISIONS.get(agent.get("decision"), agent.get("decision")) if agent.get("decision")
            else "no decision", "rationale": agent.get("rationale") or agent.get("error") or "",
            "override": OVERRIDES.get(decision["decided_by"]) if decision["decided_by"] != "agent_guard" else
            "The safety guard rolled the new version back: the agent reached no decision.",
            "concerns": [c["concern"] for c in decision.get("concerns", [])],
            "summary": agent.get("release_summary")}


def release_rows(reports: list[dict]) -> list[dict]:
    rows = []
    for r in reports:
        model = (r.get("target") or {}).get("run_id") or (r.get("requested") or {}).get("target") or ""
        fault = (r.get("image") or {}).get("fault")
        decision = release_decision(r)
        rows.append({"When": when(r["started_at"]), "Result": release_label(r),
                     "Model": model + (f" (deliberately broken image: {fault})" if fault else ""),
                     "Pipeline": pipeline_label(r), "Decided by": decision["by"] if decision else "",
                     "Started by": started_by(r.get("requested", {}))})
    return rows
