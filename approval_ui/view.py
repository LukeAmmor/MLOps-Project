"""Plain-language views of what the pipeline records, for the interface (no Streamlit here, so
every sentence is unit-tested): step names, progress, readable parameters, fact tables and
each recorded decision told as a short story. Also the colored step bar and result cards, as
HTML built from inline styles that read on a light and on a dark page; every value is escaped."""
import html
import json

from tools.mailbox import STEPS

TITLES = {"ingest": "Ingest", "cleaning": "Cleaning plan", "split": "Split", "model": "Model choice",
          "train": "Train and evaluate", "gate": "Quality gate", "registry": "Registry", "release": "Release", "promote": "Promotion"}
QUESTIONS = {
    "ingest": "Which column is the target, which task is it, and which columns should be retyped or left out?",
    "cleaning": "Which rows to remove before the split, and which transforms the model learns from the training rows?",
    "split": "How many rows to keep apart for the final evaluation?",
    "model": "Which model to train, with which settings?",
    "train": "Train the chosen model and its baseline, and evaluate both on the test rows?",
    "gate": "The quality gate's verdict: approve registering this model?",
    "registry": "Store the model in the registry as a candidate?",
    "release": "Deploy this model and check it?",
    "promote": "Every check passed: promote it to all of its endpoint's traffic?",
}
WORKING = {
    "ingest": "Reading the file and profiling its columns; the agent then reads the profile.",
    "cleaning": "Applying the row operations; the agent then looks at the split.",
    "split": "Splitting the rows into training and test sets; the agent then compares the models.",
    "model": "Saving your choice; the agent then prepares the training step.",
    "train": "Training the model and its baseline, scoring both on the test rows and logging them to MLflow. "
             "This is usually the longest step.",
    "gate": "Recording the gate's result; the agent then prepares the registry step.",
    "registry": "Storing the model and its metadata in the registry; the serving image is then built.",
    "release": "Deploying one pod on Kubernetes and checking it (health, smoke predictions, traffic). "
               "This takes a minute or two.",
    "promote": "Applying your decision on Kubernetes and checking the result.",
}
STATUS_ICONS = {"paused": "⏸️", "running": "⏳", "starting": "🕓", "finished": "✅", "stopped": "⏹️", "failed": "❌"}
FOLLOWED = {
    "yes": "followed the agent (its option 1)",
    "edited": "edited the agent's top option",
    "no": "chose differently from the agent",
    "no_recommendation": "decided without an agent recommendation",
    "custom": "asked for something no catalog option does (logged, not executed)",
}
def title(step: str | None) -> str:
    return TITLES.get(step, step or "")


def question(step: str, facts: dict | None) -> str:
    """The question a step asks: the fixed one, or the step's own when it depends on the run (the
    release steps say whether this is a canary beside a model or a new endpoint for a family)."""
    return (facts or {}).get("question") or QUESTIONS.get(step, "")


def step_number(step: str | None) -> int | None:
    return STEPS.index(step) + 1 if step in STEPS else None


def progress(status: dict) -> list[tuple[str, str]]:
    """[(state, step title)] for the steps, state one of done, current, todo, failed."""
    done, step, code = status.get("done", 0), status.get("step"), status.get("code")
    out = []
    for i, name in enumerate(STEPS):
        if i < done:
            state = "done"
        elif name == step and code in ("paused", "running"):
            state = "current"
        elif name == step and code == "failed":
            state = "failed"
        else:
            state = "todo"
        out.append((state, TITLES[name]))
    return out


STEP_MARKS = {"done": "●", "current": "◉", "failed": "✖", "todo": "○"}   # the state is not told by color alone
STEP_STYLES = {"done": "background:#0F766E;color:#FFFFFF;",
               "current": "background:#F59E0B;color:#1F2937;font-weight:700;",
               "failed": "background:#DC2626;color:#FFFFFF;font-weight:700;",
               "todo": "border:1px solid currentColor;opacity:.6;"}
TONES = {"good": ("#059669", "rgba(5,150,105,.14)"), "bad": ("#DC2626", "rgba(220,38,38,.14)"),
         "warn": ("#D97706", "rgba(217,119,6,.16)"), "info": ("#0D9488", "rgba(13,148,136,.14)")}


def progress_html(status: dict) -> str:
    """The step bar: one colored pill per step, wrapping on a narrow page."""
    pills = "".join(f'<span title="{state}" style="padding:2px 10px;border-radius:999px;font-size:.85rem;white-space:nowrap;'
                    f'{STEP_STYLES[state]}">{STEP_MARKS[state]} {html.escape(name)}</span>' for state, name in progress(status))
    return f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px">{pills}</div>'


def cards_html(cards: list[dict]) -> str:
    """Result cards: {"label", "value", "tone" (good, bad, warn, info), "note" (optional)}."""
    blocks = []
    for card in cards:
        border, tint = TONES[card["tone"]]
        note = f'<div style="font-size:.8rem;opacity:.8;margin-top:2px">{html.escape(str(card["note"]))}</div>' if card.get("note") else ""
        blocks.append(f'<div style="flex:1 1 170px;min-width:0;padding:10px 12px;border-left:4px solid {border};border-radius:6px;'
                      f'background:{tint};overflow-wrap:anywhere"><div style="font-size:.8rem;opacity:.8">'
                      f'{html.escape(str(card["label"]))}</div><div style="font-size:1.05rem;font-weight:700">'
                      f'{html.escape(str(card["value"]))}</div>{note}</div>')
    return f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin:4px 0 12px">{"".join(blocks)}</div>'


def status_line(status: dict) -> str:
    return f"{STATUS_ICONS.get(status.get('code'), '')} {status.get('text', '')}".strip()


# --- parameters ------------------------------------------------------------------------------

def _value(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "none"
    if isinstance(value, dict) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                 for v in value.values()):
        return ", ".join(f"{k}: {v}" for k, v in value.items())   # counts per class
    if isinstance(value, dict):
        return ", ".join(f"{k} → {v}" for k, v in value.items()) if value else "none"
    return str(value)


STRATEGY_WORDS = {"mean": "mean", "median": "median", "most_frequent": "most frequent value",
                  "constant": "constant"}
TOOL_WORDS = {
    "drop_duplicates": lambda p: "drop duplicate rows",
    "drop_missing_target": lambda p: f"drop rows without a target ({p.get('target')})",
    "impute": lambda p: f"fill missing values of {_value(p.get('columns'))} with the "
                        f"{STRATEGY_WORDS.get(p.get('strategy', 'median'), p.get('strategy'))}"
                        + (f" ({p['fill_value']})" if p.get("fill_value") is not None else ""),
    "clip_outliers": lambda p: f"clip outliers of {_value(p.get('columns'))} ({p.get('method', 'iqr')}"
                               + (f", factor {p['factor']}" if p.get("factor") is not None else "") + ")",
    "encode": lambda p: f"encode {_value(p.get('columns'))} ({p.get('method', 'onehot')})",
    "scale": lambda p: f"leave {_value(p.get('columns'))} unscaled" if p.get("method") == "none" else
                       f"scale {_value(p.get('columns'))} ({p.get('method', 'standard')})",
    "drop_columns": lambda p: f"drop columns {_value(p.get('columns'))}",
}


def plan_lines(params: dict) -> list[str]:
    """A cleaning plan as numbered sentences, row operations first."""
    lines = []
    for section, label in (("row_operations", "before the split, on all rows"),
                           ("transforms", "learned from the training rows")):
        for item in params.get(section) or []:
            words = TOOL_WORDS.get(item.get("tool"), lambda p, t=item.get("tool"): f"{t} {json.dumps(p)}")
            lines.append(f"{words(item.get('params') or {})} — {label}")
    return lines or ["no row operations and no transforms"]


def params_lines(option: str, params: dict | None) -> list[str]:
    """An option's parameters in words, one line each."""
    params = params or {}
    if option == "cleaning_plan":
        return plan_lines(params)
    shown = {k: v for k, v in params.items() if v not in (None, [], {})}   # defaults left out
    return [f"{k}: {_value(v)}" for k, v in shown.items()] or ["no parameters (the catalog's defaults)"]


def flag_text(flag: dict) -> str:
    return f"{flag['number']} ({flag['where']}): {flag.get('message', 'not found in the facts, please verify')}"


def leakage_flag_for(flags: list[dict] | None, rank: int) -> dict | None:
    """The consistency flag (agents/consistency.py) of the option shown at this rank, if any."""
    return next((f for f in flags or [] if f.get("rank") == rank), None)


# --- facts -----------------------------------------------------------------------------------

def _pct(x) -> str:
    return "" if x is None else f"{x:.1%}"


TABLES = {"columns", "issues", "target_candidates", "rows_by_test_size", "rules", "missing_by_kind",
          "impute_strategies_by_kind", "report",   # shown as their own tables (report: a storage reference)
          "placement", "question",                 # in the question at the top of the step
          "checks"}                                # shown as result cards
NESTED = {"dataset", "target", "facts"}             # flattened into the key facts
LABELS = {
    "dataset.name": "file", "dataset.sha256": "file SHA-256", "dataset.rows": "rows", "dataset.columns": "columns",
    "dataset.duplicate_rows": "duplicate rows", "dataset.missing_share": "missing cells", "dataset.kinds": "column kinds",
    "target.column": "target column", "target.task_type": "task", "target.missing": "rows without a target",
    "target.class_counts": "classes", "target.distribution": "target values", "target.leakage": "suspected leakage",
    "duplicate_rows": "duplicate rows", "id_columns_dropped_automatically": "identifier columns left out automatically",
    "dropped_at_ingest": "columns left out at ingest", "columns_not_listed": "columns not listed",
    "rows": "rows", "task_type": "task", "seed": "seed", "stratified": "stratified split", "class_counts": "classes",
    "train_rows": "training rows", "test_rows": "test rows", "features": "features after the cleaning plan",
    "features_with_missing_values_left": "features still with missing values", "minority_share": "smallest class",
    "imbalance_ratio": "imbalance (largest : smallest class)", "model": "model", "transforms": "transforms in the model",
    "baseline": "baseline", "sensitive": "sensitive attribute", "metrics": "metrics computed",
    "passed": "gate verdict", "gate": "gate file", "facts.metric": "main metric", "facts.model_score": "model score",
    "facts.baseline_score": "baseline score", "facts.baseline_model": "baseline", "facts.rows_after_cleaning":
    "rows after cleaning", "facts.missing_cells": "missing cells left", "facts.missing_rate": "missing rate left",
    "facts.target_column_present": "target present", "facts.features": "features", "facts.task_type": "task",
    "mlflow_run": "MLflow run", "model_sha256": "model file SHA-256",
    "prediction_sha256": "prediction fingerprint (SHA-256 of the outputs on the smoke sample)", "gate_passed": "gate passed",
    "candidate": "candidate in the registry", "production": "production model",
    "production_family": "family in production with these fields", "production_model": "its production model",
    "production_accepts_empty": "fields it accepts empty",
    "new_family_if_chosen": "models that would start a new family (fields they refuse empty)",
}
PERCENT_KEYS = {"missing_rate", "missing_share", "duplicate_share", "minority_share"}


def _label(key: str, parent: str | None = None) -> str:
    return LABELS.get(f"{parent}.{key}" if parent else key) or LABELS.get(key) or key.replace("_", " ")


def _fmt(key: str, value) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if key in PERCENT_KEYS and isinstance(value, (int, float)):
        return _pct(value)
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value[:12] + "…"
    if isinstance(value, dict) and "tool" in value:
        return f"{value['tool']} ({', '.join(f'{k} {v}' for k, v in (value.get('params') or {}).items()) or 'defaults'})"
    if isinstance(value, dict) and {"path", "sha256"} <= set(value):
        return f"{value['path']} (SHA-256 {value['sha256'][:12]}…)"
    if isinstance(value, dict) and value and all(isinstance(v, int) and not isinstance(v, bool) for v in value.values()):
        return ", ".join(f"{k}: {v}" for k, v in sorted(value.items(), key=lambda kv: -kv[1]))   # counts, largest first
    if isinstance(value, list) and value and all(isinstance(v, dict) and {"value", "count"} <= set(v) for v in value):
        return ", ".join(f"{v['value']}: {v['count']}" + (f" ({v['share']:.1%})" if v.get("share") is not None else "")
                         for v in value)
    return _value(value)


def _rank(name: str) -> int:
    """Where a fact goes in the table: the order of LABELS (the published state's keys are sorted)."""
    order = list(LABELS)
    return order.index(name) if name in order else len(order)


def key_facts(facts: dict) -> list[dict]:
    """The step's facts that are single values, in words: one row each, in a reading order."""
    rows = []
    for key, value in facts.items():
        if key in TABLES or (key == "columns_not_listed" and not value):
            continue
        if key in NESTED and isinstance(value, dict):
            rows += [(_rank(f"{key}.{k}"), {"fact": _label(k, key), "value": _fmt(k, v)}) for k, v in value.items()
                     if v is not None and not (k in TABLES and isinstance(v, (list, dict)))]
        elif key == "passed":
            rows.append((_rank(key), {"fact": _label(key), "value": "passed" if value else "FAILED"}))
        else:
            rows.append((_rank(key), {"fact": _label(key), "value": _fmt(key, value)}))
    return [row for _, row in sorted(rows, key=lambda r: r[0])]


def column_rows(facts: dict) -> list[dict]:
    """The column table of the ingest and cleaning facts."""
    rows = []
    for c in facts.get("columns") or []:
        flags = list(c.get("flags") or [])
        row = {"column": c["name"], "kind": c.get("kind")}
        if "missing_rate" in c:
            row["missing"] = _pct(c["missing_rate"])
        elif "missing" in c:
            row["missing"] = c["missing"]
        if "unique" in c:
            row["distinct"] = c["unique"]
        row["code-like"] = "yes" if "code_like" in flags else ""
        if "code" in c:
            row["numeric code (may be encoded)"] = "yes" if c["code"] else ""
        row["warnings"] = ", ".join(f.replace("_", " ") for f in flags if f != "code_like")
        rows.append(row)
    return rows


def candidate_rows(facts: dict) -> list[dict]:
    """The profiler's target candidates, best first (ingest)."""
    return [{"column": c["column"], "task": c.get("task_type"), "score": c.get("score"),
             "signals": ", ".join(c.get("signals") or [])} for c in facts.get("target_candidates") or []]


def missing_rows(facts: dict) -> list[dict]:
    """Columns with missing values by kind, with the fill strategies the catalog allows (cleaning)."""
    allowed = facts.get("impute_strategies_by_kind") or {}
    return [{"kind": kind, "column": c["name"], "missing": c["missing"], "missing %": _pct(c.get("missing_rate")),
             "fill strategies allowed": ", ".join(allowed.get(kind) or [])}
            for kind, columns in (facts.get("missing_by_kind") or {}).items() for c in columns]


def metric_rows(facts: dict) -> list[dict]:
    """Test metrics of the model (and its baseline when given), metric by metric."""
    model = facts.get("metrics")
    if not isinstance(model, dict):
        return []
    baseline = facts.get("baseline") if isinstance(facts.get("baseline"), dict) else None
    return [{"metric": k, "model": v} | ({"baseline": baseline.get(k)} if baseline else {}) for k, v in model.items()]


def metric_cards(facts: dict) -> list[dict]:
    """One card per test metric, with the baseline's score when there is one."""
    return [{"label": row["metric"], "value": row["model"], "tone": "info",
             "note": f"baseline {row['baseline']}" if row.get("baseline") is not None else None} for row in metric_rows(facts)]


def check_cards(facts: dict) -> list[dict]:
    """One card per release check, passed or failed, with what it found."""
    return [{"label": check["check"].replace("_", " "), "value": "passed" if check["passed"] else "FAILED",
             "tone": "good" if check["passed"] else "bad", "note": check["summary"]} for check in facts.get("checks") or []]


def result_card(record: dict) -> dict:
    """What a recorded step did."""
    status = (record.get("result") or {}).get("status")
    tone = "good" if status == "completed" else "warn" if status == "stopped" else "bad"
    return {"label": "Result", "value": "; ".join(result_lines(record)), "tone": tone}


def rule_rows(facts: dict) -> list[dict]:
    """The quality gate's rules, as checked."""
    out = []
    for r in facts.get("rules") or []:
        verdict = "off" if not r.get("enabled") else (
            "not applicable" if r.get("passed") is None else ("passed" if r["passed"] else "FAILED"))
        out.append({"rule": r["rule"].replace("_", " "), "verdict": verdict, "value": r.get("value"),
                    "limit": r.get("limit"), "detail": r.get("detail")})
    return out


def split_rows(facts: dict) -> list[dict]:
    return [{"test share": r["test_size"], "training rows": r["train_rows"], "test rows": r["test_rows"],
             "test rows per class": _value(r.get("test_class_counts"))} for r in facts.get("rows_by_test_size") or []]


# --- the story of a run ------------------------------------------------------------------------

def agent_sentence(record: dict) -> str:
    rec = record["recommendation"]
    if rec["source"] == "fail_safe":
        return f"The agent gave no recommendation ({rec['fallback_reason']}); the full catalog was shown unranked."
    if rec["mode"] == "explain":
        return "The agent explained the facts; the options were to go on or stop."
    count = len(rec["ranked"])
    retry = " after one retry (its first options were all refused)" if rec.get("retry") else ""
    return f"The agent proposed {count} option{'s' if count != 1 else ''}{retry}."


def _followed(followed: str | None, rank: int | None) -> str:
    words = FOLLOWED.get(followed, followed or "")
    return words + (f" (its option {rank})" if followed == "no" and rank else "")


def choice_sentence(record: dict) -> str:
    decision, rec = record["decision"], record.get("recommendation") or {}
    who = decision.get("by") or "someone"
    sentence = f"{who} chose “{decision['option'].replace('_', ' ')}”"
    followed = record.get("followed_agent")
    if followed == "no_recommendation" and rec.get("mode") == "explain" and rec.get("source") == "agent":
        return sentence + ": confirmed after the agent's explanation (nothing to rank)."
    if followed:
        sentence += ": " + _followed(followed, record.get("chosen_rank"))
    first = record.get("first_ranking") or {}
    if record.get("ranking_source") == "chat":
        sentence += ", as re-ranked in the chat"
        if first.get("followed_agent") != followed:
            sentence += "; in the agent's first ranking, before the chat: " + \
                _followed(first.get("followed_agent"), first.get("chosen_rank"))
    return sentence + "."


def retyped_words(retyped) -> str:
    """{column: {"from", "to"}} as "EDUCATION, SEX → categorical", grouped by the new kind."""
    if not retyped:
        return "none"
    groups = {}
    for column, change in retyped.items():
        kind = change.get("to") if isinstance(change, dict) else change
        groups.setdefault(kind, []).append(column)
    return "; ".join(f"{', '.join(columns)} → {kind}" for kind, columns in groups.items())


def result_lines(record: dict) -> list[str]:
    summary = (record.get("result") or {}).get("summary") or {}
    step = record["step"]
    if step == "ingest":
        return [f"target {summary.get('target')} ({summary.get('task_type')})",
                f"retyped: {retyped_words(summary.get('retyped'))}", f"left out: {_value(summary.get('dropped'))}"]
    if step == "cleaning":
        removed = ", ".join(f"{r['tool']} removed {r['rows_removed']}" for r in summary.get("row_operations") or [])
        return [f"{summary.get('rows_after')} rows after the row operations" + (f" ({removed})" if removed else ""),
                f"{summary.get('transforms')} transforms inside the model, {summary.get('features')} features"]
    if step == "split":
        return [f"{summary.get('train_rows')} training rows, {summary.get('test_rows')} test rows"
                + (" (stratified)" if summary.get("stratified") else "")]
    if step == "model":
        return [f"{summary.get('model')} {json.dumps(summary.get('params') or {})}"]
    if step == "train":
        metrics, baseline = summary.get("metrics") or {}, summary.get("baseline") or {}
        return [f"{k}: {v} (baseline {baseline.get(k)})" for k, v in metrics.items()]
    if step == "gate":
        return ["registration approved" if summary.get("approved") else "not approved"]
    if step == "registry":
        return [f"candidate stored: {summary.get('candidate')}"]
    outcome = summary.get("outcome")
    return [f"run {outcome}"] if outcome else [json.dumps(summary)[:200]]
