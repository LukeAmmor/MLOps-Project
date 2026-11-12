"""Plain-language views of what the pipeline records, for the interface (no Streamlit here, so
every sentence is unit-tested): step names, progress, readable parameters, fact tables and
each recorded decision told as a short story. Also the step bar (Streamlit badges: a mark
and a color per state, never color alone), the data behind the charts, and the result cards, as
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


STEP_BADGES = {"done": ("green", ":material/check_circle:"), "current": ("orange", ":material/play_circle:"),
               "failed": ("red", ":material/cancel:"), "todo": ("gray", ":material/radio_button_unchecked:")}


def step_badges(status: dict) -> list[dict]:
    """The step bar as Streamlit badges: {"label", "color", "icon", "state"}, numbered, the done
    steps checked and the current one highlighted (a mark and a color, never color alone)."""
    out = []
    for i, (state, name) in enumerate(progress(status), 1):
        color, icon = STEP_BADGES[state]
        label = f"{i} {name}" + (" · now" if state == "current" else "")
        out.append({"label": label, "color": color, "icon": icon, "state": state})
    return out
TONES = {"good": ("#059669", "rgba(5,150,105,.14)"), "bad": ("#DC2626", "rgba(220,38,38,.14)"),
         "warn": ("#D97706", "rgba(217,119,6,.16)"), "info": ("#0D9488", "rgba(13,148,136,.14)")}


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


def last_approver(index: dict) -> str:
    """The approver of the latest run that is not a test run, to pre-fill the start form, so the
    same person is written the same way from run to run. Test runs are left out: some are signed by
    scripts ("Claude Code (live test)"). Empty when there is no such run."""
    real = [r for r in index.get("runs") or [] if not r.get("is_test") and (r.get("by") or "").strip()]
    return max(real, key=lambda r: r["run_id"])["by"].strip() if real else ""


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
        if key in TABLES or (key == "columns_not_listed" and not value) or (key == "metrics" and isinstance(value, dict)):
            continue   # metrics as a mapping: shown as metric cards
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
    retry = ""
    if rec.get("retry"):
        retry = (" after one retry (its first options were all refused)" if rec["retry"]["dropped"]
                 else " after one retry (its first answer could not be read)")
    if rec["mode"] == "explain":
        return f"The agent explained the facts{retry}; the options were to go on or stop."
    count = len(rec["ranked"])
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
    if (record.get("result") or {}).get("status") == "stopped" and summary.get("reason"):
        return [f"run stopped: {summary['reason']}"]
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
    if step == "release" and isinstance(summary.get("checks"), list):
        passed = sum(1 for c in summary["checks"] if c.get("passed"))
        return [f"{passed} of {len(summary['checks'])} checks passed" + (f": {summary['canary']}" if summary.get("canary")
                                                                        else "")]
    if step == "promote" and summary.get("result"):
        return [f"{summary['result']}: {summary.get('reason') or ''}".rstrip(": ")]
    outcome = summary.get("outcome")
    return [f"run {outcome}"] if outcome else [json.dumps(summary)[:200]]


# --- option cards and the editor --------------------------------------------------------------

MODEL_WORDS = {"logistic_regression": "logistic regression", "random_forest": "random forest",
               "hist_gradient_boosting": "histogram gradient boosting", "ridge": "ridge regression",
               "random_forest_regressor": "random forest", "hist_gradient_boosting_regressor":
               "histogram gradient boosting"}
PLAN_WORDS = {"drop_duplicates": lambda p: "drop duplicates", "drop_missing_target": lambda p: "drop rows without target",
              "impute": lambda p: f"fill {_count(p)}", "clip_outliers": lambda p: f"clip {_count(p)}",
              "encode": lambda p: f"{'one-hot' if p.get('method', 'onehot') == 'onehot' else p.get('method')} "
                                  f"encode {_count(p)}",
              "scale": lambda p: None if p.get("method") == "none" else f"{p.get('method', 'standard')} scale {_count(p)}",
              "drop_columns": lambda p: f"drop {_names(p)}"}


def _n(items) -> str:
    return f"{len(items)} column{'s' if len(items) != 1 else ''}"


def _count(params: dict) -> str:
    n = len(params.get("columns") or [])
    return f"{n} column{'s' if n != 1 else ''}"


def _names(params: dict) -> str:
    columns = params.get("columns") or []
    return ", ".join(columns) if len(columns) <= 3 else f"{len(columns)} columns"


def _candidate_task(facts: dict, column: str | None) -> str | None:
    return next((c.get("task_type") for c in (facts or {}).get("target_candidates") or [] if c.get("column") == column),
                None)


def option_title(option: str, params: dict | None, facts: dict | None = None) -> str:
    """A card's title that says what the option does, so two options of one tool read apart:
    "Target: default payment next month (binary)" against "Target: PAY_6 (multiclass)"."""
    params, facts = params or {}, facts or {}
    if option == "choose_target":
        task = params.get("task_type") or _candidate_task(facts, params.get("target")) or "task detected"
        extra = ([f"retype {_n(params.get('kinds'))}"] if params.get("kinds") else []) + (
            [f"drop {_names({'columns': params['drop']})}"] if params.get("drop") else []) + (
            [f"sensitive {params['sensitive']}"] if params.get("sensitive") else [])
        return f"Target: {params.get('target')} ({task})" + "".join(f" · {e}" for e in extra)
    if option == "cleaning_plan":
        parts = [PLAN_WORDS.get(i.get("tool"), lambda p, t=i.get("tool"): t)(i.get("params") or {})
                 for section in ("row_operations", "transforms") for i in params.get(section) or []]
        parts = [p for p in parts if p]
        return "Plan: " + (" · ".join(parts) if parts else "no row operations and no transforms")
    if option == "split":
        size = params.get("test_size", 0.2)
        rows = next((r for r in facts.get("rows_by_test_size") or [] if abs(r["test_size"] - size) < 1e-9), None)
        return f"Test share {size:.0%}" + (f" · {rows['test_rows']:,} test rows, {rows['train_rows']:,} for training"
                                           if rows else "")
    if option in MODEL_WORDS:
        balanced = " · classes weighted equally" if params.get("class_weight") == "balanced" else ""
        return f"Model: {MODEL_WORDS[option]}{balanced}"
    if option == "stop_run":
        return "Stop the run"
    return option.replace("_", " ").capitalize()


def _same(a, b) -> bool:
    empty = (None, [], {}, "")
    return (a in empty and b in empty) or a == b


def param_changes(base_option: str, base: dict | None, option: str, params: dict | None) -> list[str]:
    """What the person changed against the option they started from, one line each:
    "sensitive: none → SEX", "kinds: SEX → categorical (removed)", "added: clip outliers of ...".
    Empty when nothing changed."""
    base, params = dict(base or {}), dict(params or {})
    if option != base_option:
        return [f"option: {base_option.replace('_', ' ')} → {option.replace('_', ' ')}"]
    if option == "cleaning_plan":
        before, after = plan_lines(base), plan_lines(params)
        return [f"removed: {line}" for line in before if line not in after] + \
               [f"added: {line}" for line in after if line not in before]
    lines = []
    for key in list(base) + [k for k in params if k not in base]:
        a, b = base.get(key), params.get(key)
        if _same(a, b):
            continue
        if isinstance(a, dict) or isinstance(b, dict):
            a, b = a or {}, b or {}
            for sub in list(a) + [k for k in b if k not in a]:
                if a.get(sub) != b.get(sub):
                    lines.append(f"{key}: {sub} → {b[sub]}" + (f" (was {a[sub]})" if sub in a else "")
                                 if sub in b else f"{key}: {sub} → {a[sub]} (removed)")
        elif isinstance(a, list) or isinstance(b, list):
            added, removed = [v for v in b or [] if v not in (a or [])], [v for v in a or [] if v not in (b or [])]
            lines.append(f"{key}: " + ", ".join([f"+ {v}" for v in added] + [f"− {v}" for v in removed]))
        else:
            lines.append(f"{key}: {_value(a)} → {_value(b)}")
    return lines


# --- facts as visuals ---------------------------------------------------------------------------

def overview_cards(facts: dict) -> list[dict]:
    """The headline numbers of a step's facts, as metric cards: {"label", "value", "help"}."""
    facts, cards = facts or {}, []
    dataset, target = facts.get("dataset") or {}, facts.get("target") or {}
    if dataset:
        cards += [{"label": "Rows", "value": f"{dataset.get('rows'):,}"},
                  {"label": "Columns", "value": dataset.get("columns")},
                  {"label": "Missing cells", "value": _pct(dataset.get("missing_share")) or "0.0%"},
                  {"label": "Duplicate rows", "value": dataset.get("duplicate_rows")}]
    if target.get("column"):
        cards += [{"label": "Task", "value": target.get("task_type"), "help": f"target {target['column']}"},
                  {"label": "Rows without a target", "value": target.get("missing", 0)}]
        if "duplicate_rows" in facts:
            cards.append({"label": "Duplicate rows", "value": facts["duplicate_rows"]})
        leaks = {f["column"] for f in target.get("leakage") or []}
        cards.append({"label": "Suspected leakage", "value": len(leaks), "help": ", ".join(sorted(leaks)) or None})
    if "rows" in facts and "rows_by_test_size" in facts:
        cards += [{"label": "Rows after cleaning", "value": f"{facts['rows']:,}"},
                  {"label": "Task", "value": facts.get("task_type")},
                  {"label": "Split", "value": "stratified" if facts.get("stratified") else "random",
                   "help": f"seed {facts.get('seed')}"}]
    if "train_rows" in facts and "features" in facts and "model" not in facts:
        cards += [{"label": "Training rows", "value": f"{facts['train_rows']:,}"},
                  {"label": "Test rows", "value": f"{facts['test_rows']:,}"},
                  {"label": "Features", "value": facts["features"]}]
        if facts.get("minority_share") is not None:
            cards.append({"label": "Smallest class", "value": _pct(facts["minority_share"]),
                          "help": f"imbalance {facts.get('imbalance_ratio')} : 1"})
    return cards


def missing_chart_rows(facts: dict) -> list[dict]:
    """{"column", "missing %"} for each column with missing values, most missing first."""
    rows = []
    for c in (facts or {}).get("columns") or []:
        rate = c.get("missing_rate")
        if rate is None and "missing" in c and (facts.get("dataset") or {}).get("rows"):
            rate = c["missing"] / facts["dataset"]["rows"]
        if rate is None:   # cleaning facts: the rates are in missing_by_kind
            rate = next((m.get("missing_rate") for cols in (facts.get("missing_by_kind") or {}).values() for m in cols
                         if m.get("name") == c["name"]), None)
        if rate:
            rows.append({"column": c["name"], "missing %": round(100 * rate, 2)})
    return sorted(rows, key=lambda r: -r["missing %"])


def class_chart_rows(facts: dict) -> list[dict]:
    """{"class", "rows"} of the target's classes (cleaning, split), or [] for a regression."""
    counts = ((facts or {}).get("target") or {}).get("class_counts") or (facts or {}).get("class_counts") or []
    return [{"class": str(c["value"]), "rows": c["count"]} for c in counts]


def target_distribution_cards(facts: dict) -> list[dict]:
    """A regression target's spread as metric cards: minimum, median, mean, maximum."""
    d = ((facts or {}).get("target") or {}).get("distribution") or {}
    return [{"label": label, "value": f"{d[key]:,.6g}"} for label, key in
            (("Minimum", "min"), ("Median", "median"), ("Mean", "mean"), ("Maximum", "max"))
            if isinstance(d.get(key), (int, float))]


KIND_COLORS = {"numeric": "blue", "categorical": "violet", "boolean": "green", "datetime": "orange", "text": "orange",
               "id": "gray", "constant": "gray"}
FLAG_BADGES = [  # (label, color, how to find the columns)
    ("suspected leakage", "red", lambda f: [x["column"] for x in (f.get("target") or {}).get("leakage") or []]),
    ("identifier", "gray", lambda f: [c["name"] for c in f.get("columns") or [] if c.get("kind") == "id"]),
    ("constant", "gray", lambda f: [c["name"] for c in f.get("columns") or [] if c.get("kind") == "constant"]),
    ("code-like", "violet", lambda f: [c["name"] for c in f.get("columns") or [] if "code_like" in (c.get("flags") or [])]),
    ("dates", "orange", lambda f: [c["name"] for c in f.get("columns") or [] if c.get("kind") == "datetime"]),
    ("mixed types", "orange", lambda f: [c["name"] for c in f.get("columns") or [] if "mixed_types" in (c.get("flags") or [])]),
    ("outliers", "orange", lambda f: [c["name"] for c in f.get("columns") or [] if "outliers" in (c.get("flags") or [])]),
    ("missing values", "blue", lambda f: [c["name"] for c in f.get("columns") or []
                                          if c.get("missing_rate") or c.get("missing")]),
]


def kind_counts(facts: dict) -> list[dict]:
    """{"kind", "count", "color"} of the columns listed, most common first."""
    counts = {}
    for c in (facts or {}).get("columns") or []:
        counts[c.get("kind")] = counts.get(c.get("kind"), 0) + 1
    return [{"kind": k, "count": n, "color": KIND_COLORS.get(k, "gray")} for k, n in sorted(counts.items(),
                                                                                         key=lambda kv: -kv[1])]


def flag_groups(facts: dict) -> list[dict]:
    """{"label", "color", "columns"} for each kind of flag that some column carries."""
    out = []
    for label, color, find in FLAG_BADGES:
        columns = list(dict.fromkeys(find(facts or {})))
        if columns:
            out.append({"label": label, "color": color, "columns": columns})
    return out


# --- results as visuals --------------------------------------------------------------------------

METRIC_WORDS = {"roc_auc": "ROC AUC", "roc_auc_macro": "ROC AUC (macro)", "f1_macro": "F1 (macro)",
                "balanced_accuracy": "Balanced accuracy", "rmse": "RMSE", "mae": "MAE", "r2": "R²"}
LOWER_IS_BETTER = {"rmse", "mae"}


def metric_comparison(metrics: dict | None, baseline: dict | None) -> list[dict]:
    """One card per test metric, the Dummy baseline beside the model: {"metric", "label", "model",
    "baseline", "delta" (model minus baseline, None without a baseline), "lower_is_better"}."""
    out, order = [], list(METRIC_WORDS)
    for name, value in sorted((metrics or {}).items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99):
        if name == "notes" or not isinstance(value, (int, float)):
            continue
        base = (baseline or {}).get(name)
        out.append({"metric": name, "label": METRIC_WORDS.get(name, name), "model": value, "baseline": base,
                    "delta": round(value - base, 6) if isinstance(base, (int, float)) else None,
                    "lower_is_better": name in LOWER_IS_BETTER})
    return out


def production_comparison(gate_facts: dict | None) -> tuple[list[dict], str] | None:
    """Block P: the new model beside the family's production model on this run's test rows, as
    (metric_comparison rows with production in the "baseline" place, title); None for a new family
    or when the production model could not score the rows (the rule's detail says why)."""
    production = (gate_facts or {}).get("production") or {}
    if not production.get("metrics"):
        return None
    rows = metric_comparison(gate_facts.get("model_metrics"), production["metrics"])
    title = (f"On the same {gate_facts.get('test_rows')} test rows: the new model against production model "
             f"{production['run_id']} (family {production['family']})")
    return rows, title


def robustness_rows(robustness: dict | None) -> list[dict]:
    """Block P: one row per perturbation measured at the train step: what was done, to how many
    fields, the main metric after it, and the change against the untouched test rows."""
    if not robustness:
        return []
    metric, lower = robustness["metric"], robustness["metric"] in LOWER_IS_BETTER
    rows = [{"test rows": "untouched", "fields": None, METRIC_WORDS.get(metric, metric): robustness["clean_score"],
             "change": None}]
    for kind, words in (("noise", "noise of {share_of_std} x the training spread"),
                        ("missing", "{share:.0%} of the cells blanked")):
        entry = robustness.get(kind)
        if not entry:
            continue
        drop = entry["drop"]
        change = None if drop is None else (f"{drop * 100:+.1f}%" if lower else f"{-drop:+.4g}")
        rows.append({"test rows": words.format(**entry), "fields": ", ".join(entry["columns"]),
                     METRIC_WORDS.get(metric, metric): entry["score"], "change": change})
    return rows


def drift_rows(drift: dict | None) -> list[dict]:
    """Block P: the target's distribution in this run's training rows and in the production model's,
    one row per class (shares, %) or one row with the means for a regression."""
    if not drift or drift.get("error"):
        return []
    if "current_shares" in drift:
        current, reference = drift["current_shares"], drift.get("reference_shares") or {}
        return [{"class": c, "this run %": round(100 * (current.get(c) or 0), 1),
                 "production %": round(100 * (reference.get(c) or 0), 1)}
                for c in sorted(set(current) | set(reference))]
    return [{"class": "(mean of the target)", "this run": drift.get("current_mean"),
             "production": drift.get("reference_mean")}]


def group_chart_rows(groups: dict | None) -> list[dict]:
    """{"group", "metric", "value", "rows"} per group with metrics (groups too small have none)."""
    rows = []
    for group, entry in (groups or {}).items():
        for name, value in entry.items():
            if name in ("rows", "notes") or not isinstance(value, (int, float)):
                continue
            rows.append({"group": f"{group} ({entry.get('rows')} rows)", "metric": METRIC_WORDS.get(name, name),
                         "value": value})
    return rows


def confusion_rows(confusion: dict | None) -> list[dict]:
    """The confusion matrix as a table: one row per true class, one column per predicted class,
    with the share of the true class predicted right."""
    if not confusion:
        return []
    labels, rows = confusion["labels"], []
    for label, counts in zip(labels, confusion["matrix"]):
        total = sum(counts)
        row = {"true class": label} | {f"predicted {p}": n for p, n in zip(labels, counts)}
        row["predicted right"] = _pct(counts[labels.index(label)] / total) if total else ""
        rows.append(row)
    return rows


def train_result(audit: list[dict]) -> dict | None:
    """The train step's recorded result (metrics, baseline, groups, confusion), or None."""
    return next(((r.get("result") or {}).get("summary") for r in audit or [] if r.get("step") == "train"), None)


# --- what the run is doing -----------------------------------------------------------------------

def working_lines(step: str | None, option: str | None, facts: dict | None) -> list[str]:
    """What the page says while the step's container applies a decision: what happens now, then
    what comes next (the containers do both in one go; nothing finer is known from outside)."""
    facts = facts or {}
    if option == "stop_run":
        return ["Stopping the run and recording why."]
    now = {
        "ingest": "Applying your choice of target and column kinds, then profiling the data again with the target.",
        "cleaning": "Applying the row operations to every row.",
        "split": "Splitting the rows into training and test rows (seed 2026).",
        "model": f"Saving the model choice ({MODEL_WORDS.get(option, option or 'model')}).",
        "train": f"Training {MODEL_WORDS.get((facts.get('model') or {}).get('tool'), 'the model')} on "
                 f"{facts.get('train_rows', '…'):,} rows, and its Dummy baseline; scoring both on "
                 f"{facts.get('test_rows', '…'):,} test rows. Usually the longest step." if isinstance(
                     facts.get("train_rows"), int) else WORKING["train"],
        "gate": "Recording the gate decision.",
        "registry": "Storing the model and its metadata in the registry; the serving image is built next.",
        "release": WORKING["release"],
        "promote": WORKING["promote"],
    }.get(step, "Working on the next step.")
    columns = (facts.get("dataset") or {}).get("columns") or len(facts.get("columns") or []) or None
    following = {
        "ingest": f"Then the agent analyses the {columns} columns and proposes cleaning plans." if columns else
                  "Then the agent proposes cleaning plans.",
        "cleaning": "Then the agent compares test shares for the split.",
        "split": "Then the agent compares the models.",
        "model": "Then the agent prepares the training step.",
        "train": "Then the agent explains the quality gate's verdict.",
        "gate": "Then the agent prepares the registry step.",
        "registry": "Then the agent explains the release.",
        "release": "Then the agent explains the checks' results.",
    }.get(step)
    return [now] + ([following] if following else [])
