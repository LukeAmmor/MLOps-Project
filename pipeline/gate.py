"""The quality gate for any dataset (Block L), declared in configs/quality_gate.yaml.

The gate step (pipeline/steps.py, qa identity) computes the facts below from the cleaned,
training and test tables, the training results (with the robustness scores the train step
measured, pipeline/robustness.py) and, when the family has a model in production, that model's
scores on the same test rows and the target drift against its training rows. Then it evaluates
each enabled rule. A failed rule makes the gate fail, and a failed gate is a hard floor:
registration is not offered. The agent may explain the result; it never changes it.

    gate = load_gate()                       # {"path", "sha256", "config"}, refused if malformed
    facts = gate_facts(state, clean, train, test, production=..., drift=...)
    result = evaluate(gate, facts)           # {"passed", "rules": [...], "gate": {"path", "sha256"}}

Each rule in the result: {"rule", "enabled", "passed" (None when off or not applicable),
"value", "limit", "detail"}: the number measured, the limit it was held to, in plain words.
An off rule is still measured and shown.
"""
import hashlib
import math
from pathlib import Path

import yaml

from pipeline.catalog.metrics import higher_is_better, metric_names
from pipeline.catalog.models import BASELINE

ROOT = Path(__file__).resolve().parent.parent
GATE_PATH = ROOT / "configs" / "quality_gate.yaml"
TASKS = ("binary", "multiclass", "regression")
PRIMARY = {"binary": "roc_auc", "multiclass": "roc_auc_macro", "regression": "rmse"}  # the task's main metric
RULES = ("beats_baseline", "no_worse_than_production", "robustness", "min_rows", "max_missing_rate",
         "target_present", "group_gap", "target_drift")
SEED = 2026   # the robustness perturbations


class GateConfigError(ValueError):
    """configs/quality_gate.yaml is incomplete, has unknown entries, or values out of range."""


def _per_task(value, name: str, check) -> dict:
    if not isinstance(value, dict) or set(value) != set(TASKS):
        raise GateConfigError(f"{name}: one value for each of {list(TASKS)}")
    for task, v in value.items():
        check(task, v)
    return value


def validate_config(config: dict) -> dict:
    if not isinstance(config, dict) or config.get("version") != 1 or set(config) != {"version", "rules"}:
        raise GateConfigError("the gate file has version: 1 and rules, nothing else")
    rules = config["rules"]
    if not isinstance(rules, dict) or set(rules) != set(RULES):
        raise GateConfigError(f"rules: exactly {list(RULES)} (each may be switched off), got {sorted(rules or {})}")
    expected = {"beats_baseline": {"enabled", "margin"}, "no_worse_than_production": {"enabled", "margin"},
                "robustness": {"enabled", "noise", "missing"}, "min_rows": {"enabled", "value"},
                "max_missing_rate": {"enabled", "value"}, "target_present": {"enabled"},
                "group_gap": {"enabled", "metric", "max_gap"}, "target_drift": {"enabled", "max_score"}}
    for name, keys in expected.items():
        rule = rules[name]
        if not isinstance(rule, dict) or set(rule) != keys:
            raise GateConfigError(f"{name}: expected the keys {sorted(keys)}")
        if not isinstance(rule["enabled"], bool):
            raise GateConfigError(f"{name}.enabled: true or false")

    def fraction(where):
        def check(task, v):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 1:
                raise GateConfigError(f"{where}.{task}: a number from 0 to below 1")
        return check

    def metric(task, v):
        if v not in metric_names(task):
            raise GateConfigError(f"group_gap.metric.{task}: one of {metric_names(task)}")

    _per_task(rules["beats_baseline"]["margin"], "beats_baseline.margin", fraction("beats_baseline.margin"))
    _per_task(rules["no_worse_than_production"]["margin"], "no_worse_than_production.margin",
              fraction("no_worse_than_production.margin"))
    _per_task(rules["group_gap"]["metric"], "group_gap.metric", metric)
    for key in ("noise", "missing"):
        v = rules["robustness"][key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
            raise GateConfigError(f"robustness.{key}: a number above 0 and below 1")
    v = rules["target_drift"]["max_score"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
        raise GateConfigError("target_drift.max_score: a number above 0, at most 1")
    rows = rules["min_rows"]["value"]
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise GateConfigError("min_rows.value: a whole number, at least 1")
    for name, key in (("max_missing_rate", "value"), ("group_gap", "max_gap")):
        v = rules[name][key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise GateConfigError(f"{name}.{key}: a number from 0 to 1")
    return config


def load_gate(path: Path = GATE_PATH) -> dict:
    data = Path(path).read_bytes()
    try:
        config = yaml.safe_load(data)
    except yaml.YAMLError as e:
        raise GateConfigError(f"{path}: not valid YAML ({e})") from None
    resolved = Path(path).resolve()
    shown = resolved.relative_to(ROOT).as_posix() if ROOT in resolved.parents else str(path)
    return {"path": shown, "sha256": hashlib.sha256(data).hexdigest(), "config": validate_config(config)}


def robustness_settings(gate: dict) -> dict:
    """What the train step perturbs (pipeline/robustness.py), from the gate file, with its hash so
    the gate can check the scores were measured under the same file."""
    rule = gate["config"]["rules"]["robustness"]
    return {"noise": rule["noise"], "missing": rule["missing"], "seed": SEED, "gate_sha256": gate["sha256"]}


def _group_gaps(groups: dict | None) -> dict:
    """{metric: gap} between the best and the worst scored group: absolute (best minus worst) where
    higher is better, relative (worst / best - 1) where lower is better."""
    values: dict[str, list] = {}
    for entry in ((groups or {}).get("groups") or {}).values():
        for name, v in entry.items():
            if name not in ("rows", "notes") and _number(v):
                values.setdefault(name, []).append(v)
    gaps = {}
    for name, v in values.items():
        if len(v) < 2:
            gaps[name] = None
        elif higher_is_better(name):
            gaps[name] = round(max(v) - min(v), 6)
        else:
            gaps[name] = round(max(v) / min(v) - 1, 6) if min(v) > 0 else None
    return gaps


def gate_facts(state: dict, clean, train, test, production: dict | None = None, drift: dict | None = None) -> dict:
    """What the rules look at, measured deterministically (pandas). production: the family's
    production model scored on these test rows (pipeline/steps.py against_production), None for a
    new family; drift: the target drift against its training rows, None for a new family."""
    task, target, training = state["task_type"], state["target"], state["training"]
    features = [c for c in training["schema"]["features"] if c in clean.columns]
    cells = len(clean) * len(features)
    present = target in clean.columns
    facts = {
        "task_type": task, "metric": PRIMARY[task], "baseline_model": BASELINE[task],
        "model_score": training["metrics"].get(PRIMARY[task]), "baseline_score": training["baseline"].get(PRIMARY[task]),
        "rows_after_cleaning": int(len(clean)), "features": len(features),
        "missing_cells": int(clean[features].isna().sum().sum()) if features else 0,
        "missing_rate": round(float(clean[features].isna().sum().sum()) / cells, 6) if cells else 0.0,
        "target_column_present": present,
        "target_missing": int(clean[target].isna().sum()) if present else None,
        "sensitive": state.get("sensitive"), "group_gap": _group_gaps(training.get("groups")),
        "model_metrics": {k: v for k, v in training["metrics"].items() if k != "notes"},
        "test_rows": int(len(test)), "production": production, "robustness": training.get("robustness"),
        "target_drift": drift,
    }
    if task != "regression" and present:
        labels = sorted(clean[target].dropna().astype(str).unique())
        facts["classes"] = labels
        facts["classes_missing_in_train"] = sorted(set(labels) - set(train[target].dropna().astype(str)))
        facts["classes_missing_in_test"] = sorted(set(labels) - set(test[target].dropna().astype(str)))
    facts["versus_production"] = versus_production(facts["metric"], facts["model_score"], production)
    return facts


def versus_production(metric: str, candidate, production: dict | None) -> dict | None:
    """The comparison with the family's production model in words, computed here so the agent copies
    it instead of judging it (live, 2026-11-12: an explanation said "better" for 0.982 against
    0.986583). None for a new family or when production could not score the rows."""
    if not production or production.get("error") or not (_number(candidate) and _number(production.get("score"))):
        return None
    score, higher = production["score"], higher_is_better(metric)
    difference = round(candidate - score, 6)
    direction = "equal" if difference == 0 else ("better" if (difference > 0) == higher else "worse")
    who = f"production model {production['run_id']}"
    sentence = (f"The candidate equals {who} on {metric} ({candidate})." if direction == "equal" else
                f"The candidate is {direction} than {who} on {metric} by {abs(difference)} ({candidate} against "
                f"{score}; {'higher' if higher else 'lower'} is better).")
    return {"metric": metric, "candidate": candidate, "production": score, "difference": difference,
            "direction": direction, "sentence": sentence}


def _rule(name, enabled, passed, value, limit, detail) -> dict:
    return {"rule": name, "enabled": enabled, "passed": passed if enabled else None, "value": value, "limit": limit,
            "detail": detail if enabled else f"off in the gate file ({detail})"}


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def evaluate(gate: dict, facts: dict) -> dict:
    rules, task = gate["config"]["rules"], facts["task_type"]
    out = []

    rule = rules["beats_baseline"]
    margin, metric = rule["margin"][task], facts["metric"]
    model, base = facts["model_score"], facts["baseline_score"]
    bar = _baseline_bar(metric, base, margin)
    if not (_number(model) and bar):
        out.append(_rule("beats_baseline", rule["enabled"], False, model, None,
                         f"{metric} could not be computed for the model or the baseline"))
    else:
        out.append(_rule("beats_baseline", rule["enabled"], bar["beats"](model), model, bar["limit"],
                         f"{metric} {model} vs {facts['baseline_model']} {base}: {bar['needed']}"))

    out.append(_production_rule(rules["no_worse_than_production"], facts, task))
    out.append(_robustness_rule(rules["robustness"], facts, gate["sha256"], bar))

    rule = rules["min_rows"]
    out.append(_rule("min_rows", rule["enabled"], facts["rows_after_cleaning"] >= rule["value"],
                     facts["rows_after_cleaning"], rule["value"],
                     f"{facts['rows_after_cleaning']} rows after the row operations, at least {rule['value']}"))

    rule = rules["max_missing_rate"]
    out.append(_rule("max_missing_rate", rule["enabled"], facts["missing_rate"] <= rule["value"], facts["missing_rate"],
                     rule["value"], f"{facts['missing_cells']} of the cells the model reads are missing "
                                    f"({facts['missing_rate']}), at most {rule['value']}"))

    rule, problems = rules["target_present"], []
    if not facts["target_column_present"]:
        problems.append("the target column is missing")
    elif facts["target_missing"]:
        problems.append(f"{facts['target_missing']} rows have no target")
    for where in ("train", "test"):
        if facts.get(f"classes_missing_in_{where}"):
            problems.append(f"classes absent from the {where} rows: {facts[f'classes_missing_in_{where}']}")
    out.append(_rule("target_present", rule["enabled"], not problems, len(problems), 0,
                     "; ".join(problems) or "target column present, no missing target"
                     + (", every class in the training and test rows" if task != "regression" else "")))

    rule = rules["group_gap"]
    metric = rule["metric"][task]
    if not facts["sensitive"]:
        out.append(_not_applicable("group_gap", rule, None, rule["max_gap"], "no sensitive attribute chosen"))
    else:
        gap = (facts["group_gap"] or {}).get(metric)
        how = "best minus worst group" if higher_is_better(metric) else "worst group relative to the best"
        out.append(_rule("group_gap", rule["enabled"], gap is not None and gap <= rule["max_gap"], gap, rule["max_gap"],
                         f"{metric} gap between groups of {facts['sensitive']} ({how}): {gap}, at most {rule['max_gap']}"
                         if gap is not None else f"{metric} gap between groups of {facts['sensitive']} could not be "
                                                 "computed (fewer than two scored groups)"))

    out.append(_drift_rule(rules["target_drift"], facts))

    applied = [r for r in out if r["passed"] is not None]
    return {"passed": all(r["passed"] for r in applied), "rules": out,
            "gate": {"path": gate["path"], "sha256": gate["sha256"]}}


def _not_applicable(name: str, rule: dict, value, limit, why: str) -> dict:
    return {"rule": name, "enabled": rule["enabled"], "passed": None, "value": value, "limit": limit,
            "detail": f"not applicable: {why}" if rule["enabled"] else f"off in the gate file (not applicable: {why})"}


def _production_rule(rule: dict, facts: dict, task: str) -> dict:
    name, margin, metric = "no_worse_than_production", rule["margin"][task], facts["metric"]
    production, model = facts["production"], facts["model_score"]
    if production is None:
        return _not_applicable(name, rule, None, None, "no model of this family is in production (a new family), "
                                                       "so there is nothing to compare with")
    who = f"production model {production['run_id']} (family {production['family']})"
    if production.get("error"):
        return _not_applicable(name, rule, None, None, f"the {who} could not score these test rows: "
                                                       f"{production['error']}")
    score = production.get("score")
    if not (_number(model) and _number(score)):
        return _rule(name, rule["enabled"], False, model, None, f"{metric} could not be computed for the new model "
                                                                f"or the {who}")
    overlap = production.get("overlap_rows") or 0
    seen = (f"; {overlap} of these {facts['test_rows']} test rows were in the production model's training rows, so "
            "its score is optimistic" if overlap else "")
    said = (facts.get("versus_production") or {}).get("sentence")
    said = f"{said} " if said else ""
    if higher_is_better(metric):
        limit = round(score - margin, 6)
        return _rule(name, rule["enabled"], model >= limit, model, limit,
                     f"{said}{metric} {model} vs {score} for the {who} on the same {facts['test_rows']} test rows: "
                     f"at least {limit} needed (production - {margin}){seen}")
    limit = round(score * (1 + margin), 6)
    return _rule(name, rule["enabled"], model <= limit, model, limit,
                 f"{said}{metric} {model} vs {score} for the {who} on the same {facts['test_rows']} test rows: "
                 f"at most {limit} needed ({round(margin * 100, 4)}% above production){seen}")


def _drop_words(metric: str, drop) -> str:
    """A drop in words: "drop 0.03" or "up 0.01" for ROC AUC, "12.5% higher" or "3.1% lower" for RMSE."""
    if drop is None:
        return "drop not computable"
    if higher_is_better(metric):
        return f"drop {drop}" if drop >= 0 else f"up {round(-drop, 6)}"
    return f"{round(drop * 100, 4)}% higher" if drop >= 0 else f"{round(-drop * 100, 4)}% lower"


def _baseline_bar(metric: str, base, margin: float) -> dict | None:
    """The bar a score must clear to beat the Dummy baseline by the margin (beats_baseline; the
    robustness rule holds each perturbed score to the same bar). None without a baseline score."""
    if not _number(base):
        return None
    if higher_is_better(metric):
        limit = round(base + margin, 6)
        return {"limit": limit, "beats": lambda v: _number(v) and v >= limit,
                "needed": f"at least {limit} needed (baseline + {margin})"}
    limit = round(base * (1 - margin), 6)
    return {"limit": limit, "beats": lambda v: _number(v) and v <= limit,
            "needed": f"at most {limit} needed ({round(margin * 100, 4)}% below the baseline)"}


def _robustness_rule(rule: dict, facts: dict, gate_sha256: str, bar: dict | None) -> dict:
    """Under each perturbation measured at the train step, the model must still beat the Dummy
    baseline by the beats_baseline margin (the baseline reads no feature, so its score does not
    change). The drop against the untouched rows is shown as information only. Redefined on
    2026-11-12 after the Block P live tests (configs/quality_gate.yaml)."""
    name, measured = "robustness", facts["robustness"]
    limit = bar["limit"] if bar else None
    if not measured:
        return _rule(name, rule["enabled"], False, None, limit, "not measured at the train step")
    if measured["settings"]["gate_sha256"] != gate_sha256:
        return _rule(name, rule["enabled"], False, None, limit,
                     f"measured at the train step under another gate file ({measured['settings']['gate_sha256'][:12]})")
    metric, parts, scores = measured["metric"], [], []
    if measured.get("noise"):
        n = measured["noise"]
        parts.append(f"with noise ({n['share_of_std']} x std) on {len(n['columns'])} numeric columns {n['score']} "
                     f"({_drop_words(metric, n['drop'])})")
        scores.append(n["score"])
    if measured.get("missing"):
        m = measured["missing"]
        parts.append(f"with {m['share']} of the cells blanked in {len(m['columns'])} fields the model accepts empty "
                     f"{m['score']} ({_drop_words(metric, m['drop'])})")
        scores.append(m["score"])
    if not scores:
        return _not_applicable(name, rule, None, limit, "no numeric feature to add noise to and no field the model "
                                                        "accepts empty")
    head = f"{metric} {measured['clean_score']} on the test rows; " + "; ".join(parts)
    if bar is None:
        return _rule(name, rule["enabled"], False, None, None, head + "; the baseline score could not be computed")
    computable = all(_number(v) for v in scores)
    worst = (min(scores) if higher_is_better(metric) else max(scores)) if computable else None
    return _rule(name, rule["enabled"], computable and all(bar["beats"](v) for v in scores), worst, limit,
                 head + f"; under each perturbation the model must still beat the {facts['baseline_model']} baseline "
                        f"{facts['baseline_score']} by the beats_baseline margin: {bar['needed']}, worst {worst}")


def _drift_rule(rule: dict, facts: dict) -> dict:
    name, limit, drift = "target_drift", rule["max_score"], facts["target_drift"]
    if drift is None:
        return _not_applicable(name, rule, None, limit, "no model of this family is in production (a new family), "
                                                        "so there are no training rows to compare with")
    if drift.get("error"):
        return _not_applicable(name, rule, None, limit, drift["error"])
    score = drift["score"]
    return _rule(name, rule["enabled"], _number(score) and score <= limit, score, limit,
                 f"{drift['method']} between the target in these training rows and in the training rows of production "
                 f"model {drift['reference_run']}: {score}, at most {limit}")
