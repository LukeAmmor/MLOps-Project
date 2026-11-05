"""The quality gate for any dataset (Block L), declared in configs/quality_gate.yaml.

The gate step (pipeline/steps.py, qa identity) computes the facts below from the cleaned,
training and test tables and the training results, then evaluates each enabled rule. A
failed rule makes the gate fail, and a failed gate is a hard floor: registration is not
offered. The agent may explain the result; it never changes it.

    gate = load_gate()                       # {"path", "sha256", "config"}, refused if malformed
    facts = gate_facts(state, clean, train, test)
    result = evaluate(gate, facts)           # {"passed", "rules": [...], "gate": {"path", "sha256"}}

Each rule in the result: {"rule", "enabled", "passed" (None when off or not applicable),
"value", "limit", "detail"}: the number measured, the limit it was held to, in plain words.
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
RULES = ("beats_baseline", "min_rows", "max_missing_rate", "target_present", "group_gap")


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
    expected = {"beats_baseline": {"enabled", "margin"}, "min_rows": {"enabled", "value"},
                "max_missing_rate": {"enabled", "value"}, "target_present": {"enabled"},
                "group_gap": {"enabled", "metric", "max_gap"}}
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
    _per_task(rules["group_gap"]["metric"], "group_gap.metric", metric)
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


def gate_facts(state: dict, clean, train, test) -> dict:
    """What the rules look at, measured deterministically (pandas)."""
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
        "sensitive": state.get("sensitive"), "group_gap": (training.get("groups") or {}).get("gap"),
    }
    if task != "regression" and present:
        labels = sorted(clean[target].dropna().astype(str).unique())
        facts["classes"] = labels
        facts["classes_missing_in_train"] = sorted(set(labels) - set(train[target].dropna().astype(str)))
        facts["classes_missing_in_test"] = sorted(set(labels) - set(test[target].dropna().astype(str)))
    return facts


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
    if not (_number(model) and _number(base)):
        out.append(_rule("beats_baseline", rule["enabled"], False, model, None,
                         f"{metric} could not be computed for the model or the baseline"))
    elif higher_is_better(metric):
        limit = round(base + margin, 6)
        out.append(_rule("beats_baseline", rule["enabled"], model >= limit, model, limit,
                         f"{metric} {model} vs {facts['baseline_model']} {base}: at least {limit} needed "
                         f"(baseline + {margin})"))
    else:
        limit = round(base * (1 - margin), 6)
        out.append(_rule("beats_baseline", rule["enabled"], model <= limit, model, limit,
                         f"{metric} {model} vs {facts['baseline_model']} {base}: at most {limit} needed "
                         f"({round(margin * 100, 4)}% below the baseline)"))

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
        out.append({"rule": "group_gap", "enabled": rule["enabled"], "passed": None, "value": None,
                    "limit": rule["max_gap"], "detail": "no sensitive attribute chosen: not applicable"})
    else:
        gap = (facts["group_gap"] or {}).get(metric)
        out.append(_rule("group_gap", rule["enabled"], gap is not None and gap <= rule["max_gap"], gap, rule["max_gap"],
                         f"{metric} gap between groups of {facts['sensitive']}: {gap}, at most {rule['max_gap']}"
                         if gap is not None else f"{metric} gap between groups of {facts['sensitive']} could not be "
                                                 "computed (fewer than two scored groups)"))

    applied = [r for r in out if r["passed"] is not None]
    return {"passed": all(r["passed"] for r in applied), "rules": out,
            "gate": {"path": gate["path"], "sha256": gate["sha256"]}}
