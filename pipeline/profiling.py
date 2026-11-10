"""Deterministic profile of a loaded table (pipeline/ingest.py): facts the agent reads and
the person checks. The LLM never computes a number; everything here is pandas.

    profile = build_profile(frame, info)                    # before a target is chosen
    profile = build_profile(frame, info, target="price")    # with the target's analysis
    text = summarize(profile)                               # compact, for the agent's context

Column kinds, tried in this order (the first that applies wins; thresholds are the
constants below):
  constant     at most one distinct value (a column with no values at all is one too).
  boolean      exactly two distinct values, ignoring letter case, and they read as yes/no:
               0/1, true/false, yes/no, y/n, t/f. Two other labels (e.g. "M"/"F", or 1/2)
               are not boolean: categorical or numeric, by the rules below.
  id           an identifier: either its name says so (a word such as id, key, uuid, code
               number... see ID_WORDS) and at least 90% of its values are distinct, or every
               value is distinct (20 values or more) and the values are whole numbers that
               count up without gaps (1, 2, 3, ...) or text codes without spaces.
               Checked before numeric and text, so a numeric or text ID is still an ID.
  numeric      at least 95% of the values read as finite numbers (NUMERIC_SHARE). If some
               do not, the column is flagged "mixed_types" with examples of the others.
  datetime     at least 95% of the values look like a date (2024-01-31, 31/01/2024 or
               31.01.2024, optionally with a time).
  text         free text or high-cardinality labels: more than 50 distinct values that are
               not numbers (too many to one-hot encode, MAX_CATEGORIES).
  categorical  anything else: at most 50 distinct labels.

Task type of a chosen target (detect_task):
  fewer than 2 distinct values          unusable
  exactly 2                             binary
  numbers, all whole, 3 to 10 values    multiclass (regression offered as alternative)
  numbers otherwise                     regression (multiclass offered if whole, up to 20); "numbers"
                                        means at least 95% of the values: the others are counted
                                        (not_numbers) and drop_missing_target removes them
  labels, 3 to 20 values                multiclass
  labels, more than 20                  unusable (too many classes, and not numbers)

Leakage (target_analysis): a column is flagged when, on its own, it (a) is the target
under another name (one value of the column for each target value and back), (b) is
almost perfectly correlated with a numeric or binary target (|r| >= 0.95), or (c) for a
classification target, with at most 50 distinct values, gives the right class in at least
99% of rows and removes at least 90% of the errors of always guessing the most common
class. A name that contains the target's name is a weaker, low-severity signal.
A pair of columns is flagged too (sum_of_target): when the target reads as numbers and two
numeric columns add up to it, or one minus the other gives it, near-exactly (within one
millionth of the target's size, at least 1e-6) on at least 99% of the rows where all three
have a value, and neither column alone equals the target on those rows. Both columns are
flagged, since neither would be known before the outcome (added after the UCI Bike Sharing
data, where casual + registered = cnt and only registered passes the correlation rule).

The person can retype any column (build_profile(..., kinds={"zip": "categorical"})): each
column keeps "inferred_kind" (the rules above) and "final_kind" (the person's choice, or
the inferred kind); everything after the ingest step, the tool catalog included, reads
final_kind only. A retyping is refused when the values cannot have that kind (see
check_kind). Likewise the person may pick the target's task type among the detected one
and its alternatives (target "inferred_task_type" and "task_type").
"""
import math
import re

import numpy as np
import pandas as pd

SCHEMA_VERSION = 2  # 2: inferred_kind and final_kind per column (person may retype), task type choice
KINDS = ("numeric", "categorical", "boolean", "datetime", "text", "id", "constant")
RETYPE_KINDS = ("numeric", "categorical", "boolean", "text", "id")   # what a person may retype a column to
RETYPE_NUMERIC_SHARE = 0.5  # a column retyped numeric: at least half its values must read as numbers

NUMERIC_SHARE = 0.95
DATETIME_SHARE = 0.95
ID_NAME_UNIQUE = 0.9
ID_MIN_VALUES = 20
MAX_CATEGORIES = 50
MAX_INT_CLASSES = 10        # whole-number target: multiclass up to this many values
MAX_INT_CLASSES_ALT = 20    # ... and multiclass still offered as an alternative up to this
MAX_LABEL_CLASSES = 20      # text-label target: multiclass up to this many values
LEAK_CORRELATION = 0.95
LEAK_ACCURACY = 0.99
LEAK_ERROR_REDUCTION = 0.9
LEAK_SUM_SHARE = 0.99       # rows where two columns add up to the target (sum_of_target)
LEAK_SUM_TOLERANCE = 1e-6   # "near-exact": relative to the target's size, at least this much
LEAK_SUM_SAMPLE = 5000      # rows a pair is screened on before it is checked on every row
LEAK_SUM_SEED = 2026        # which rows (the run seed of the plan)
HIGH_MISSING = 0.5
SOME_MISSING = 0.05
OUTLIER_SHARE = 0.05
CODE_LIKE_MAX = 12          # numeric, whole numbers, 2 to this many distinct values: flagged code_like
MINORITY_SHARE = 0.1
FEW_PER_CLASS = 10
EXAMPLES = 3
TOP_VALUES = 5
VALUE_CHARS = 40

BOOLEAN_PAIRS = [{"0", "1"}, {"true", "false"}, {"yes", "no"}, {"y", "n"}, {"t", "f"}]
ID_WORDS = {"id", "ids", "uuid", "guid", "key", "idx", "index", "identifier", "rownum", "row", "no", "num",
            "number", "code"}
TARGET_WORDS = {"target", "label", "labels", "class", "y", "outcome", "response", "result", "output", "dependent"}
_DATE = re.compile(r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4})([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?"
                   r"(Z|[+-]\d{2}:?\d{2})?)?")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


# --- helpers ---------------------------------------------------------------------------------

def name_words(name: str) -> list[str]:
    """Lowercase words of a column name: "CustomerID" -> customer, id; "room_cnt2" -> room, cnt2."""
    return [w for w in re.split(r"[^a-z0-9]+", _CAMEL.sub(" ", str(name)).lower()) if w]


def _short(value) -> str:
    text = str(value)
    return text if len(text) <= VALUE_CHARS else text[:VALUE_CHARS - 1] + "…"


def _round(x, digits: int = 4):
    """A JSON-safe float (None for NaN or infinity)."""
    if x is None:
        return None
    x = float(x)
    return round(x, digits) if math.isfinite(x) else None


def as_numbers(values: pd.Series) -> pd.Series:
    """The values as floats; text that is not a finite number becomes NaN."""
    numbers = pd.to_numeric(values, errors="coerce").astype("float64")
    return numbers.where(np.isfinite(numbers))


def _is_whole(numbers: pd.Series) -> bool:
    present = numbers.dropna()
    return bool(len(present)) and bool((present == present.round()).all())


def _numeric_stats(numbers: pd.Series) -> dict:
    present = numbers.dropna()
    q1, median, q3 = present.quantile([0.25, 0.5, 0.75]) if len(present) else (np.nan,) * 3
    iqr = q3 - q1
    outside = ((present < q1 - 1.5 * iqr) | (present > q3 + 1.5 * iqr)).sum() if len(present) else 0
    return {"min": _round(present.min()), "max": _round(present.max()), "mean": _round(present.mean()),
            "std": _round(present.std()), "q1": _round(q1), "median": _round(median), "q3": _round(q3),
            "outlier_share": _round(outside / len(present)) if len(present) else None,
            "whole_numbers": _is_whole(present)}


def _top_values(values: pd.Series, n: int = TOP_VALUES) -> list[dict]:
    counts = values.value_counts(dropna=True).head(n)
    return [{"value": _short(v), "count": int(c)} for v, c in counts.items()]


# --- columns ---------------------------------------------------------------------------------

def infer_kind(name: str, values: pd.Series) -> tuple[str, dict]:
    """(kind, evidence) of one column of text values (missing = NaN). The rules are in the
    module docstring, in the order applied here."""
    present = values.dropna().astype(str)
    n = len(present)
    distinct = present.nunique()
    evidence = {}
    if distinct <= 1:
        return "constant", evidence
    lowered = set(present.str.lower().unique())  # "True" and "TRUE" are one value here
    if any(lowered == pair for pair in BOOLEAN_PAIRS):
        return "boolean", evidence
    numbers = as_numbers(present)
    numeric_share = numbers.notna().mean()
    evidence["numeric_share"] = _round(numeric_share)
    unique_ratio = distinct / n
    words = set(name_words(name))
    if words & ID_WORDS and unique_ratio >= ID_NAME_UNIQUE:
        evidence["id_reason"] = "name"
        return "id", evidence
    if distinct == n and n >= ID_MIN_VALUES:
        if numeric_share == 1 and _is_whole(numbers) and numbers.max() - numbers.min() + 1 == n:
            evidence["id_reason"] = "consecutive whole numbers, all distinct"
            return "id", evidence
        if numeric_share < NUMERIC_SHARE and not present.str.contains(r"\s", regex=True).any():
            evidence["id_reason"] = "text codes without spaces, all distinct"
            return "id", evidence
    if numeric_share >= NUMERIC_SHARE:
        return "numeric", evidence
    if present.str.fullmatch(_DATE.pattern).mean() >= DATETIME_SHARE:
        return "datetime", evidence
    if distinct > MAX_CATEGORIES:
        return "text", evidence
    return "categorical", evidence


class ProfileError(ValueError):
    """A retyping or a task type the values do not allow. The message says why."""


def check_kind(values: pd.Series, kind: str) -> str | None:
    """Why a column cannot be retyped to kind, or None if it can."""
    present = values.dropna().astype(str)
    if kind not in RETYPE_KINDS:
        return f"a column can be retyped to {', '.join(RETYPE_KINDS)}, not {kind!r}"
    if kind == "numeric" and (as_numbers(present).notna().mean() if len(present) else 0) < RETYPE_NUMERIC_SHARE:
        return "fewer than half of its values are numbers"
    if kind == "boolean" and present.nunique() != 2:
        return f"a boolean column has exactly two distinct values, this one has {present.nunique()}"
    if kind == "categorical" and present.nunique() > MAX_CATEGORIES:
        return f"{present.nunique()} distinct values: more than {MAX_CATEGORIES} categories (retype it to text)"
    return None


def profile_column(name: str, values: pd.Series, position: int, final_kind: str | None = None) -> dict:
    """One column's facts. final_kind: the person's retyping (already checked), else inferred."""
    rows = len(values)
    present = values.dropna().astype(str)
    missing = rows - len(present)
    inferred, evidence = infer_kind(name, values)
    kind = final_kind or inferred
    column = {"name": name, "position": position, "inferred_kind": inferred, "final_kind": kind,
              "missing": int(missing),
              "missing_rate": _round(missing / rows if rows else 0), "unique": int(present.nunique()),
              "unique_ratio": _round(present.nunique() / len(present)) if len(present) else 0.0,
              "examples": [_short(v) for v in present.drop_duplicates().head(EXAMPLES)], "flags": []}
    if evidence.get("id_reason") and kind == "id":
        column["id_reason"] = evidence["id_reason"]
    elif kind == "id":
        column["id_reason"] = "retyped by the person"
    if kind in ("categorical", "boolean"):
        column["top_values"] = _top_values(present)
        if present.str.lower().nunique() < present.nunique():
            column["flags"].append("mixed_case")
    if kind == "text":
        column["mean_length"] = _round(present.str.len().mean(), 1)
        column["top_values"] = _top_values(present, 3)
    if kind == "numeric":
        numbers = as_numbers(present)
        column["numeric"] = _numeric_stats(numbers)
        bad = present[numbers.isna()]
        if len(bad):
            column["flags"].append("mixed_types")
            column["non_numeric"] = {"count": int(len(bad)), "examples": [_short(v) for v in bad.unique()[:EXAMPLES]]}
        if (column["numeric"]["outlier_share"] or 0) > OUTLIER_SHARE:
            column["flags"].append("outliers")
        if column["numeric"]["whole_numbers"] and 2 <= column["unique"] <= CODE_LIKE_MAX and not len(bad):
            column["flags"].append("code_like")   # a fact for the agent (Block L review): maybe labels as numbers
    elif kind in ("categorical", "text") and 0.5 <= (evidence.get("numeric_share") or 0) < NUMERIC_SHARE:
        column["flags"].append("mixed_types")
    if missing == rows:
        column["flags"].append("all_missing")
    elif column["missing_rate"] >= HIGH_MISSING:
        column["flags"].append("high_missing")
    elif column["missing_rate"] >= SOME_MISSING:
        column["flags"].append("some_missing")
    return column


# --- target ----------------------------------------------------------------------------------

def detect_task(values: pd.Series, kind: str | None = None) -> dict:
    """{"task_type", "alternatives", "rule", "classes"} for a target column (rules in the
    module docstring). kind: the column's kind, if already inferred."""
    present = values.dropna().astype(str)
    k = int(present.nunique())
    numbers = as_numbers(present)
    share = float(numbers.notna().mean()) if len(present) else 0.0
    is_number = share >= NUMERIC_SHARE and kind != "boolean"
    not_numbers = int(numbers.isna().sum()) if is_number else 0
    whole = is_number and _is_whole(numbers.dropna())
    k_numbers = int(numbers.nunique())

    def task(task_type, rule, alternatives=(), bad=0):
        return {"task_type": task_type, "alternatives": list(alternatives), "rule": rule, "classes": k,
                "not_numbers": bad}

    if k < 2:
        return task("unusable", "fewer than 2 distinct values: nothing to predict")
    if k == 2:
        return task("binary", "exactly 2 distinct values")
    if is_number and not not_numbers and whole and k <= MAX_INT_CLASSES:
        return task("multiclass", f"whole numbers with {k} distinct values (at most {MAX_INT_CLASSES})",
                    ["regression"])
    if is_number and (not not_numbers or not (whole and k_numbers <= MAX_INT_CLASSES)):
        alternatives = ["multiclass"] if whole and k_numbers <= MAX_INT_CLASSES_ALT and not not_numbers else []
        rule = f"numbers with {k_numbers} distinct values" + (", not all whole" if not whole else
                                                                 f" (more than {MAX_INT_CLASSES})")
        if not_numbers:
            rule += f"; {not_numbers} values are not numbers (drop_missing_target removes them)"
        return task("regression", rule, alternatives, not_numbers)
    if k <= MAX_LABEL_CLASSES:
        return task("multiclass", f"{k} distinct labels (at most {MAX_LABEL_CLASSES})")
    return task("unusable", f"{k} distinct labels: too many classes (more than {MAX_LABEL_CLASSES}), and not "
                            "numbers, so not regression either")


def _purity(groups: pd.Series, target: pd.Series) -> float:
    """Share of rows whose target is the most common target of their group (counted on
    value pairs, so a column with many distinct values costs no more than its rows)."""
    pairs = pd.DataFrame({"g": groups.to_numpy(), "t": target.to_numpy()}).value_counts()
    return float(pairs.groupby(level="g").max().sum() / pairs.sum())


def _sum_pairs(frame: pd.DataFrame, target: str, kinds: dict[str, str]) -> list[tuple[str, str, str, float]]:
    """(a, b, sign, share) for every pair of numeric columns that adds up to the target ("+": a + b)
    or gives it as a difference ("-": a - b), near-exactly on at least LEAK_SUM_SHARE of the rows
    where all three have a value; a column that equals the target on its own is not a pair (it is
    flagged as a copy or by its correlation). Screened on a seeded sample, then checked on every row."""
    y = as_numbers(frame[target])
    if y.notna().mean() < NUMERIC_SHARE or y.nunique() < 2:
        return []
    columns = [c for c in frame.columns if c != target and kinds[c] == "numeric"]
    every = {c: as_numbers(frame[c]).to_numpy() for c in columns} | {target: y.to_numpy()}
    pick = np.random.default_rng(LEAK_SUM_SEED).choice(len(frame), size=min(len(frame), LEAK_SUM_SAMPLE), replace=False)
    sampled = {c: values[pick] for c, values in every.items()}

    def share(values: dict, x: str, z: str | None = None, sign: str = "+") -> float:
        """Share of the rows where every value is present on which x (+ or - z) equals the target."""
        got = values[x] if z is None else values[x] + values[z] if sign == "+" else values[x] - values[z]
        t = values[target]
        ok = ~np.isnan(got) & ~np.isnan(t)
        if ok.sum() < 2:
            return 0.0
        return float((np.abs(got[ok] - t[ok]) <= np.maximum(LEAK_SUM_TOLERANCE, LEAK_SUM_TOLERANCE * np.abs(t[ok]))).mean())

    copies = {c for c in columns if share(every, c) >= LEAK_SUM_SHARE}
    found = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            if a in copies or b in copies:
                continue
            for x, z, sign in ((a, b, "+"), (a, b, "-"), (b, a, "-")):
                if share(sampled, x, z, sign) >= LEAK_SUM_SHARE and (full := share(every, x, z, sign)) >= LEAK_SUM_SHARE:
                    found.append((x, z, sign, full))
                    break
    return found


def leakage(frame: pd.DataFrame, target: str, task_type: str, kinds: dict[str, str]) -> list[dict]:
    """Columns that give the target away (rules in the module docstring)."""
    y = frame[target]
    flags = []
    target_words = "".join(name_words(target))
    classification = task_type in ("binary", "multiclass")
    y_numbers = as_numbers(y) if not classification else None
    if task_type == "binary":
        labels = sorted(y.dropna().astype(str).unique())
        y_numbers = (y.astype(str) == labels[1]).astype("float64").where(y.notna())
    if classification:
        majority = y.dropna().astype(str).value_counts(normalize=True).iloc[0]
    for column in frame.columns:
        if column == target or kinds[column] == "constant":
            continue
        x = frame[column]
        both = x.notna() & y.notna()
        if both.sum() < 2:
            continue
        xs, ys = x[both].astype(str), y[both].astype(str)
        found = None
        if xs.nunique() == ys.nunique() and _purity(xs, ys) == 1 and _purity(ys, xs) == 1:
            found = ("copy_of_target", "the target under another name: one value of it for each target value")
        elif kinds[column] in ("numeric", "boolean") and y_numbers is not None:
            xn = as_numbers(x[both]) if kinds[column] == "numeric" else (
                xs.str.lower().isin({"1", "true", "yes", "y", "t"})).astype("float64")
            yn = y_numbers[both]
            ok = xn.notna() & yn.notna()
            if ok.sum() > 2 and xn[ok].std() > 0 and yn[ok].std() > 0:
                r = float(np.corrcoef(xn[ok], yn[ok])[0, 1])
                if abs(r) >= LEAK_CORRELATION:
                    found = ("correlated_with_target", f"almost perfectly correlated with the target (r = {r:.3f})")
        if found is None and classification and kinds[column] != "id" and xs.nunique() <= MAX_CATEGORIES:
            accuracy = _purity(xs, ys)
            if accuracy >= LEAK_ACCURACY and (1 - accuracy) <= (1 - LEAK_ERROR_REDUCTION) * (1 - majority):
                found = ("predicts_target", f"on its own gives the right class in {accuracy:.1%} of rows "
                                            f"(always guessing the most common class: {majority:.1%})")
        if found:
            flags.append({"column": column, "severity": "high", "code": found[0], "reason": found[1]})
        else:
            words = "".join(name_words(column))
            if len(target_words) >= 3 and target_words in words:
                flags.append({"column": column, "severity": "low", "code": "name_like_target",
                              "reason": f"its name contains the target's name ({target})"})
    for a, b, sign, share in _sum_pairs(frame, target, kinds):
        formula = f"{a} {sign} {b} = {target}"
        for column, other in ((a, b), (b, a)):
            reason = (f"with {other} it gives the target ({formula}) in {share:.1%} of rows")
            flag = next((f for f in flags if f["column"] == column), None)
            if flag and flag["severity"] == "high":
                flag["reason"] += f"; {reason}"
            else:
                if flag:
                    flags.remove(flag)
                flags.append({"column": column, "severity": "high", "code": "sum_of_target", "reason": reason})
    return flags


def target_analysis(frame: pd.DataFrame, target: str, kinds: dict[str, str], task_type: str | None = None) -> dict:
    """Task type, class balance or distribution, and suspected leakage for a chosen target.
    task_type: the person's choice, which must be the detected type or one of its alternatives."""
    if target not in frame.columns:
        raise ProfileError(f"no column named {target!r}")
    y = frame[target]
    task = detect_task(y, kinds[target])
    inferred = task["task_type"]
    if task_type is not None and task_type != inferred:
        if task_type not in task["alternatives"]:
            allowed = [inferred, *task["alternatives"]]
            raise ProfileError(f"target {target}: task type {task_type!r} is not possible here ({task['rule']}); "
                               f"possible: {allowed}")
        task = {**task, "task_type": task_type, "alternatives": [inferred] + [a for a in task["alternatives"]
                                                                              if a != task_type]}
    present = y.dropna().astype(str)
    out = {"column": target, **task, "inferred_task_type": inferred, "missing": int(y.isna().sum())}
    if task["task_type"] in ("binary", "multiclass"):
        counts = present.value_counts()
        out["class_counts"] = [{"value": _short(v), "count": int(c), "share": _round(c / len(present))}
                               for v, c in counts.head(MAX_LABEL_CLASSES).items()]
        out["minority_share"] = _round(counts.iloc[-1] / len(present))
        out["imbalance_ratio"] = _round(counts.iloc[0] / counts.iloc[-1], 2)
        out["smallest_class"] = int(counts.iloc[-1])
    elif task["task_type"] == "regression":
        numbers = as_numbers(present)
        out["distribution"] = _numeric_stats(numbers) | {"skew": _round(numbers.skew())}
    out["leakage"] = leakage(frame, target, task["task_type"], kinds) if task["task_type"] != "unusable" else []
    return out


def target_candidates(frame: pd.DataFrame, columns: list[dict], n: int = 5) -> list[dict]:
    """Columns that could be the target, best first, with the signals that point to them:
    the last column (+2), a name such as target/label/class/y (+3), few distinct values
    (2 to 20: +1), no missing values (+1). IDs, constants, text and dates are left out."""
    last = len(columns) - 1
    scored = []
    for column in columns:
        if column["final_kind"] in ("id", "constant", "text", "datetime"):
            continue
        signals, score = [], 0
        if column["position"] == last:
            signals.append("last column")
            score += 2
        if set(name_words(column["name"])) & TARGET_WORDS:
            signals.append("name suggests a target")
            score += 3
        if 2 <= column["unique"] <= MAX_LABEL_CLASSES:
            signals.append(f"{column['unique']} distinct values")
            score += 1
        if column["missing"] == 0:
            signals.append("no missing values")
            score += 1
        task = detect_task(frame[column["name"]], column["final_kind"])
        scored.append({"column": column["name"], "score": score, "signals": signals,
                       "task_type": task["task_type"]})
    scored.sort(key=lambda c: (-c["score"], -next(x["position"] for x in columns if x["name"] == c["column"])))
    return [c for c in scored if c["task_type"] != "unusable"][:n]


# --- issues ----------------------------------------------------------------------------------

def find_issues(profile: dict) -> list[dict]:
    """What a person (and the agent) should look at, most important first."""
    issues = []

    def add(severity, code, message, column=None):
        issues.append({"severity": severity, "code": code, "column": column, "message": message})

    data = profile["dataset"]
    target = profile.get("target")
    load = profile.get("load") or {}
    # What reading the file changed: first within their level, so the cap on a step's facts keeps them.
    removed = load.get("empty_columns_removed")
    if removed:
        which = f"column {removed[0]}" if len(removed) == 1 else (
            "columns " + ", ".join(map(str, removed[:12])) + (", ..." if len(removed) > 12 else ""))
        add("medium", "empty_column_removed", f"empty unnamed {which} removed, likely trailing delimiter")
    for name in load.get("unnamed_columns") or ():
        add("medium", "unnamed_column", f"{name}: the file gives this column no name, so it is named after its "
                                        "position; decide whether to keep or drop it", name)
    if target:
        if target["task_type"] == "unusable":
            add("high", "target_unusable", f"target {target['column']}: {target['rule']}", target["column"])
        for leak in target["leakage"]:
            add(leak["severity"], f"leakage_{leak['code']}", f"{leak['column']}: {leak['reason']}", leak["column"])
        if target["missing"]:
            add("high", "target_missing", f"{target['missing']} rows have no target value", target["column"])
        if target.get("not_numbers") and target["task_type"] == "regression":
            add("high", "target_not_numbers", f"{target['not_numbers']} target values are not numbers",
                target["column"])
        if target.get("smallest_class") is not None:
            if target["smallest_class"] < 2:
                add("high", "rare_class", "a class has a single row: a stratified split is impossible",
                    target["column"])
            elif target["smallest_class"] < FEW_PER_CLASS:
                add("medium", "rare_class", f"the smallest class has only {target['smallest_class']} rows",
                    target["column"])
            if target["minority_share"] < MINORITY_SHARE:
                add("medium", "imbalance", f"imbalanced classes: the smallest is {target['minority_share']:.1%} "
                                           f"of rows (ratio {target['imbalance_ratio']}:1)", target["column"])
    if data["duplicate_rows"]:
        add("medium", "duplicates", f"{data['duplicate_rows']} duplicate rows ({data['duplicate_share']:.1%})")
    for c in profile["columns"]:
        name = c["name"]
        if target and name == target["column"]:
            continue
        if "all_missing" in c["flags"]:
            add("high", "all_missing", f"{name}: no values at all", name)
        elif "high_missing" in c["flags"]:
            add("high", "high_missing", f"{name}: {c['missing_rate']:.0%} missing", name)
        elif "some_missing" in c["flags"]:
            add("medium", "some_missing", f"{name}: {c['missing_rate']:.1%} missing", name)
        elif c["missing"]:
            add("low", "few_missing", f"{name}: {c['missing']} missing", name)
        if c["final_kind"] == "id":
            add("medium", "id_column", f"{name}: looks like an identifier ({c['id_reason']})", name)
        if c["final_kind"] == "constant" and "all_missing" not in c["flags"]:
            add("medium", "constant", f"{name}: a single value, carries no information", name)
        if "mixed_types" in c["flags"]:
            bad = c.get("non_numeric")
            detail = f" ({bad['count']} not numbers, e.g. {bad['examples']})" if bad else ""
            add("medium", "mixed_types", f"{name}: mixes numbers and text{detail}", name)
        if "mixed_case" in c["flags"]:
            add("medium", "mixed_case", f"{name}: some values differ only in letter case (e.g. 'Yes' and 'yes'); "
                                        "a model counts them as different values", name)
        if c["final_kind"] == "text":
            add("medium", "high_cardinality", f"{name}: {c['unique']} distinct text values (free text or too "
                                               "many categories to encode)", name)
        if c["final_kind"] == "datetime":
            add("low", "datetime", f"{name}: dates, not used by the models as they are", name)
        if "outliers" in c["flags"]:
            add("low", "outliers", f"{name}: {c['numeric']['outlier_share']:.1%} of values outside 1.5 IQR", name)
        if "code_like" in c["flags"]:
            add("info", "code_like", f"{name}: code-like, whole numbers with {c['unique']} distinct values "
                                     f"({int(c['numeric']['min'])} to {int(c['numeric']['max'])}); they may be codes for "
                                     "categories rather than quantities", name)
    if load.get("rows_with_blank_extra_values"):
        add("info", "blank_extra_values", f"{load['rows_with_blank_extra_values']} rows end with extra empty values, "
                                          "ignored (likely trailing delimiters)")
    if load.get("question_marks_as_missing"):
        add("info", "question_marks", f"{load['question_marks_as_missing']} cells were '?' and are read as missing")
    if load.get("decimal_comma_columns"):
        add("info", "decimal_comma", f"decimal commas read as points in {load['decimal_comma_columns']}")
    issues.sort(key=lambda i: SEVERITY_ORDER[i["severity"]])  # stable: keeps the order above within a level
    return issues


# --- profile ---------------------------------------------------------------------------------

def build_profile(frame: pd.DataFrame, info: dict | None = None, target: str | None = None,
                  kinds: dict[str, str] | None = None, task_type: str | None = None) -> dict:
    """The full profile (JSON-safe). info: what load_csv recorded (name, sha256, encoding...).
    kinds: the person's retypings {column: kind}; task_type: the person's choice for the target.
    Raises ProfileError, with every problem, if a retyping or the task type is not possible."""
    kinds = dict(kinds or {})
    info = info or {}
    problems = [f"unknown column {c!r}" for c in kinds if c not in frame.columns]
    problems += [f"{c}: {why}" for c, k in kinds.items() if c in frame.columns
                 for why in [check_kind(frame[c], k)] if why]
    if problems:
        raise ProfileError("retyping refused: " + "; ".join(problems))
    columns = [profile_column(name, frame[name], i, kinds.get(name)) for i, name in enumerate(frame.columns)]
    for column in columns:
        if column["name"] in (info.get("unnamed_columns") or ()):
            column["flags"].append("unnamed")
    kinds = {c["name"]: c["final_kind"] for c in columns}
    rows = len(frame)
    duplicates = int(frame.duplicated().sum())
    missing_cells = int(frame.isna().sum().sum())
    profile = {
        "schema_version": SCHEMA_VERSION,
        "dataset": {"name": info.get("name"), "sha256": info.get("sha256"), "rows": rows,
                    "columns": int(frame.shape[1]), "duplicate_rows": duplicates,
                    "duplicate_share": _round(duplicates / rows if rows else 0),
                    "missing_cells": missing_cells,
                    "missing_share": _round(missing_cells / frame.size if frame.size else 0),
                    "rows_with_missing": int(frame.isna().any(axis=1).sum()),
                    "kinds": {k: sum(c["final_kind"] == k for c in columns) for k in KINDS
                              if any(c["final_kind"] == k for c in columns)},
                    "retyped": {c["name"]: {"from": c["inferred_kind"], "to": c["final_kind"]} for c in columns
                                if c["final_kind"] != c["inferred_kind"]}},
        "load": {k: info[k] for k in ("encoding", "separator", "bytes", "names_stripped", "empty_columns_removed",
                                      "rows_with_blank_extra_values", "unnamed_columns", "decimal_comma_columns",
                                      "question_marks_as_missing")
                 if k in info},
        "columns": columns,
        "target_candidates": target_candidates(frame, columns),
        "target": target_analysis(frame, target, kinds, task_type) if target is not None else None,
    }
    profile["issues"] = find_issues(profile)
    return profile


# --- compact summary for the agent ------------------------------------------------------------

SUMMARY_MAX_CHARS = 7000  # about 2,300 tokens at agents/llm.py's 3 characters per token: a third of
                          # what num_ctx 8192 leaves after the 1,024-token reply


def _column_line(c: dict) -> str:
    kind = c["final_kind"] + (f" (inferred {c['inferred_kind']})" if c["final_kind"] != c["inferred_kind"] else "")
    parts = [f"{_short(c['name'])} | {kind} | missing {c['missing_rate']:.1%} | {c['unique']} distinct"]
    if c.get("numeric"):
        s = c["numeric"]
        parts.append(f"range {s['min']}..{s['max']}, mean {s['mean']}, median {s['median']}")
    elif c.get("top_values"):
        parts.append("top " + ", ".join(f"{v['value']} ({v['count']})" for v in c["top_values"][:3]))
    if c["flags"]:
        parts.append("flags " + ",".join(c["flags"]))
    return "- " + " | ".join(parts)


GROUP_ISSUES = 3  # more issues than this of one kind and severity become one line


def _issue_lines(issues: list[dict]) -> list[str]:
    """One line per issue, except that many issues of one kind (say, outliers in 18
    columns) become one line naming the columns; the order stays most important first."""
    groups: dict[tuple, list[dict]] = {}
    for issue in issues:
        groups.setdefault((issue["severity"], issue["code"]), []).append(issue)
    lines, done = [], set()
    for issue in issues:
        key = (issue["severity"], issue["code"])
        group = groups[key]
        if len(group) <= GROUP_ISSUES or not all(i["column"] for i in group):
            lines.append(f"- [{issue['severity']}] {issue['message']}")
        elif key not in done:
            done.add(key)
            names = ", ".join(_short(i["column"]) for i in group[:12]) + (", ..." if len(group) > 12 else "")
            lines.append(f"- [{issue['severity']}] {issue['code'].replace('_', ' ')} in {len(group)} columns: {names} "
                         f"(e.g. {group[0]['message']})")
    return lines


def summarize(profile: dict, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """The profile as short text within max_chars: dataset line, target, issues (most
    important first; many of one kind on one line), target candidates, then one line per
    column (columns with issues first). What does not fit is counted in a closing line,
    never cut mid-line."""
    data = profile["dataset"]
    head = [f"Dataset {data['name'] or '(unnamed)'}: {data['rows']} rows, {data['columns']} columns, "
            f"{data['duplicate_rows']} duplicate rows, {data['missing_share']:.1%} of cells missing. "
            "Kinds: " + ", ".join(f"{k} {n}" for k, n in data["kinds"].items()) + "." +
            (" Retyped by the person: " + ", ".join(f"{_short(c)} {r['from']}->{r['to']}"
                                                   for c, r in data["retyped"].items()) + "." if data["retyped"] else "")]
    target = profile.get("target")
    if target:
        chosen = target["task_type"] != target["inferred_task_type"]
        line = (f"Target {target['column']}: {target['task_type']}" +
                (f" (chosen by the person; detected {target['inferred_task_type']}: {target['rule']})" if chosen
                 else f" ({target['rule']})"))
        if target.get("class_counts"):
            line += "; classes " + ", ".join(f"{c['value']} {c['share']:.1%}" for c in target["class_counts"][:10])
        elif target.get("distribution"):
            d = target["distribution"]
            line += f"; range {d['min']}..{d['max']}, mean {d['mean']}, median {d['median']}, skew {d['skew']}"
        if target["alternatives"]:
            line += f"; also possible: {', '.join(target['alternatives'])}"
        head.append(line + ".")
    sections = [("Issues (most important first):", _issue_lines(profile["issues"]))]
    if not target:
        sections.append(("Target candidates:", [f"- {c['column']} ({c['task_type']}): {', '.join(c['signals'])}"
                                                for c in profile["target_candidates"]]))
    with_issues = {i["column"] for i in profile["issues"] if i["column"]}
    ordered = ([c for c in profile["columns"] if c["name"] in with_issues]
               + [c for c in profile["columns"] if c["name"] not in with_issues])
    sections.append(("Columns (name | kind | missing | distinct | details):", [_column_line(c) for c in ordered]))

    reserve = 120  # room for the closing line
    lines, used, left_out = [], 0, {}
    for line in head:
        line = line[: max_chars - reserve]
        lines.append(line)
        used += len(line) + 1
    for title, items in sections:
        if not items:
            continue
        if used + len(title) + 1 > max_chars - reserve:
            left_out[title.split(" ")[0].rstrip(":")] = len(items)
            continue
        lines.append(title)
        used += len(title) + 1
        for k, item in enumerate(items):
            if used + len(item) + 1 > max_chars - reserve:
                left_out[title.split(" ")[0].rstrip(":")] = len(items) - k
                break
            lines.append(item)
            used += len(item) + 1
    if left_out:
        lines.append("Not shown (size limit): " + ", ".join(f"{n} more {what.lower()}" for what, n in left_out.items())
                     + ".")
    return "\n".join(lines)
