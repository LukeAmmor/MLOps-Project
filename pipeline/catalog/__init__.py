"""The tool catalog: everything the pipeline may execute (EXECUTE stage). An agent may only
recommend tools from here, with typed parameters; a person approves; the code below
validates the parameters again and runs the tool. Nothing outside the catalog runs.

    from pipeline import catalog
    catalog.describe("impute")                       # name, plain description, parameter schema
    params = catalog.validate("impute", {"strategy": "median", "columns": ["age"]}, profile=profile)
    catalog.for_task("regression", kind="model")     # the tools that apply

Kinds of tools (files):
  row_operation  (row_ops.py)     applied to the full table before the split
  split          (row_ops.py)     train/test split, stratified for classification, seed 2026
  transform      (transforms.py)  fitted steps inside the scikit-learn Pipeline (train rows only)
  model          (models.py)      the estimators per task type, and the Dummy baselines
  metric         (metrics.py)     the scores per task type
  action         (actions.py)     step choices: the target, the cleaning plan, train, approve, register,
                                  finish, stop

Each tool has a name, a plain-language description (the agent reads it), parameters as a
pydantic model with types and allowed ranges (strict: a wrong type, an unknown name or a
value out of range is refused), and, when a profile is given, checks against the data
(the columns exist, have the right kind, are not the target). A column's kind is always its
final_kind in the profile: the inferred kind, or the person's retyping at the ingest step.
"""
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from pipeline.profiling import MAX_CATEGORIES

TASKS = frozenset({"binary", "multiclass", "regression"})
TOOL_KINDS = ("row_operation", "split", "transform", "model", "metric", "action")


class CatalogError(ValueError):
    """A tool name or its parameters were refused. The message says why, in plain words."""


class Params(BaseModel):
    """Base of every tool's parameters: no unknown names, no type coercion, immutable."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _null_means_empty(cls, data):
        """null for an optional list or mapping parameter (default empty) means empty: an LLM
        often writes null for "none" (seen live in Block L: "kinds": null). A required list
        stays required."""
        if not isinstance(data, dict):
            return data
        empty = {name: f.default_factory for name, f in cls.model_fields.items() if f.default_factory in (list, dict)}
        return {k: (empty[k]() if v is None and k in empty else v) for k, v in data.items()}


@dataclass(frozen=True)
class Tool:
    name: str
    kind: str
    description: str
    params: type[Params]
    tasks: frozenset = TASKS
    check: Callable | None = None   # check(params, profile) -> list of problems, with the data
    extra: dict = field(default_factory=dict)


CATALOG: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    if tool.name in CATALOG:
        raise ValueError(f"tool {tool.name} registered twice")
    if tool.kind not in TOOL_KINDS or not tool.tasks <= TASKS:
        raise ValueError(f"tool {tool.name}: bad kind or tasks")
    CATALOG[tool.name] = tool
    return tool


def get(name: str) -> Tool:
    try:
        return CATALOG[name]
    except (KeyError, TypeError):
        raise CatalogError(f"{name!r} is not a tool of the catalog (unsupported request)") from None


def _plain(error: ValidationError) -> str:
    parts = []
    for e in error.errors():
        where = ".".join(str(x) for x in e["loc"]) or "parameters"
        parts.append(f"{where}: {e['msg']}")
    return "; ".join(parts)


def validate(name: str, params: dict | None = None, *, profile: dict | None = None,
             task_type: str | None = None) -> Params:
    """The tool's parameters, validated (types, ranges, then the data if a profile is
    given, then the task type if given). Raises CatalogError with every problem found."""
    tool = get(name)
    try:
        validated = tool.params.model_validate(params or {})
    except ValidationError as e:
        raise CatalogError(f"{name}: {_plain(e)}") from None
    if task_type is not None and task_type not in tool.tasks:
        raise CatalogError(f"{name} does not apply to a {task_type} task (it applies to {sorted(tool.tasks)})")
    if profile is not None and tool.check is not None:
        problems = tool.check(validated, profile)
        if problems:
            raise CatalogError(f"{name}: " + "; ".join(problems))
    return validated


KEPT = ("type", "enum", "minimum", "maximum", "exclusiveMinimum", "default", "description", "items", "anyOf",
        "minItems", "const", "properties", "required")


def _compact(prop, defs: dict):
    """A schema entry with only the keys above, and every $ref replaced by its definition, so
    each tool's schema stands alone (pydantic puts nested models in $defs)."""
    if isinstance(prop, list):
        return [_compact(p, defs) for p in prop]
    if not isinstance(prop, dict):
        return prop
    if "$ref" in prop:
        return _compact(defs[prop["$ref"].split("/")[-1]], defs)
    out = {}
    for k in KEPT:
        if k not in prop:
            continue
        if k == "properties":
            out[k] = {name: _compact(v, defs) for name, v in prop[k].items()}
        elif k in ("items", "anyOf"):
            out[k] = _compact(prop[k], defs)
        else:
            out[k] = prop[k]
    if isinstance(prop.get("additionalProperties"), dict):   # a mapping: the type of its values
        out["additionalProperties"] = _compact(prop["additionalProperties"], defs)
    return out


def _schema(params: type[Params]) -> dict:
    """The parameters as the agent sees them: type, allowed values or range, default, meaning."""
    schema = params.model_json_schema()
    defs = schema.get("$defs", {})
    properties = {pname: _compact(prop, defs) for pname, prop in schema.get("properties", {}).items()}
    return {"type": "object", "properties": properties, "required": schema.get("required", []),
            "additionalProperties": False}


def describe(name: str) -> dict:
    tool = get(name)
    return {"name": tool.name, "kind": tool.kind, "description": tool.description, "tasks": sorted(tool.tasks),
            "parameters": _schema(tool.params)}


def for_task(task_type: str, kind: str | None = None) -> list[str]:
    """Names of the tools that apply to a task type (optionally of one kind), in catalog order."""
    if task_type not in TASKS:
        raise CatalogError(f"unknown task type {task_type!r}")
    return [t.name for t in CATALOG.values() if task_type in t.tasks and (kind is None or t.kind == kind)]


# --- checks against the profile, shared by the tools -------------------------------------------

def columns_of(profile: dict) -> dict[str, dict]:
    return {c["name"]: c for c in profile["columns"]}


def target_of(profile: dict) -> str | None:
    return (profile.get("target") or {}).get("column")


def kind_of(column: dict) -> str:
    """The kind every tool works with: the person's retyping if any, else the inferred kind."""
    return column["final_kind"]


MAX_CODES = MAX_CATEGORIES  # as many distinct values as a categorical column may have


def is_code_column(column: dict) -> bool:
    """A numeric column of whole numbers with few distinct values (e.g. 1 to 6 for a level of
    education): a set of labels written as numbers, which the encoders accept."""
    stats = column.get("numeric") or {}
    return kind_of(column) == "numeric" and bool(stats.get("whole_numbers")) and column["unique"] <= MAX_CODES


def boolean_numbers(column: dict) -> dict | None:
    """How a boolean column is read as 1/0 when it is not encoded: {value as seen: 1 or 0}, from
    the values the profile lists, when they are one yes/no pair (tools/model_file.py
    BOOLEAN_NUMBERS, letter case ignored); None when the column is not boolean or its two values are
    another pair (a column the person retyped to boolean, e.g. M/F), which must be encoded."""
    from tools.model_file import BOOLEAN_NUMBERS

    if kind_of(column) != "boolean":
        return None
    seen = [str(v["value"]) for v in column.get("top_values") or []]
    numbers = {v: BOOLEAN_NUMBERS.get(v.strip().lower()) for v in seen}
    if not seen or None in numbers.values() or set(numbers.values()) != {0.0, 1.0}:
        return None
    return {v: int(n) for v, n in numbers.items()}



def check_columns(columns, profile: dict, kinds: set[str] | None = None, what: str = "",
                  also=None) -> list[str]:
    """Problems with a list of column names: unknown, the target, or of a kind not allowed.
    also(column) -> bool accepts a column of another kind (e.g. numeric codes for encoding)."""
    known = columns_of(profile)
    problems = []
    unknown = [c for c in columns if c not in known]
    if unknown:
        problems.append(f"unknown columns {unknown}")
    if target_of(profile) in columns:
        problems.append(f"{target_of(profile)} is the target, not a feature")
    if kinds is not None:
        wrong = [f"{c} ({kind_of(known[c])})" for c in columns
                 if c in known and kind_of(known[c]) not in kinds and not (also and also(known[c]))]
        if wrong:
            problems.append(f"{what or 'this step'} works only on {'/'.join(sorted(kinds))} columns, not {wrong}")
    return problems


# Registration: importing the modules adds their tools, in this order.
from pipeline.catalog import row_ops, transforms, models, metrics, actions  # noqa: E402,F401
