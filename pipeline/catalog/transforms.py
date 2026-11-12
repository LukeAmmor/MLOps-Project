"""Fitted transforms: steps inside the scikit-learn Pipeline, so they learn from the training
rows only (fit) and the same learned values are applied to the test rows and in serving.

    prep = build_preprocessor(profile, [{"tool": "impute", "params": {...}}, ...])

How a cleaning plan becomes one preprocessor (build_preprocessor):
  - Kinds are the profile's final_kind (the person may retype a column at the ingest step).
  - TypeCaster first: the kept feature columns, numeric ones as floats, others as text
    (tools/model_file.py). Dropped columns (drop_columns) are simply not kept, and ID columns
    are dropped unless the person retyped them at the ingest step.
  - Each kept column goes through its transforms in a fixed order, whatever order they were
    chosen in: impute, then clip_outliers, then scale, then encode. Columns with the same
    chain share one sub-pipeline of a ColumnTransformer.
  - Numeric columns of whole numbers with at most 50 distinct values (codes such as 1 to 6)
    may be encoded: they stay numbers, and the encoder treats each value as a label.
  - A boolean column that is not encoded is read as 1/0 (BooleanReader, last in its chain, after
    an impute): 0/1 stays 0/1, and true/false, yes/no, y/n, t/f (any letter case) become 1/0
    (catalog.boolean_numbers says how each column's values map; the cleaning facts list it).
    Encoding it stays allowed. A column retyped to boolean whose two values are another pair
    (e.g. M/F) has no 1/0 reading, so it must be encoded or dropped.
  - The plan is refused (CatalogError) when it cannot work: a column both dropped and
    transformed, a column given the same tool twice, a categorical or text column (or a boolean
    with no 1/0 reading) kept without encoding (a model needs numbers), a boolean read as 1/0
    imputed with a constant that is not one of its values, a date or constant column kept (drop
    it), an encoded column also clipped or scaled, or imputed with a mean or median (not a label).
"""
from typing import Literal

from pydantic import Field, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from pipeline.catalog import (
    CatalogError,
    Params,
    Tool,
    boolean_numbers,
    check_columns,
    columns_of,
    is_code_column,
    kind_of,
    register,
    target_of,
    validate,
)
from tools.model_file import BooleanReader, BooleanValueError, OutlierClipper, TypeCaster, read_boolean

NUMERIC = {"numeric"}
LABELS = {"categorical", "boolean"}
ORDER = ("impute", "clip_outliers", "scale", "encode")
MUST_DROP = {"datetime", "constant"}   # kept only if the person drops them explicitly; id: dropped automatically


class Columns(Params):
    columns: list[str] = Field(min_length=1, description="the columns this step applies to")

    @model_validator(mode="after")
    def _distinct(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("a column is listed twice")
        return self


class ImputeParams(Columns):
    strategy: Literal["mean", "median", "most_frequent", "constant"] = Field(
        description="mean or median (numeric columns), most_frequent (any), constant (fill_value)")
    fill_value: float | str | None = Field(default=None, description="the value to fill in, only for constant")

    @model_validator(mode="after")
    def _fill(self):
        if (self.strategy == "constant") != (self.fill_value is not None):
            raise ValueError("fill_value is required for strategy constant, and only for it")
        return self


class ClipParams(Columns):
    method: Literal["iqr", "quantiles"] = Field(default="iqr", description="iqr: Q1/Q3 -/+ factor x IQR; "
                                                                             "quantiles: the two quantiles")
    factor: float = Field(default=1.5, ge=0.5, le=10, description="IQR multiplier (method iqr)")
    lower_quantile: float = Field(default=0.01, ge=0, le=0.25, description="lower bound (method quantiles)")
    upper_quantile: float = Field(default=0.99, ge=0.75, le=1, description="upper bound (method quantiles)")


class EncodeParams(Columns):
    method: Literal["onehot", "ordinal"] = Field(description="onehot: one 0/1 column per category; ordinal: "
                                                             "one integer per category")


class ScaleParams(Columns):
    method: Literal["standard", "minmax", "none"] = Field(description="standard: mean 0, std 1; minmax: 0 to 1; "
                                                                      "none: unchanged")


def _check_impute(p: ImputeParams, profile: dict) -> list[str]:
    allowed = NUMERIC if p.strategy in ("mean", "median") else NUMERIC | LABELS | {"text"}
    problems = check_columns(p.columns, profile, allowed, f"strategy {p.strategy}")
    if p.strategy == "constant" and not problems:
        kinds = {kind_of(columns_of(profile)[c]) for c in p.columns}
        number = isinstance(p.fill_value, (int, float))
        if kinds & NUMERIC and kinds - NUMERIC:
            problems.append("one constant cannot fill both numeric and text columns: use two impute steps")
        elif kinds <= NUMERIC and not number:
            problems.append("numeric columns need a number as fill_value")
        elif not kinds & NUMERIC and number:
            problems.append("text columns need a text fill_value"
                            + (' (for a 0/1 boolean, write "0" or "1")' if "boolean" in kinds else ""))
    return problems


register(Tool(
    "impute", "transform",
    "Fill missing values in the given columns with a value learned from the training rows: the mean or "
    "median (numeric columns), the most frequent value (any column), or a constant you choose. Needed for "
    "models that cannot handle missing values (logistic regression, ridge).",
    ImputeParams, check=_check_impute))
register(Tool(
    "clip_outliers", "transform",
    "Limit extreme values of numeric columns to bounds learned from the training rows: with iqr, Q1 - "
    "factor x IQR and Q3 + factor x IQR (factor 1.5 is the usual outlier rule); with quantiles, the "
    "lower and upper quantiles. Values are capped, rows are kept. Useful for linear models; tree models "
    "rarely need it.",
    ClipParams, check=lambda p, profile: check_columns(p.columns, profile, NUMERIC, "clip_outliers")))
register(Tool(
    "encode", "transform",
    "Turn categorical, boolean or text columns, or numeric codes (whole numbers with at most 50 distinct "
    "values, e.g. 1 to 6 for a level), into numbers a model reads as labels (a boolean column that is not "
    "encoded is read as 1/0 without this step). onehot makes one 0/1 column per "
    "category (categories unseen in training become all zeros); best for few categories. ordinal gives each "
    "category an integer (unseen ones get -1, missing ones -2); compact, suits tree models and many categories.",
    EncodeParams, check=lambda p, profile: (
        check_columns(p.columns, profile, LABELS | ({"text"} if p.method == "ordinal" else set()),
                      f"encode {p.method}", also=is_code_column))))
register(Tool(
    "scale", "transform",
    "Rescale numeric columns with values learned from the training rows: standard (mean 0, standard "
    "deviation 1) or minmax (0 to 1), or none. Helps logistic regression and ridge; tree models do not "
    "need it.",
    ScaleParams, check=lambda p, profile: check_columns(p.columns, profile, NUMERIC, "scale")))
register(Tool(
    "drop_columns", "transform",
    "Leave columns out of the model: identifiers, constant columns, dates, free text, columns suspected of "
    "leaking the target, or any column the approver does not want used.",
    Columns, check=lambda p, profile: check_columns(p.columns, profile)))


def _step(tool: str, params: Params):
    if tool == "impute":
        return SimpleImputer(strategy=params.strategy, fill_value=params.fill_value)
    if tool == "clip_outliers":
        return OutlierClipper(method=params.method, factor=params.factor, lower_quantile=params.lower_quantile,
                              upper_quantile=params.upper_quantile)
    if tool == "scale":
        return {"standard": StandardScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}[params.method]
    if tool == "encode":
        if params.method == "onehot":
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)
    raise CatalogError(f"{tool} is not a fitted transform")


def plan_columns(profile: dict, plan: list[dict]) -> tuple[list[tuple[str, Params]], dict, list[str]]:
    """Validate a cleaning plan against the profile: (validated steps, {column: chain}, ID
    columns dropped automatically). Every problem is reported at once."""
    target = target_of(profile)
    if target is None:
        raise CatalogError("choose the target before the cleaning plan")
    steps, problems = [], []
    for item in plan:
        tool = item.get("tool")
        try:
            if tool not in ("impute", "clip_outliers", "scale", "encode", "drop_columns"):
                raise CatalogError(f"{tool!r} is not a fitted transform of the catalog")
            steps.append((tool, validate(tool, item.get("params"), profile=profile)))
        except CatalogError as e:
            problems.append(str(e))
    if problems:
        raise CatalogError("; ".join(problems))
    dropped = {c for tool, p in steps if tool == "drop_columns" for c in p.columns}
    ids = [c["name"] for c in profile["columns"]
           if kind_of(c) == "id" and c["name"] != target and c["name"] not in dropped]
    chains: dict[str, list] = {c["name"]: [] for c in profile["columns"] if c["name"] != target and
                               c["name"] not in dropped and c["name"] not in ids}
    for tool, p in steps:
        if tool == "drop_columns":
            continue
        for c in p.columns:
            if c in dropped:
                problems.append(f"{c} is dropped and also given {tool}")
            elif any(t == tool for t, _ in chains[c]):
                problems.append(f"{c} is given {tool} twice")
            else:
                chains[c].append((tool, p))
    kinds = {c["name"]: kind_of(c) for c in profile["columns"]}
    columns = columns_of(profile)
    for c, chain in chains.items():
        tools = {t: p for t, p in chain}
        if kinds[c] in MUST_DROP:
            problems.append(f"{c} ({kinds[c]}) must be dropped: the models cannot use it as it is")
        elif kinds[c] == "boolean" and "encode" not in tools:
            if boolean_numbers(columns[c]) is None:
                seen = "/".join(str(v["value"]) for v in columns[c].get("top_values") or [])
                problems.append(f"{c} (boolean) must be encoded or dropped: its values {seen} are not a yes/no pair "
                                "(1/0, true/false, yes/no, y/n, t/f), so it cannot be read as 1/0")
            elif "impute" in tools and tools["impute"].strategy == "constant":
                try:
                    read_boolean(tools["impute"].fill_value, c)
                except BooleanValueError:
                    problems.append(f"{c} is read as 1/0, so a constant fill_value must be one of its values or "
                                    f"1/0, not {tools['impute'].fill_value!r}")
        elif kinds[c] in LABELS | {"text"} and "encode" not in tools:
            problems.append(f"{c} ({kinds[c]}) must be encoded or dropped: a model needs numbers")
        if "encode" in tools:
            numeric_steps = sorted({"clip_outliers", "scale"} & set(tools))
            if numeric_steps:
                problems.append(f"{c} is encoded (its values are labels), so it cannot also be given "
                                f"{' and '.join(numeric_steps)}")
            if "impute" in tools and tools["impute"].strategy in ("mean", "median"):
                problems.append(f"{c} is encoded (its values are labels): impute it with most_frequent or "
                                f"constant, not {tools['impute'].strategy}")
    if not chains:
        problems.append("every feature column is dropped: nothing left to learn from")
    if problems:
        raise CatalogError("cleaning plan refused: " + "; ".join(problems))
    for c in chains:
        chains[c].sort(key=lambda tp: ORDER.index(tp[0]))
    return steps, chains, ids


def read_as_numbers(profile: dict, chains: dict) -> dict[str, dict]:
    """{column: {value: 1 or 0}} for the boolean columns the plan keeps without encoding: the model
    reads them as 1/0 (plan_columns has refused any without a 1/0 reading)."""
    columns = columns_of(profile)
    return {c: boolean_numbers(columns[c]) for c, chain in chains.items()
            if kind_of(columns[c]) == "boolean" and all(t != "encode" for t, _ in chain)}


def build_preprocessor(profile: dict, plan: list[dict]) -> tuple[TypeCaster, ColumnTransformer, dict]:
    """(caster, column transformer, chains) for a validated plan (see the module docstring)."""
    _, chains, _ = plan_columns(profile, plan)
    kinds = {c["name"]: kind_of(c) for c in profile["columns"]}
    numeric = tuple(c for c in chains if kinds[c] == "numeric")
    caster = TypeCaster(numeric=numeric, categorical=tuple(c for c in chains if kinds[c] != "numeric"))
    read = read_as_numbers(profile, chains)
    groups: dict[tuple, tuple[list, list]] = {}
    for column, chain in chains.items():
        key = (repr([(t, p.model_dump(exclude={"columns"})) for t, p in chain]), column in read)
        groups.setdefault(key, (chain, []))[1].append(column)
    transformers = []
    for i, ((_, as_number), (chain, columns)) in enumerate(groups.items()):
        steps = [(tool, _step(tool, p)) for tool, p in chain]
        if as_number:   # a boolean kept without encoding: read as 1/0, after any impute
            steps.append(("as_number", BooleanReader(columns=tuple(columns))))
        transformers.append((f"group{i}", Pipeline(steps) if steps else "passthrough", columns))
    return caster, ColumnTransformer(transformers, remainder="drop"), chains
