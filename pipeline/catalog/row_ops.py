"""Row operations, applied to the full table BEFORE the split (they look at no target
statistics, so they leak nothing), and the train/test split itself.

    frame, report = apply("drop_duplicates", {}, frame)
    frame, report = apply("drop_missing_target", {"target": "price"}, frame, task_type="regression")
    train, test, report = split(frame, target="price", task_type="regression", test_size=0.2)
"""
import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.model_selection import train_test_split

from pipeline.catalog import CatalogError, Params, Tool, columns_of, register, validate

SEED = 2026  # CLAUDE.md: split seed


class NoParams(Params):
    pass


class DropMissingTargetParams(Params):
    target: str = Field(min_length=1, description="the target column")


class SplitParams(Params):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5,
                             description="share of rows kept apart for the final evaluation")


def _check_target(params: DropMissingTargetParams, profile: dict) -> list[str]:
    if params.target not in columns_of(profile):
        return [f"unknown column {params.target!r}"]
    return []


def _check_split(params: SplitParams, profile: dict) -> list[str]:
    rows = profile["dataset"]["rows"]
    if round(rows * params.test_size) < 2 or rows - round(rows * params.test_size) < 2:
        return [f"{rows} rows are too few for a test share of {params.test_size}"]
    return []


register(Tool(
    "drop_duplicates", "row_operation",
    "Remove rows that are exact copies of an earlier row (every column equal, the target included); "
    "the first copy is kept. Use when the profile reports duplicate rows: copies would be counted twice "
    "in training and could appear in both the training and the test rows.",
    NoParams))
register(Tool(
    "drop_missing_target", "row_operation",
    "Remove the rows whose target value is missing: a row without a target cannot be used to train or to "
    "evaluate. For a regression target, rows whose target is not a number are removed too. Needed whenever "
    "the profile reports missing target values (or, for regression, a target mixing numbers and text).",
    DropMissingTargetParams, check=_check_target))
register(Tool(
    "split", "split",
    "Split the rows into training rows and test rows, once, with a fixed seed (2026). For classification "
    "the split keeps the class shares equal in both parts (stratified). Every fitted step learns from the "
    "training rows only; the test rows are used only for the final scores. test_size is the share kept "
    "for testing (default 0.2).",
    SplitParams, check=_check_split))


def apply(name: str, params: dict, frame: pd.DataFrame, task_type: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Run a row operation on the full table: (new table, what it removed and why).
    task_type: the task type chosen at the ingest step (drop_missing_target needs it: for
    regression it also removes targets that are not numbers). It is a fact of the run, not a
    parameter the agent or the person sets here."""
    validated = validate(name, params)
    reasons = {}
    if name == "drop_duplicates":
        keep = ~frame.duplicated(keep="first")
        reasons["duplicate"] = int((~keep).sum())
    elif name == "drop_missing_target":
        if validated.target not in frame.columns:
            raise CatalogError(f"{name}: unknown column {validated.target!r}")
        if task_type not in ("binary", "multiclass", "regression"):
            raise CatalogError(f"{name}: the task type is needed (binary, multiclass or regression)")
        y = frame[validated.target]
        missing = y.isna()
        reasons["missing"] = int(missing.sum())
        keep = ~missing
        if task_type == "regression":
            numbers = pd.to_numeric(y, errors="coerce").astype("float64")
            not_number = ~missing & ~np.isfinite(numbers)
            reasons["not_a_number"] = int(not_number.sum())
            keep &= ~not_number
    else:
        raise CatalogError(f"{name} is not a row operation")
    out = frame[keep].reset_index(drop=True)
    return out, {"tool": name, "params": validated.model_dump(), "rows_before": int(len(frame)),
                 "rows_after": int(len(out)), "rows_removed": int(len(frame) - len(out)),
                 "removed_by_reason": reasons}


def split(frame: pd.DataFrame, *, target: str, task_type: str, test_size: float = 0.2):
    """(train, test, report). Stratified on the target for classification; seed 2026."""
    validated = validate("split", {"test_size": test_size})
    if frame[target].isna().any():
        raise CatalogError("split: the target has missing values: drop those rows first (drop_missing_target)")
    stratify = frame[target] if task_type in ("binary", "multiclass") else None
    if stratify is not None and stratify.value_counts().min() < 2:
        raise CatalogError("split: a class has a single row, so a stratified split is impossible")
    try:
        train, test = train_test_split(frame, test_size=validated.test_size, random_state=SEED, stratify=stratify)
    except ValueError as e:
        raise CatalogError(f"split: {e}") from None
    report = {"tool": "split", "params": validated.model_dump(), "seed": SEED, "stratified": stratify is not None,
              "train_rows": int(len(train)), "test_rows": int(len(test))}
    return train.reset_index(drop=True), test.reset_index(drop=True), report
