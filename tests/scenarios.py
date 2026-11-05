"""Test-only helpers for the credit-dataset tools that are kept until Phase 7 makes them
generic (tools/data.py, tools/quality_gate.py, tools/training.py): the canonical column
list and the five fault scenarios, applied with their real parameters from
experiments/datasets.yaml (mounted read-only into the unit-tests container).

Moved here from experiments/prepare_datasets.py and experiments/fault_generator.py when
Phase 6 Block 1 deleted those scripts (they are kept at tag classic-final). Same code,
without the parts that read or write storage. Deleted with the gate rewrite (Block L).

    faulty = apply_scenario(credit_table(2000), load_config()["scenarios"]["fault-duplicates"],
                            "default_next_month", "sex")
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "experiments" / "datasets.yaml"

# Column names of the canonical credit table (experiments/prepare_datasets.py RAW_TO_CANONICAL).
CANONICAL_COLUMNS = (
    ["id", "limit_bal", "sex", "education", "marriage", "age"]
    + [f"pay_{i}" for i in range(1, 7)]
    + [f"bill_amt{i}" for i in range(1, 7)]
    + [f"pay_amt{i}" for i in range(1, 7)]
    + ["default_next_month"]
)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order (by id, stable), so equal data gives equal bytes."""
    return df.sort_values("id", kind="stable").reset_index(drop=True)


def _pick(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """k distinct row positions out of n, sorted (deterministic for a given rng state)."""
    return np.sort(rng.choice(n, size=k, replace=False))


def missing_values(df, *, columns: list[str], fraction: float, seed: int, **_) -> pd.DataFrame:
    """Blank out `fraction` of the rows in each column, independently per column."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    k = round(fraction * len(df))
    for column in columns:
        out[column] = out[column].astype("Int64")  # nullable integer keeps the type readable
        out.iloc[_pick(rng, len(df), k), out.columns.get_loc(column)] = pd.NA
    return out


def duplicates(df, *, fraction: float, seed: int, **_) -> pd.DataFrame:
    """Append exact copies of `fraction` of the rows (same id included)."""
    rng = np.random.default_rng(seed)
    copies = df.iloc[_pick(rng, len(df), round(fraction * len(df)))]
    return sort_rows(pd.concat([df, copies], ignore_index=True))


def schema_change(df, *, rename: dict[str, str], drop: list[str], **_) -> pd.DataFrame:
    """Rename and drop columns (no randomness)."""
    missing = (set(rename) | set(drop)) - set(df.columns)
    if missing:
        raise ValueError(f"schema_change: unknown columns {sorted(missing)}")
    return df.drop(columns=drop).rename(columns=rename)


def label_shift(df, *, target: str, positive_rate: float, seed: int, **_) -> pd.DataFrame:
    """Prior shift: keep every positive, sample negatives so positives make `positive_rate`."""
    rng = np.random.default_rng(seed)
    positives = df[df[target] == 1]
    negatives = df[df[target] == 0]
    n_neg = round(len(positives) * (1 - positive_rate) / positive_rate)
    if n_neg > len(negatives):
        raise ValueError(f"label_shift: needs {n_neg} negatives, only {len(negatives)} available")
    kept = negatives.iloc[_pick(rng, len(negatives), n_neg)]
    return sort_rows(pd.concat([positives, kept]))


def biased_sample(df, *, sensitive: str, group: int, keep_fraction: float, seed: int, **_) -> pd.DataFrame:
    """Under-represent one group: keep only `keep_fraction` of its rows, all others intact."""
    rng = np.random.default_rng(seed)
    members = df[df[sensitive] == group]
    kept = members.iloc[_pick(rng, len(members), round(keep_fraction * len(members)))]
    return sort_rows(pd.concat([df[df[sensitive] != group], kept]))


FAULTS = {
    "missing_values": missing_values,
    "duplicates": duplicates,
    "schema_change": schema_change,
    "label_shift": label_shift,
    "biased_sample": biased_sample,
}


def apply_scenario(base: pd.DataFrame, spec: dict, target: str, sensitive: str) -> pd.DataFrame:
    params = {k: v for k, v in spec.items() if k not in ("kind", "upload_id")}
    return FAULTS[spec["kind"]](base, target=target, sensitive=sensitive, **params)
