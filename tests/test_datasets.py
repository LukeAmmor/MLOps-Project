"""Unit tests (no network) for the dataset preparation and the fault generator.

Synthetic data shaped like the UCI table; scenario parameters are the real ones
from experiments/datasets.yaml, so a config change that breaks a scenario's
intent fails here.
"""
import numpy as np
import pandas as pd
import pytest

from experiments.fault_generator import FAULTS, apply_scenario
from experiments.prepare_datasets import (
    CANONICAL_COLUMNS,
    RAW_TO_CANONICAL,
    load_config,
    make_versions,
    split_holdout,
    to_canonical,
)
from tools.datasets import read_parquet_bytes, to_parquet_bytes

CFG = load_config()
TARGET, SENSITIVE = CFG["target"], CFG["sensitive_feature"]
N = 3000


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({col: rng.integers(-2, 9, N) for col in RAW_TO_CANONICAL})
    df["ID"] = rng.permutation(np.arange(1, N + 1))  # unsorted, like an arbitrary upload
    df["SEX"] = rng.choice([1, 2], N, p=[0.4, 0.6])
    df["LIMIT_BAL"] = rng.integers(10_000, 800_000, N)
    df["AGE"] = rng.integers(21, 79, N)
    df["default payment next month"] = rng.choice([0, 1], N, p=[0.78, 0.22])
    return df


@pytest.fixture(scope="module")
def canonical(raw) -> pd.DataFrame:
    return to_canonical(raw)


@pytest.fixture(scope="module")
def v2(canonical) -> pd.DataFrame:
    ref = CFG["reference"]
    _, pool = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"])
    return make_versions(pool, CFG["versions"]["v1"]["fraction_of_pool"], TARGET, CFG["versions"]["seed"])["v2"]


# --- canonical conversion ----------------------------------------------------------

def test_canonical_is_lossless_typed_and_ordered(raw, canonical):
    assert list(canonical.columns) == CANONICAL_COLUMNS
    assert (canonical.dtypes == "int64").all()
    assert canonical["id"].is_monotonic_increasing
    by_id = raw.sort_values("ID").reset_index(drop=True)
    for raw_col, col in RAW_TO_CANONICAL.items():
        assert (by_id[raw_col].to_numpy() == canonical[col].to_numpy()).all(), col


def test_canonical_rejects_unexpected_schema_and_missing_values(raw):
    with pytest.raises(ValueError, match="unexpected raw columns"):
        to_canonical(raw.drop(columns=["AGE"]))
    with_gap = raw.astype("float64")
    with_gap.loc[0, "AGE"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        to_canonical(with_gap)


# --- holdout and versions ----------------------------------------------------------

def test_holdout_is_disjoint_stratified_and_deterministic(canonical):
    ref = CFG["reference"]
    holdout, pool = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"])
    assert len(holdout) == round(ref["holdout_fraction"] * N)
    assert set(holdout["id"]).isdisjoint(pool["id"])
    assert set(holdout["id"]) | set(pool["id"]) == set(canonical["id"])
    for col in ref["stratify"]:  # stratified: same class balance and SEX mix as the whole table
        assert holdout[col].mean() == pytest.approx(canonical[col].mean(), abs=0.01)
    again, _ = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"])
    other, _ = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"] + 1)
    assert again["id"].tolist() == holdout["id"].tolist()
    assert other["id"].tolist() != holdout["id"].tolist()


def test_v2_is_v1_plus_new_rows(canonical):
    ref = CFG["reference"]
    _, pool = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"])
    versions = make_versions(pool, CFG["versions"]["v1"]["fraction_of_pool"], TARGET, CFG["versions"]["seed"])
    v1, v2 = versions["v1"], versions["v2"]
    assert set(v1["id"]) < set(v2["id"])
    assert len(v1) == round(CFG["versions"]["v1"]["fraction_of_pool"] * len(pool))
    pd.testing.assert_frame_equal(v2, pool)
    assert v1[TARGET].mean() == pytest.approx(pool[TARGET].mean(), abs=0.01)


def test_parquet_bytes_are_deterministic(canonical):
    first, second = to_parquet_bytes(canonical), to_parquet_bytes(canonical.copy())
    assert first == second
    pd.testing.assert_frame_equal(read_parquet_bytes(first), canonical)


# --- fault scenarios (real parameters from datasets.yaml) ----------------------------

SCENARIOS = CFG["scenarios"]


def run(name: str, base: pd.DataFrame) -> pd.DataFrame:
    return apply_scenario(base, SCENARIOS[name], TARGET, SENSITIVE)


def test_every_scenario_kind_exists_and_upload_ids_are_unique():
    assert {s["kind"] for s in SCENARIOS.values()} <= set(FAULTS)
    ids = [v["upload_id"] for k, v in CFG["versions"].items() if k != "seed"]
    ids += [s["upload_id"] for s in SCENARIOS.values()]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenarios_are_deterministic_and_do_not_mutate_v2(name, v2):
    before = to_parquet_bytes(v2)
    assert to_parquet_bytes(run(name, v2)) == to_parquet_bytes(run(name, v2))
    assert to_parquet_bytes(v2) == before


def test_missing_values(v2):
    spec, out = SCENARIOS["fault-missing-values"], run("fault-missing-values", v2)
    k = round(spec["fraction"] * len(v2))
    for col in out.columns:
        assert out[col].isna().sum() == (k if col in spec["columns"] else 0), col
    assert len(out) == len(v2)


def test_duplicates(v2):
    spec, out = SCENARIOS["fault-duplicates"], run("fault-duplicates", v2)
    k = round(spec["fraction"] * len(v2))
    assert len(out) == len(v2) + k
    assert out.duplicated().sum() == k
    pd.testing.assert_frame_equal(out.drop_duplicates().reset_index(drop=True), v2)


def test_schema_change(v2):
    spec, out = SCENARIOS["fault-schema-change"], run("fault-schema-change", v2)
    for old, new in spec["rename"].items():
        assert new in out and old not in out
        assert (out[new] == v2[old]).all()
    assert not set(spec["drop"]) & set(out.columns)
    assert len(out.columns) == len(v2.columns) - len(spec["drop"])


def test_label_shift(v2):
    spec, out = SCENARIOS["fault-label-shift"], run("fault-label-shift", v2)
    assert out[TARGET].mean() == pytest.approx(spec["positive_rate"], abs=1 / len(out))
    assert out[TARGET].sum() == v2[TARGET].sum()  # every positive kept
    assert set(out["id"]) <= set(v2["id"]) and not out.duplicated().any()


def test_biased_sample(v2):
    spec, out = SCENARIOS["fault-biased-sample"], run("fault-biased-sample", v2)
    group = v2[SENSITIVE] == spec["group"]
    assert (out[SENSITIVE] == spec["group"]).sum() == round(spec["keep_fraction"] * group.sum())
    assert (out[SENSITIVE] != spec["group"]).sum() == (~group).sum()  # other group untouched
    assert (out[SENSITIVE] == spec["group"]).mean() < 0.1  # heavily under-represented
