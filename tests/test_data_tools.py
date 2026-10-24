"""Unit tests (no network) for the data-step tools (tools/data.py)."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments.fault_generator import apply_scenario
from experiments.prepare_datasets import load_config
from tests.fakes import MemoryS3, credit_table
from tools import data
from tools.datasets import to_parquet_bytes
from tools.quality_gate import load_gate
from tools.storage import IntegrityError, put_versioned

CFG = load_config()
SCENARIOS = CFG["scenarios"]


def test_contract_matches_gate_and_dataset_design():
    gate = load_gate()
    assert (data.TARGET, data.SENSITIVE) == (gate["target"], gate["sensitive_feature"])
    assert (data.TARGET, data.SENSITIVE) == (CFG["target"], CFG["sensitive_feature"])
    assert (data.UPLOAD_BUCKET, data.UPLOAD_KEY_TEMPLATE) == (CFG["uploads"]["bucket"], CFG["uploads"]["key_template"])
    ref = CFG["reference"]
    assert data.REFERENCE_BUCKET == ref["bucket"]
    assert data.REFERENCE_KEYS == {"canonical": ref["canonical_key"], "holdout": ref["holdout_key"]}


@pytest.mark.parametrize("bad", ["../upload-01", "upload-01/x", "Upload-01", "", "-x", "a" * 64])
def test_upload_ids_cannot_escape_their_prefix(bad):
    with pytest.raises(ValueError):
        data.check_upload_id(bad)


def test_clean_removes_exact_duplicates():
    base = credit_table(1000)
    dup = apply_scenario(base, SCENARIOS["fault-duplicates"], data.TARGET, data.SENSITIVE)
    cleaned, report = data.clean(dup)
    assert report == {"rows_in": 1100, "duplicates_removed": 100, "incomplete_rows_removed": 0, "rows_out": 1100 - 100}
    pd.testing.assert_frame_equal(cleaned, base)


def test_clean_removes_incomplete_rows_and_nothing_else():
    base = credit_table(1000)
    gaps = apply_scenario(base, SCENARIOS["fault-missing-values"], data.TARGET, data.SENSITIVE)
    cleaned, report = data.clean(gaps)
    incomplete = int(gaps.isna().any(axis=1).sum())
    assert report == {"rows_in": 1000, "duplicates_removed": 0, "incomplete_rows_removed": incomplete,
                      "rows_out": 1000 - incomplete}
    assert not cleaned.isna().any().any() and (cleaned.dtypes == "int64").all()
    assert cleaned[data.ID].is_monotonic_increasing
    # Every remaining row is an original row, unchanged.
    pd.testing.assert_frame_equal(cleaned, base[base[data.ID].isin(cleaned[data.ID])].reset_index(drop=True))


def test_clean_leaves_clean_data_byte_identical():
    base = credit_table(500)
    cleaned, report = data.clean(base)
    assert report == {"rows_in": 500, "duplicates_removed": 0, "incomplete_rows_removed": 0, "rows_out": 500}
    assert to_parquet_bytes(cleaned) == to_parquet_bytes(base)


def test_clean_refuses_float_columns():
    with pytest.raises(ValueError, match="non-integer"):
        data.clean(credit_table(50).astype({"age": "float64"}))


def test_profile_describes_any_table_as_strict_json():
    df = apply_scenario(credit_table(800), SCENARIOS["fault-missing-values"], data.TARGET, data.SENSITIVE)
    p = data.profile(df)
    assert p["rows"] == 800 and p["missing_cells"] == {c: 120 for c in SCENARIOS["fault-missing-values"]["columns"]}
    assert p["positive_rate"] == pytest.approx(df[data.TARGET].mean(), abs=1e-4)
    assert sum(p["sensitive_share"].values()) == pytest.approx(1, abs=1e-3)
    assert set(p["positive_rate_by_group"]) == {"1", "2"}
    assert "id" not in p["numeric"] and p["numeric"]["age"]["min"] >= 21
    json.dumps(p, allow_nan=False)
    renamed = apply_scenario(credit_table(100), SCENARIOS["fault-schema-change"], data.TARGET, data.SENSITIVE)
    assert "credit_limit" in data.profile(renamed)["columns"]
    assert data.profile(credit_table(100).drop(columns=[data.TARGET, data.SENSITIVE]))["rows"] == 100


def test_upload_clean_store_and_reload_with_lineage():
    s3 = MemoryS3()
    df = credit_table(300)
    key = data.UPLOAD_KEY_TEMPLATE.format(upload_id="upload-01")
    put_versioned(s3, data.UPLOAD_BUCKET, key, to_parquet_bytes(df), {"upload-id": "upload-01"})
    loaded, upload = data.load_upload(s3, "upload-01")
    pd.testing.assert_frame_equal(loaded, df)
    assert upload["key"] == key and len(upload["sha256"]) == 64

    ref = data.store_clean(s3, "upload-01", loaded, upload["sha256"])
    again = data.store_clean(s3, "upload-01", loaded, upload["sha256"])
    assert ref == again  # rerun: same version, nothing new written
    stored = s3.versions[(data.PROCESSED_BUCKET, ref["key"])]
    assert len(stored) == 1 and stored[0]["Metadata"]["source-sha256"] == upload["sha256"]
    pd.testing.assert_frame_equal(data.load_dataset(s3, ref), df)

    with pytest.raises(ValueError, match="expected"):
        data.load_dataset(s3, ref | {"sha256": "0" * 64})
    stored[0]["Body"] = to_parquet_bytes(df.assign(age=df["age"] + 1))
    with pytest.raises(IntegrityError):
        data.load_dataset(s3, ref)


def test_reference_loader_reads_the_fixed_keys():
    s3 = MemoryS3()
    holdout = credit_table(200, seed=5)
    put_versioned(s3, data.REFERENCE_BUCKET, data.REFERENCE_KEYS["holdout"], to_parquet_bytes(holdout))
    loaded, ref = data.load_reference(s3, "holdout")
    pd.testing.assert_frame_equal(loaded, holdout)
    assert ref["key"] == "reference/holdout.parquet"
    assert np.isclose(loaded[data.TARGET].mean(), holdout[data.TARGET].mean())
