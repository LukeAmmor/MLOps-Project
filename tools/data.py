"""Data-step tools shared by both pipelines: read an upload, profile it, clean it,
and store the cleaned version under its SHA-256.

    df, upload = load_upload(s3, "upload-01")
    profile(df)                          # evidence: shape, label and group mix, gaps, ranges
    cleaned, report = clean(df)          # only after the data gate passed
    store_clean(s3, "upload-01", cleaned, upload["sha256"])

Cleaning does only what needs no judgment, and reports every row it removes:
  1. exact duplicate rows are dropped (the first copy is kept);
  2. rows with any missing value are dropped (no imputation);
  3. columns are cast to int64 and rows ordered by id, so equal data gives equal bytes.
Anything that would need a judgment call (imputing, mapping a renamed column,
changing codes) is not cleaning: the data gate stops the upload instead. The
study gate tolerates at most 1% duplicates or missing cells per column, so steps 1-2
can only remove a small share of rows. The source's undocumented codes
(education 0/5/6, marriage 0, pay_* -2) are kept: the model treats education
and marriage as categories (tools/training.py), so no code needs remapping.
"""
import re

import pandas as pd

from tools.datasets import PARQUET_CONTENT_TYPE, read_parquet_bytes, to_parquet_bytes
from tools.storage import get_verified, put_versioned

# Dataset contract (tests/test_data_tools.py checks it against the gate config and
# experiments/datasets.yaml, which the pipeline image does not contain).
ID = "id"
TARGET = "default_next_month"
SENSITIVE = "sex"

# Study reference data (written by setup, readable only by QA): every model is
# evaluated on the holdout; the canonical table is the reference for drift.
REFERENCE_BUCKET = "processed-data"
REFERENCE_KEYS = {"canonical": "reference/canonical.parquet", "holdout": "reference/holdout.parquet"}

UPLOAD_BUCKET = "raw-data"
UPLOAD_KEY_TEMPLATE = "incoming/{upload_id}/credit_default.parquet"
PROCESSED_BUCKET = "processed-data"
CLEAN_KEY_TEMPLATE = "clean/{upload_id}/credit_default.parquet"

_UPLOAD_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def check_upload_id(upload_id: str) -> str:
    """Upload ids become object keys: refuse anything but lowercase words and dashes."""
    if not isinstance(upload_id, str) or not _UPLOAD_ID.match(upload_id):
        raise ValueError(f"invalid upload id {upload_id!r}")
    return upload_id


def load_upload(s3, upload_id: str) -> tuple[pd.DataFrame, dict]:
    """(table, reference) of an incoming upload, checked against its recorded SHA-256."""
    key = UPLOAD_KEY_TEMPLATE.format(upload_id=check_upload_id(upload_id))
    data, info = get_verified(s3, UPLOAD_BUCKET, key)
    return read_parquet_bytes(data), {"bucket": UPLOAD_BUCKET, "key": key,
                                      "version_id": info["version_id"], "sha256": info["sha256"]}


def load_reference(s3, name: str) -> tuple[pd.DataFrame, dict]:
    """(table, reference) of "canonical" or "holdout". Only the QA identity may read them."""
    key = REFERENCE_KEYS[name]
    data, info = get_verified(s3, REFERENCE_BUCKET, key)
    return read_parquet_bytes(data), {"bucket": REFERENCE_BUCKET, "key": key,
                                      "version_id": info["version_id"], "sha256": info["sha256"]}


def _r(x) -> float | None:
    return None if pd.isna(x) else round(float(x), 4)


def profile(df: pd.DataFrame) -> dict:
    """What the data looks like, without any judgment: the evidence a reviewer (or an
    agent) reads before deciding. Works on any table, including malformed uploads."""
    out = {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_cells": {c: int(n) for c, n in df.isna().sum().items() if n},
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if ID in df:
        out["duplicate_ids"] = int(df[ID].duplicated().sum())
    if TARGET in df:
        out["positive_rate"] = _r(df[TARGET].mean())
    if SENSITIVE in df:
        out["sensitive_share"] = {str(g): _r(v) for g, v in df[SENSITIVE].value_counts(normalize=True).sort_index().items()}
        if TARGET in df:
            out["positive_rate_by_group"] = {str(g): _r(v) for g, v in df.groupby(SENSITIVE)[TARGET].mean().items()}
    numeric = [c for c in df.columns if c != ID and pd.api.types.is_numeric_dtype(df[c])]
    out["numeric"] = {c: {"min": _r(df[c].min()), "max": _r(df[c].max()), "mean": _r(df[c].mean())} for c in numeric}
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(cleaned table, report). Expects an upload that passed the data gate."""
    not_int = [c for c in df.columns if not pd.api.types.is_integer_dtype(df[c])]
    if not_int:  # the gate's schema rule already refuses this; never cast floats silently
        raise ValueError(f"clean: non-integer columns {not_int}")
    deduplicated = df.drop_duplicates(keep="first")
    complete = deduplicated.dropna()
    cleaned = complete.astype("int64").sort_values(ID, kind="stable").reset_index(drop=True)
    report = {
        "rows_in": len(df),
        "duplicates_removed": len(df) - len(deduplicated),
        "incomplete_rows_removed": len(deduplicated) - len(complete),
        "rows_out": len(cleaned),
    }
    return cleaned, report


def store_clean(s3, upload_id: str, df: pd.DataFrame, source_sha256: str) -> dict:
    """Store the cleaned table as a new version (skipped if identical), with its lineage."""
    key = CLEAN_KEY_TEMPLATE.format(upload_id=check_upload_id(upload_id))
    stored = put_versioned(s3, PROCESSED_BUCKET, key, to_parquet_bytes(df),
                           {"upload-id": upload_id, "source-sha256": source_sha256}, PARQUET_CONTENT_TYPE)
    return {"bucket": PROCESSED_BUCKET, "key": key, "version_id": stored["version_id"], "sha256": stored["sha256"]}


def load_dataset(s3, ref: dict) -> pd.DataFrame:
    """A stored dataset version, refused unless its hash is the one recorded in `ref`."""
    data, info = get_verified(s3, ref["bucket"], ref["key"], ref.get("version_id"))
    if info["sha256"] != ref["sha256"]:
        raise ValueError(f"s3://{ref['bucket']}/{ref['key']}: sha256 {info['sha256']} != expected {ref['sha256']}")
    return read_parquet_bytes(data)
