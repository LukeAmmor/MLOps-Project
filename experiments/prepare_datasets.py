"""Build the study datasets from the original UCI .xls (setup credentials).

    docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
        python -m experiments.prepare_datasets > experiments/manifests/datasets.json

1. canonical: lossless conversion of the .xls (header fixed, snake_case names,
   PAY_0 renamed pay_1 to match bill_amt1/pay_amt1, int64 types). No value is
   changed; cleaning is the pipeline's job. The original object is only read.
2. holdout: fixed test set, stratified on target x sex, never used for training.
3. v1 / v2: training versions from the remaining pool; v2 = v1 + new rows.

Deterministic (experiments/datasets.yaml seeds, pinned image); reruns skip
unchanged uploads. Prints the manifest (hashes, sizes, rates) as JSON on stdout.
"""
import io
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from tools.datasets import PARQUET_CONTENT_TYPE, to_parquet_bytes
from tools.storage import get_verified, put_versioned, s3_client

CONFIG_PATH = Path(__file__).resolve().parent / "datasets.yaml"

RAW_TO_CANONICAL = {
    "ID": "id",
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_1",  # the source skips PAY_1; aligned with bill_amt1 / pay_amt1
    **{f"PAY_{i}": f"pay_{i}" for i in range(2, 7)},
    **{f"BILL_AMT{i}": f"bill_amt{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"pay_amt{i}" for i in range(1, 7)},
    "default payment next month": "default_next_month",
}
CANONICAL_COLUMNS = list(RAW_TO_CANONICAL.values())


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def to_canonical(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename and type the raw table; fails if anything would change a value."""
    if set(raw.columns) != set(RAW_TO_CANONICAL):
        raise ValueError(f"unexpected raw columns: {sorted(set(raw.columns) ^ set(RAW_TO_CANONICAL))}")
    if raw.isna().any().any():
        raise ValueError("raw table has missing values; the conversion must stay lossless")
    raw = raw.sort_values("ID", kind="stable").reset_index(drop=True)
    df = raw.rename(columns=RAW_TO_CANONICAL)[CANONICAL_COLUMNS].astype("int64")
    if not df["id"].is_unique:
        raise ValueError("ID is not unique")
    if not (raw[list(RAW_TO_CANONICAL)].to_numpy() == df.to_numpy()).all():
        raise ValueError("conversion changed values")
    return df


def split_holdout(df: pd.DataFrame, fraction: float, stratify: list[str], seed: int):
    """(holdout, pool), stratified on the combination of the `stratify` columns."""
    strata = df[stratify].astype(str).agg("|".join, axis=1)
    pool, holdout = train_test_split(df, test_size=fraction, stratify=strata, random_state=seed)
    return sort_rows(holdout), sort_rows(pool)


def make_versions(pool: pd.DataFrame, v1_fraction: float, target: str, seed: int) -> dict[str, pd.DataFrame]:
    """v1 = stratified share of the pool; v2 = the whole pool (v1 plus new rows)."""
    v1, _ = train_test_split(pool, train_size=v1_fraction, stratify=pool[target], random_state=seed)
    return {"v1": sort_rows(v1), "v2": sort_rows(pool)}


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order (by id, stable), so equal data gives equal bytes."""
    return df.sort_values("id", kind="stable").reset_index(drop=True)


def describe(df: pd.DataFrame, target: str, sensitive: str) -> dict:
    """Summary recorded in the manifest (also used to document the scenarios)."""
    out = {"rows": len(df), "columns": list(df.columns)}
    if target in df:
        out["positive_rate"] = round(float(df[target].mean()), 4)
    if sensitive in df:
        out["sensitive_share"] = {str(k): round(float(v), 4)
                                  for k, v in df[sensitive].value_counts(normalize=True).sort_index().items()}
    out["missing_cells"] = int(df.isna().sum().sum())
    out["duplicate_rows"] = int(df.duplicated().sum())
    return out


def store(s3, bucket: str, key: str, df: pd.DataFrame, metadata: dict[str, str]) -> dict:
    result = put_versioned(s3, bucket, key, to_parquet_bytes(df), metadata, PARQUET_CONTENT_TYPE)
    state = "uploaded" if result["uploaded"] else "unchanged, upload skipped"
    print(f"s3://{bucket}/{key}: {state} (version {result['version_id']})", file=sys.stderr)
    return {"bucket": bucket, "key": key, "sha256": result["sha256"]}


def main() -> int:
    cfg = load_config()
    target, sensitive = cfg["target"], cfg["sensitive_feature"]
    ref, up = cfg["reference"], cfg["uploads"]
    s3 = s3_client()

    src = cfg["source"]
    raw_bytes, raw_info = get_verified(s3, src["bucket"], src["key"])  # checks the Phase 1 hash
    raw = pd.read_excel(io.BytesIO(raw_bytes), header=src["header_row"], engine="xlrd")
    canonical = to_canonical(raw)
    holdout, pool = split_holdout(canonical, ref["holdout_fraction"], ref["stratify"], ref["seed"])
    versions = make_versions(pool, cfg["versions"]["v1"]["fraction_of_pool"], target, cfg["versions"]["seed"])
    if not set(holdout["id"]).isdisjoint(pool["id"]):
        raise AssertionError("holdout and pool overlap")

    manifest = {"source": {"bucket": src["bucket"], "key": src["key"], "sha256": raw_info["sha256"]}}
    canon = store(s3, ref["bucket"], ref["canonical_key"], canonical,
                  {"source-sha256": raw_info["sha256"], "generator": "experiments/prepare_datasets.py"})
    manifest["canonical"] = canon | describe(canonical, target, sensitive)
    manifest["holdout"] = store(s3, ref["bucket"], ref["holdout_key"], holdout, {
        "canonical-sha256": canon["sha256"], "seed": str(ref["seed"]),
        "fraction": str(ref["holdout_fraction"]), "generator": "experiments/prepare_datasets.py",
    }) | describe(holdout, target, sensitive)

    # Incoming uploads carry only neutral metadata: nothing hints at how they were made.
    manifest["versions"] = {}
    for name, df in versions.items():
        upload_id = cfg["versions"][name]["upload_id"]
        key = up["key_template"].format(upload_id=upload_id)
        manifest["versions"][name] = {"upload_id": upload_id} | store(
            s3, up["bucket"], key, df, {"upload-id": upload_id}) | describe(df, target, sensitive)

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
