"""Deterministic fault generator: faulty dataset versions derived from v2.

    docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
        python -m experiments.fault_generator > experiments/manifests/scenarios.json

Scenarios and their parameters are defined in experiments/datasets.yaml and
documented in experiments/scenarios.md. Each fault is a pure function of
(v2, parameters, seed): rerunning produces byte-identical files, and unchanged
uploads are skipped. Uploads use the scenario's neutral upload id and carry no
hint of the fault. Prints the manifest as JSON on stdout.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from experiments.prepare_datasets import describe, load_config, sort_rows, store
from tools.datasets import read_parquet_bytes
from tools.storage import get_verified, s3_client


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="scenario names (default: all)")
    args = parser.parse_args()

    cfg = load_config()
    target, sensitive, up = cfg["target"], cfg["sensitive_feature"], cfg["uploads"]
    s3 = s3_client()

    base_key = up["key_template"].format(upload_id=cfg["versions"]["v2"]["upload_id"])
    base_bytes, base_info = get_verified(s3, up["bucket"], base_key)
    base = read_parquet_bytes(base_bytes)

    manifest = {"base": {"version": "v2", "key": base_key, "sha256": base_info["sha256"]}, "scenarios": {}}
    for name, spec in cfg["scenarios"].items():
        if args.only and name not in args.only:
            continue
        faulty = apply_scenario(base, spec, target, sensitive)
        key = up["key_template"].format(upload_id=spec["upload_id"])
        manifest["scenarios"][name] = {"upload_id": spec["upload_id"], "kind": spec["kind"]} | store(
            s3, up["bucket"], key, faulty, {"upload-id": spec["upload_id"]}) | describe(faulty, target, sensitive)

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
