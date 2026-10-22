"""Dataset serialisation shared by both pipelines.

Datasets are stored as Parquet. With the pinned pandas/pyarrow versions of the
pipeline image, the same DataFrame always serialises to the same bytes, so the
SHA-256 of the file identifies the data (tested in tests/test_datasets.py).
"""
import io

import pandas as pd

PARQUET_CONTENT_TYPE = "application/vnd.apache.parquet"


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow", compression="snappy")
    return buf.getvalue()


def read_parquet_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(data), engine="pyarrow")
