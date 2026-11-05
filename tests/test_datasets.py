"""Unit tests (no network) for the dataset serialisation (tools/datasets.py).

The tests of the study dataset preparation and the fault generator went with those
scripts in Phase 6 Block 1 (kept at tag classic-final).
"""
import pandas as pd

from tests.fakes import credit_table
from tools.datasets import read_parquet_bytes, to_parquet_bytes


def test_parquet_bytes_are_deterministic():
    table = credit_table(3000)
    first, second = to_parquet_bytes(table), to_parquet_bytes(table.copy())
    assert first == second
    pd.testing.assert_frame_equal(read_parquet_bytes(first), table)
