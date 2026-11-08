"""Unit tests (no network) for reading an uploaded CSV file (pipeline/ingest.py): encoding
and separator detection, the missing-value and decimal-comma rules, every refusal, and
the raw file stored write-once under its SHA-256 (in-memory S3)."""
import hashlib
import warnings

import pandas as pd
import pytest

from pipeline import ingest
from pipeline.ingest import IngestError, load_csv, load_raw, store_raw
from tests.fakes import MemoryS3


def test_comma_utf8_with_names_and_values_trimmed():
    frame, info = load_csv(b"id, age ,city\n1, 34 ,Rabat\n2,,Fes \n", "people.csv")
    assert list(frame.columns) == ["id", "age", "city"]
    assert frame.loc[0, "age"] == "34" and frame.loc[1, "city"] == "Fes" and pd.isna(frame.loc[1, "age"])
    assert info["separator"] == "," and info["encoding"] == "utf-8"
    assert info["names_stripped"] == [" age "] and info["rows"] == 2 and info["columns"] == 3
    assert info["sha256"] == hashlib.sha256(b"id, age ,city\n1, 34 ,Rabat\n2,,Fes \n").hexdigest()


def test_semicolon_latin1_and_decimal_commas():
    data = "nom;prix;quantité\nCafé;3,5;2\nThé;2;1\nJus;;4\n".encode("latin-1")
    frame, info = load_csv(data, "achats.csv")
    assert info["encoding"] == "latin-1" and info["separator"] == ";"
    assert list(frame.columns) == ["nom", "prix", "quantité"] and frame.loc[0, "nom"] == "Café"
    assert frame["prix"].tolist()[:2] == ["3.5", "2"] and pd.isna(frame.loc[2, "prix"])
    assert info["decimal_comma_columns"] == ["prix"]


def test_utf8_byte_order_mark_is_ignored():
    frame, info = load_csv("﻿a,b\n1,2\n".encode("utf-8"), "bom.csv")
    assert list(frame.columns) == ["a", "b"] and info["encoding"] == "utf-8"


@pytest.mark.parametrize("sep", ["\t", "|", ";", ","])
def test_each_separator_is_detected(sep):
    rows = [sep.join(["a", "b", "c"])] + [sep.join([str(i), f"x{i}", "1,5" if sep != "," else "1.5"])
                                          for i in range(5)]
    frame, info = load_csv(("\n".join(rows) + "\n").encode(), "t.csv")
    assert info["separator"] == sep and frame.shape == (5, 3)


def test_quoted_separators_do_not_split_fields():
    frame, info = load_csv(b'name,comment\nA,"hello, world"\nB,"x, y, z"\n', "q.csv")
    assert info["separator"] == "," and frame.loc[0, "comment"] == "hello, world"


def test_missing_value_words_and_question_marks():
    frame, info = load_csv(b"a,b,c\n1,NA,?\n2,null, ? \n,N/A,x\n", "m.csv")
    assert frame.isna().sum().to_dict() == {"a": 1, "b": 3, "c": 2}
    assert info["question_marks_as_missing"] == 2


def test_a_decimal_comma_is_never_guessed_in_a_comma_separated_file():
    frame, info = load_csv(b'a,b\n"3,5",1\n"2,0",2\n', "c.csv")
    assert frame["a"].tolist() == ["3,5", "2,0"] and info["decimal_comma_columns"] == []


@pytest.mark.parametrize("data, name, message", [
    (b"", "e.csv", "empty"),
    (b"a\n1\n2\n", "one.csv", "only one column"),
    (b"a,b\n", "h.csv", "no data rows"),
    (b"a,b\n1,2\n3,4,5\n", "bad.csv", "not a well-formed CSV"),
    (b"a,a \n1,2\n", "dup.csv", "duplicate column names"),
    (b"PK\x03\x04rest", "book.xlsx", "zip archive"),
    (b"\xd0\xcf\x11\xe0rest", "book.xls", "Excel .xls"),
    (b"a,b\n1,2\n", "table.parquet", "not supported"),
])
def test_refusals_say_why(data, name, message):
    with pytest.raises(IngestError, match=message):
        load_csv(data, name)


def test_a_malformed_line_is_explained_without_the_parser_s_words():
    with pytest.raises(IngestError) as refused:
        load_csv(b"a;b\n1;2\n3;4;5\n", "bad.csv")
    assert str(refused.value) == "the file is not a well-formed CSV (separator: semicolon): line 3 has 3 values where 2 are expected"


@pytest.mark.parametrize("data, line, values, expected", [
    (b"a,b\n1,2,x\n3,4,y\n", 2, 3, 2),                # the first data row: pandas alone would drop the x silently
    (b"a,b\n1,2\n3,4,5\n", 3, 3, 2),                  # a later row
    (b"a,b\n1,2,,x\n", 2, 4, 2),                      # a value after a blank extra
    (b"a,b\n1,2,\n3,4,NA\n", 3, 3, 2),                # "NA" is not blank
    (b"a,b\n\n1,2\n3,4,5\n", 4, 3, 2),               # blank lines count, as in a text editor
    (b'a,b\n"x\ny",2\n3,4,5\n', 4, 3, 2),             # so do the lines of a quoted value
    (b"a,b,\n1,2,,x\n", 2, 4, 3),                     # the header's own trailing comma is a column
])
def test_a_non_blank_extra_value_refuses_the_file_naming_the_line(data, line, values, expected):
    with pytest.raises(IngestError) as refused:
        load_csv(data, "bad.csv")
    assert str(refused.value) == (f"the file is not a well-formed CSV (separator: comma): "
                                  f"line {line} has {values} values where {expected} are expected")


@pytest.mark.parametrize("data, rows, count", [
    (b"a,b\n1,2,\n3,4,\n", [["1", "2"], ["3", "4"]], 2),       # every row, header without the comma
    (b"a,b\n1,2\n3,4,\n", [["1", "2"], ["3", "4"]], 1),        # a later row only
    (b"a,b\n1,2,\n3,4\n", [["1", "2"], ["3", "4"]], 1),        # the first row only
    (b'a,b\n1,2,, ,""\n3,4\n', [["1", "2"], ["3", "4"]], 1),   # several, spaces and an empty quoted value
    (b'a,b\n"1,5", "x,y",\n', [["1,5", "x,y"]], 1),            # separators inside quotes are not extras
])
def test_blank_extra_values_are_ignored_and_counted(data, rows, count):
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # pandas's "loss of data" warning must not come back
        frame, info = load_csv(data, "t.csv")
    assert list(frame.columns) == ["a", "b"] and frame.to_numpy().tolist() == rows
    assert info["rows_with_blank_extra_values"] == count and info["columns"] == 2


def test_no_extra_values_counts_nothing():
    assert load_csv(b"a,b\n1,2\n3\n", "t.csv")[1]["rows_with_blank_extra_values"] == 0


def test_blank_extras_and_an_empty_unnamed_column_together():
    frame, info = load_csv(b"a,b,\n1,2,,\n3,4,\n", "t.csv")
    assert list(frame.columns) == ["a", "b"] and info["empty_columns_removed"] == [3]
    assert info["rows_with_blank_extra_values"] == 1


def test_a_header_the_rows_do_not_match_stays_a_clear_refusal():
    with pytest.raises(IngestError, match="the header has 3 names but the rows have 2 fields"):
        load_csv(b'a, "b,c"\n1,2,\n', "t.csv")


def test_a_line_that_cannot_be_split_refuses_the_file_naming_the_line(monkeypatch):
    monkeypatch.setattr(ingest, "SNIFF_CHARS", 8)        # past what the separator detection reads
    with pytest.raises(IngestError, match="line 3 cannot be read"):
        load_csv(b"a,b\n1,2\n3,4\r5,6\n7,8\n", "t.csv")


def test_a_trailing_comma_on_every_line_removes_the_empty_column():
    # The Kaggle Breast Cancer Wisconsin file: quoted names, every line ends with a comma.
    names = ",".join(f'"{n}"' for n in ["id", "diagnosis", "radius_mean"])
    data = f"{names},\n842302,M,17.99,\n842517,B,20.57,\n".encode()
    frame, info = load_csv(data, "wdbc.csv")
    assert list(frame.columns) == ["id", "diagnosis", "radius_mean"] and frame.shape == (2, 3)
    assert frame.loc[1, "radius_mean"] == "20.57"
    assert info["empty_columns_removed"] == [4] and info["unnamed_columns"] == [] and info["columns"] == 3
    assert info["names_stripped"] == [] and info["sha256"] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_a_trailing_delimiter_is_removed_with_every_separator(sep):
    rows = [["a", "b", ""], ["1", "x", ""], ["2", "y", ""]]
    frame, info = load_csv(("\n".join(sep.join(r) for r in rows) + "\n").encode(), "t.csv")
    assert list(frame.columns) == ["a", "b"] and info["empty_columns_removed"] == [3] and info["separator"] == sep


def test_several_empty_columns_and_one_in_the_middle_are_all_removed():
    frame, info = load_csv(b"a,,b,  ,\n1,,2,,\n3,, ,NA,?\n", "t.csv")
    assert list(frame.columns) == ["a", "b"] and frame["a"].tolist() == ["1", "3"]
    assert info["empty_columns_removed"] == [2, 4, 5] and info["unnamed_columns"] == []
    assert info["question_marks_as_missing"] == 0   # the only "?" was in a removed column


def test_an_unnamed_column_with_values_is_named_after_its_position():
    frame, info = load_csv(b",a,,c\n0,1,x,3\n1,4,,6\n2,7,y,9\n", "t.csv")
    assert list(frame.columns) == ["unnamed_1", "a", "unnamed_3", "c"]
    assert frame["unnamed_1"].tolist() == ["0", "1", "2"] and pd.isna(frame.loc[1, "unnamed_3"])
    assert info["unnamed_columns"] == ["unnamed_1", "unnamed_3"] and info["empty_columns_removed"] == []


def test_one_value_is_enough_to_keep_an_unnamed_column():
    frame, info = load_csv(b"a,b,\n1,2,\n3,4,kept\n", "t.csv")
    assert list(frame.columns) == ["a", "b", "unnamed_3"] and info["unnamed_columns"] == ["unnamed_3"]
    assert frame.loc[1, "unnamed_3"] == "kept"


def test_a_stored_trailing_comma_file_reads_back_the_same():
    s3 = MemoryS3()
    data = b"a,b,\n1,2,\n3,4,\n"
    frame, info = load_csv(data, "t.csv")
    back, back_info = load_raw(s3, store_raw(s3, data, info))
    pd.testing.assert_frame_equal(back, frame)
    assert back_info["empty_columns_removed"] == [3]
    assert next(iter(s3.versions.values()))[-1]["Body"] == data   # stored as received, comma included


@pytest.mark.parametrize("data, message", [
    (b"a,\n1,\n2,\n", "fewer than two columns"),          # the comma made it look like two columns
    (b",,\n,,\n", "fewer than two columns"),
    (b"a,a,\n1,2,\n", "duplicate column names"),           # duplicates stay refused
    (b"unnamed_2,,c\n1,2,3\n", "duplicate column names"),  # a real column has the name made up
])
def test_unnamed_columns_do_not_open_a_way_around_the_refusals(data, message):
    with pytest.raises(IngestError, match=message):
        load_csv(data, "t.csv")


def test_the_row_cap_refuses_larger_files(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_ROWS", 5)
    rows = "a,b\n" + "".join(f"{i},{i}\n" for i in range(6))
    with pytest.raises(IngestError, match="more than 5 rows"):
        load_csv(rows.encode(), "big.csv")
    frame, _ = load_csv(("a,b\n" + "".join(f"{i},{i}\n" for i in range(5))).encode(), "ok.csv")
    assert len(frame) == 5


def test_the_size_cap_refuses_before_reading(monkeypatch):
    assert ingest.MAX_BYTES == 50_000_000
    with pytest.raises(IngestError, match="at most 50 MB"):
        load_csv(b"a,b\n" + b"1,2\n" * 12_500_000, "big.csv")
    monkeypatch.setattr(ingest, "MAX_BYTES", 10)
    with pytest.raises(IngestError, match="at most"):
        load_csv(b"a,b\n1,2\n3,4\n", "big.csv")


def test_raw_file_is_stored_once_under_its_hash_and_read_back():
    s3 = MemoryS3()
    data = b"id,price\n1,3.5\n2,4.0\n"
    frame, info = load_csv(data, "my prices (v2).csv")
    ref = store_raw(s3, data, info)
    assert ref["key"] == f"datasets/{info['sha256']}/my_prices_v2_.csv" and ref["uploaded"]
    again = store_raw(s3, data, info)
    assert not again["uploaded"] and again["sha256"] == info["sha256"]
    assert len(s3.versions[("raw-data", ref["key"])]) == 1  # not written twice
    back, back_info = load_raw(s3, ref)
    pd.testing.assert_frame_equal(back, frame)
    assert back_info["sha256"] == info["sha256"]
    with pytest.raises(ValueError, match="not the file recorded"):
        load_raw(s3, ref | {"sha256": "0" * 64})


def test_store_raw_refuses_bytes_that_were_not_read():
    _, info = load_csv(b"a,b\n1,2\n", "a.csv")
    with pytest.raises(ValueError, match="not the file that was read"):
        store_raw(MemoryS3(), b"a,b\n1,3\n", info)


@pytest.mark.parametrize("name, safe", [("data.csv", "data.csv"), ("../../etc/passwd", "passwd"),
                                         ("my file é.csv", "my_file_.csv"), (".hidden.csv", "hidden.csv"),
                                         ("", "dataset.csv")])
def test_file_names_become_safe_key_segments(name, safe):
    assert ingest.safe_name(name) == safe
