"""Ingest (PROFILE stage of the first step): read an uploaded CSV file, refuse what the
pipeline cannot take, and store the file as received under its SHA-256. Deterministic:
no agent, no judgment beyond the reading rules below, each one recorded in `info`.

    frame, info = load_csv(data, "bike_sharing.csv")
    ref = store_raw(s3, data, info)          # data step identity: raw-data/datasets/<sha256>/<name>

Reading rules (each one is what the code does, nothing more):
  1. Only CSV text. Excel and zip files are refused with a message saying to export as CSV.
  2. Encoding: UTF-8 (a byte-order mark is ignored); if the bytes are not valid UTF-8,
     Latin-1, which can read any byte. The encoding used is recorded.
  3. Separator: comma, semicolon, tab or pipe. Each is tried on the first 50 records;
     the one that gives the same number of fields (more than one) on most records wins,
     and on a tie the one that gives more fields. A file with one column is refused.
  4. Every value is read as text first (the profile infers the types itself). Leading and
     trailing spaces are removed from column names and values. Empty values, the usual
     missing-value words of pandas ("NA", "N/A", "null", "NaN", "None", ...) and a lone
     "?" (the UCI convention) are missing; the number of "?" cells is recorded.
  5. Decimal commas: when the separator is not a comma, a column whose values are all
     numbers written with a decimal comma ("3,5") is read with a decimal point ("3.5").
     The columns converted are recorded.
  6. A column with no name in the header line. If it has no values at all (every cell is
     missing by rule 4; usually a delimiter at the end of every line), it is removed and
     its position recorded. If it has values, it is named unnamed_<position> (counted from
     1) and recorded: the profile flags it and the ingest step decides, agent and person.
  7. A row with more values than the header. If every extra value is blank (usually a
     delimiter at the end of the line), the extras are ignored and the rows counted. A
     non-blank extra value refuses the file, naming the line.
  8. Refused: an empty file, no data rows, more than MAX_ROWS rows (scope limit),
     more than MAX_BYTES bytes, a malformed line, duplicate column names (after removing
     spaces; a real column already called unnamed_<position> is one), fewer than two
     columns once the empty ones are removed.
"""
import csv
import io
import re
from pathlib import PurePath

import numpy as np
import pandas as pd

from tools.storage import exists, get_verified, put_new, sha256_bytes

MAX_ROWS = 100_000                 # CLAUDE.md scope limit (fits the 12 GB WSL machine)
MAX_BYTES = 50_000_000             # 50 MB; a 100k-row CSV of 25 numeric columns is about 15 MB; stops a wrong file early
SEPARATORS = (",", ";", "\t", "|")
SNIFF_RECORDS = 50
SNIFF_CHARS = 256 * 1024
EXTRA_MISSING = "?"
RAW_BUCKET = "raw-data"
RAW_PREFIX = "datasets/"
SEPARATOR_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
_DECIMAL_COMMA = re.compile(r"[+-]?\d+(,\d+)?")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_NOT_CSV = {b"PK\x03\x04": "a zip archive (an .xlsx Excel file is one)",
            b"\xd0\xcf\x11\xe0": "an Excel .xls file", b"PAR1": "a Parquet file"}


class IngestError(ValueError):
    """The file cannot be ingested. The message says why, for the person who uploaded it."""


def decode(data: bytes) -> tuple[str, str]:
    """(text, encoding): UTF-8 if the bytes are valid UTF-8, else Latin-1."""
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def detect_separator(text: str) -> str:
    """The separator that splits the first records into the same number of fields
    (more than one) most consistently; more fields wins a tie."""
    sample = text[:SNIFF_CHARS]
    if len(text) > SNIFF_CHARS and "\n" in sample:
        sample = sample[:sample.rindex("\n")]  # no half record at the end
    best, best_score = None, None
    for sep in SEPARATORS:
        try:
            records = [r for r in csv.reader(io.StringIO(sample), delimiter=sep) if r][:SNIFF_RECORDS]
        except csv.Error:
            continue
        if not records:
            continue
        header = len(records[0])
        if header < 2:
            continue
        consistency = sum(len(r) == header for r in records) / len(records)
        score = (consistency, header)
        if best_score is None or score > best_score:
            best, best_score = sep, score
    if best is None:
        raise IngestError("found only one column: the separator must be a comma, semicolon, tab or "
                          "pipe, and a dataset needs at least two columns")
    return best


def _header(text: str, sep: str) -> tuple[list[str], list[str], list[str]]:
    """(names without surrounding spaces, the names that had some, the names made up for the
    columns that have none: unnamed_<position>)."""
    first = next(csv.reader(io.StringIO(text), delimiter=sep))
    names = [raw.strip() or f"unnamed_{position}" for position, raw in enumerate(first, 1)]
    seen, duplicates = set(), []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise IngestError(f"duplicate column names (after removing spaces): {duplicates}")
    made_up = [name for name, raw in zip(names, first) if not raw.strip()]
    return names, [raw for raw in first if raw.strip() and raw != raw.strip()], made_up


def _malformed(sep: str, why: str) -> IngestError:
    return IngestError(f"the file is not a well-formed CSV (separator: {SEPARATOR_NAMES[sep]}): {why}")


def _check_extra_values(text: str, sep: str) -> tuple[int, int]:
    """(fields of the header line, rows with more fields whose extra values are all blank).
    A non-blank extra value refuses the file, naming its line: left to itself, pandas drops
    it silently when the first data row is the long one. Records are split as pandas splits
    them (spaces after a separator skipped), and the line number is the one a text editor shows."""
    reader = csv.reader(io.StringIO(text), delimiter=sep, skipinitialspace=True)
    blank_extra_rows = 0
    try:
        fields = len(next(reader))
        for record in reader:
            if len(record) > fields:
                if any(value.strip() for value in record[fields:]):
                    raise _malformed(sep, f"line {reader.line_num} has {len(record)} values where "
                                          f"{fields} are expected")
                blank_extra_rows += 1
    except csv.Error:
        raise _malformed(sep, f"line {reader.line_num} cannot be read "
                              "(a stray line break or a very long value)") from None
    return fields, blank_extra_rows


def load_csv(data: bytes, name: str) -> tuple[pd.DataFrame, dict]:
    """(frame, info): the table with every value as text or missing, and how it was read."""
    if not data:
        raise IngestError("the file is empty")
    if len(data) > MAX_BYTES:
        raise IngestError(f"the file is {len(data) / 1e6:.0f} MB; the pipeline takes at most "
                          f"{MAX_BYTES / 1e6:.0f} MB (and {MAX_ROWS:,} rows)")
    suffix = PurePath(name).suffix.lower()
    for magic, what in _NOT_CSV.items():
        if data.startswith(magic):
            raise IngestError(f"this is {what}, not a CSV file: export it as CSV first")
    if suffix in (".xls", ".xlsx", ".parquet", ".json"):
        raise IngestError(f"{suffix} files are not supported: export the table as CSV")

    text, encoding = decode(data)
    sep = detect_separator(text)
    names, renamed, unnamed = _header(text, sep)
    header_fields, blank_extra_rows = _check_extra_values(text, sep)
    try:
        # index_col=False: never a silent index column. usecols: only blank extras are left to ignore.
        frame = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=True, skipinitialspace=True,
                            index_col=False, nrows=MAX_ROWS + 1,
                            usecols=list(range(header_fields)) if blank_extra_rows else None)
    except pd.errors.ParserError as e:
        raise _malformed(sep, str(e).strip()) from None
    except pd.errors.EmptyDataError:
        raise IngestError("the file has no header line") from None
    if len(frame) > MAX_ROWS:
        raise IngestError(f"the file has more than {MAX_ROWS:,} rows; the pipeline takes at most {MAX_ROWS:,} "
                          "(project scope): use a sample")
    if len(frame) == 0:
        raise IngestError("the file has a header line but no data rows")
    if len(names) != frame.shape[1]:
        raise IngestError(f"the header has {len(names)} names but the rows have {frame.shape[1]} fields")
    frame.columns = names

    question_marks = 0
    decimal_comma, empty_removed = [], []
    for position, column in enumerate(names, 1):
        values = frame[column].str.strip()
        values = values.mask(values == "", np.nan)
        marks = values == EXTRA_MISSING
        values = values.mask(marks, np.nan)
        if column in unnamed and values.isna().all():
            empty_removed.append(position)
            frame = frame.drop(columns=column)
            continue
        question_marks += int(marks.sum())
        present = values.dropna()
        if (sep != "," and len(present) and present.str.fullmatch(_DECIMAL_COMMA.pattern).all()
                and present.str.contains(",", regex=False).any()):
            values = values.str.replace(",", ".", regex=False)
            decimal_comma.append(column)
        frame[column] = values
    if frame.shape[1] < 2:   # the header looked like two columns or more, thanks to the empty ones
        raise IngestError("fewer than two columns are left once the empty unnamed columns are removed: "
                          "a dataset needs at least two columns")

    info = {"name": PurePath(name).name, "sha256": sha256_bytes(data), "bytes": len(data), "encoding": encoding,
            "separator": sep, "rows": int(len(frame)), "columns": int(frame.shape[1]),
            "names_stripped": renamed, "empty_columns_removed": empty_removed,
            "rows_with_blank_extra_values": blank_extra_rows,
            "unnamed_columns": [name for name in unnamed if name in frame.columns],
            "decimal_comma_columns": decimal_comma,
            "question_marks_as_missing": question_marks}
    return frame, info


def safe_name(name: str) -> str:
    """The file name as an object-key segment: letters, digits, dot, dash, underscore."""
    cleaned = _SAFE_NAME.sub("_", PurePath(name).name).lstrip(".")[:100]
    return cleaned or "dataset.csv"


def raw_key(info: dict) -> str:
    return f"{RAW_PREFIX}{info['sha256']}/{safe_name(info['name'])}"


def store_raw(s3, data: bytes, info: dict) -> dict:
    """Store the file as received, write-once, under its SHA-256 (data step identity). The
    same file uploaded again is found, checked against its hash and not written twice."""
    if sha256_bytes(data) != info["sha256"]:
        raise ValueError("the bytes to store are not the file that was read")
    key = raw_key(info)
    if exists(s3, RAW_BUCKET, key):
        _, stored = get_verified(s3, RAW_BUCKET, key)
        return {"bucket": RAW_BUCKET, "key": key, "sha256": stored["sha256"], "version_id": stored["version_id"],
                "uploaded": False}
    return put_new(s3, RAW_BUCKET, key, data, {"original-name": safe_name(info["name"])}, "text/csv")


def load_raw(s3, ref: dict) -> tuple[pd.DataFrame, dict]:
    """Read a stored raw file back (checked against its SHA-256) with the same rules."""
    data, stored = get_verified(s3, ref["bucket"], ref["key"], ref.get("version_id"))
    if stored["sha256"] != ref["sha256"]:
        raise ValueError(f"s3://{ref['bucket']}/{ref['key']} is not the file recorded ({ref['sha256'][:12]})")
    return load_csv(data, PurePath(ref["key"]).name)
