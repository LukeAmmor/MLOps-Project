"""Unit tests for tools/storage.py (no network), and the rule that pipeline code
lists buckets only through its helpers."""
import ast
import io
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tools.storage import (
    PROBE_PREFIX,
    IntegrityError,
    get_verified,
    iter_object_versions,
    iter_objects,
    put_versioned,
    sha256_bytes,
)

ROOT = Path(__file__).resolve().parent.parent
# Pipeline code that must go through the helpers. tests/ and infra/ are exempt:
# the access tests and the probe cleanup job have to see probe objects.
PIPELINE_CODE = ["tools", "pipeline_classic", "agents", "experiments"]
HELPER_MODULE = ROOT / "tools" / "storage.py"
RAW_LISTING = {"list_objects", "list_objects_v2", "list_object_versions"}


class FakeS3:
    """Minimal stand-in for a boto3 client: serves fixed pages per paginator."""

    def __init__(self, pages: dict[str, list[dict]]):
        self.pages, self.calls = pages, []

    def get_paginator(self, operation):
        fake = self

        class Paginator:
            def paginate(self, **kwargs):
                fake.calls.append((operation, kwargs))
                return iter(fake.pages[operation])

        return Paginator()


def test_iter_objects_skips_probes_across_pages():
    s3 = FakeS3({"list_objects_v2": [
        {"Contents": [{"Key": "incoming/v1/a.parquet"}, {"Key": PROBE_PREFIX + "probe.txt"}]},
        {"Contents": [{"Key": PROBE_PREFIX + "written-by-data.txt"}, {"Key": "incoming/v2/a.parquet"}]},
        {},  # empty page: no "Contents" key
    ]})
    keys = [o["Key"] for o in iter_objects(s3, "raw-data", prefix="incoming/")]
    assert keys == ["incoming/v1/a.parquet", "incoming/v2/a.parquet"]
    assert s3.calls == [("list_objects_v2", {"Bucket": "raw-data", "Prefix": "incoming/"})]


def test_iter_object_versions_skips_probes_and_delete_markers():
    s3 = FakeS3({"list_object_versions": [{
        "Versions": [{"Key": "models/m.json", "VersionId": "2"}, {"Key": PROBE_PREFIX + "x", "VersionId": "9"}],
        "DeleteMarkers": [{"Key": "models/old.json", "VersionId": "3"}],
    }]})
    assert [(v["Key"], v["VersionId"]) for v in iter_object_versions(s3, "models")] == [("models/m.json", "2")]


class MemoryS3:
    """In-memory versioned bucket store with the calls put_versioned/get_verified use."""

    def __init__(self, readable: bool = True):
        self.versions: dict[tuple[str, str], list[dict]] = {}
        self.readable = readable  # False = write-only identity (HeadObject denied)

    def head_object(self, Bucket, Key):
        if not self.readable:
            raise ClientError({"Error": {"Code": "403"}}, "HeadObject")
        if (Bucket, Key) not in self.versions:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        latest = self.versions[(Bucket, Key)][-1]
        return {"VersionId": latest["VersionId"], "Metadata": dict(latest["Metadata"])}

    def put_object(self, Bucket, Key, Body, Metadata, ContentType=None):
        history = self.versions.setdefault((Bucket, Key), [])
        history.append({"VersionId": str(len(history) + 1), "Body": Body, "Metadata": dict(Metadata)})
        return {"VersionId": history[-1]["VersionId"]}

    def get_object(self, Bucket, Key, VersionId=None):
        history = self.versions[(Bucket, Key)]
        v = next(v for v in history if v["VersionId"] == VersionId) if VersionId else history[-1]
        return {"Body": io.BytesIO(v["Body"]), "Metadata": dict(v["Metadata"]), "VersionId": v["VersionId"]}


def test_put_versioned_skips_identical_content_and_versions_changes():
    s3 = MemoryS3()
    first = put_versioned(s3, "processed-data", "d.parquet", b"one", {"upload-id": "u1"})
    again = put_versioned(s3, "processed-data", "d.parquet", b"one", {"upload-id": "u1"})
    changed = put_versioned(s3, "processed-data", "d.parquet", b"two")
    assert first["uploaded"] and not again["uploaded"] and changed["uploaded"]
    assert again["version_id"] == first["version_id"] != changed["version_id"]
    assert len(s3.versions[("processed-data", "d.parquet")]) == 2
    assert s3.versions[("processed-data", "d.parquet")][0]["Metadata"] == {"upload-id": "u1", "sha256": sha256_bytes(b"one")}


def test_put_versioned_cannot_be_tricked_by_caller_metadata():
    s3 = MemoryS3()
    put_versioned(s3, "models", "m.bin", b"real", {"sha256": "forged"})
    assert s3.versions[("models", "m.bin")][-1]["Metadata"]["sha256"] == sha256_bytes(b"real")


def test_put_versioned_for_write_only_identity_always_uploads():
    s3 = MemoryS3(readable=False)
    assert put_versioned(s3, "reports", "r.json", b"x")["uploaded"]
    assert put_versioned(s3, "reports", "r.json", b"x")["uploaded"]


def test_get_verified_returns_data_and_rejects_tampering():
    s3 = MemoryS3()
    v1 = put_versioned(s3, "raw-data", "a", b"original")["version_id"]
    put_versioned(s3, "raw-data", "a", b"newer")
    data, info = get_verified(s3, "raw-data", "a", version_id=v1)
    assert data == b"original" and info["sha256"] == sha256_bytes(b"original") and info["version_id"] == v1

    s3.versions[("raw-data", "a")][-1]["Body"] = b"tampered"
    with pytest.raises(IntegrityError, match="!= recorded"):
        get_verified(s3, "raw-data", "a")
    s3.put_object(Bucket="raw-data", Key="b", Body=b"no hash", Metadata={})
    with pytest.raises(IntegrityError, match="no sha256"):
        get_verified(s3, "raw-data", "b")


def raw_listing_calls(source: str) -> list[int]:
    """Line numbers where code uses a raw boto3 listing method or paginator name."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in RAW_LISTING:
            lines.append(node.lineno)
        elif isinstance(node, ast.Constant) and node.value in RAW_LISTING:
            lines.append(node.lineno)
    return lines


def test_scanner_detects_raw_listing():
    # Guard against a vacuous rule: the scanner must flag both call styles.
    assert raw_listing_calls("s3.list_objects_v2(Bucket='b')") == [1]
    assert raw_listing_calls("p = s3.get_paginator('list_object_versions')") == [1]
    assert raw_listing_calls("from tools.storage import iter_objects\niter_objects(s3, 'b')") == []


def test_pipeline_code_lists_only_through_helpers():
    offenders = []
    for folder in PIPELINE_CODE:
        for path in sorted((ROOT / folder).rglob("*.py")):
            if path == HELPER_MODULE:
                continue
            offenders += [f"{path.relative_to(ROOT)}:{n}" for n in raw_listing_calls(path.read_text())]
    assert not offenders, f"use tools.storage.iter_objects / iter_object_versions instead: {offenders}"
