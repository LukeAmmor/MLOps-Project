"""Unit tests for tools/storage.py (no network), and the rule that pipeline code
lists buckets only through its helpers."""
import ast
from pathlib import Path

from tools.storage import PROBE_PREFIX, iter_object_versions, iter_objects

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
