"""Create or remove the access-test probe objects. Needs setup (RustFS root) credentials:

    docker compose --env-file .env -f infra/docker-compose.yml run --rm setup python -m tests.access_probes create
    docker compose --env-file .env -f infra/docker-compose.yml run --rm setup python -m tests.access_probes cleanup

tests/run_access_tests.sh creates them before the access tests and removes them
afterwards, with every version and delete marker, so versioned buckets only hold
real lineage. Only keys under tools.storage.PROBE_PREFIX are ever deleted.
"""
import sys

from tools.storage import PROBE_PREFIX, is_probe_key, s3_client

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts"]
PROBE_KEY = PROBE_PREFIX + "probe.txt"  # read by tests/test_access.py


def create(s3) -> None:
    for bucket in BUCKETS:
        s3.put_object(Bucket=bucket, Key=PROBE_KEY, Body=b"access probe, see tests/test_access.py\n")
        print(f"{bucket:<18} probe created")


def probe_versions(s3, bucket: str) -> list[dict]:
    """Every version and delete marker under the probe prefix."""
    found = []
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=PROBE_PREFIX):
        for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
            found.append({"Key": item["Key"], "VersionId": item["VersionId"]})
    return found


def cleanup(s3) -> bool:
    ok = True
    for bucket in BUCKETS:
        found = probe_versions(s3, bucket)
        # Defence in depth: never delete anything outside the probe prefix.
        assert all(is_probe_key(v["Key"]) for v in found), "refusing to delete outside the probe prefix"
        for start in range(0, len(found), 1000):  # DeleteObjects takes at most 1000 keys
            resp = s3.delete_objects(Bucket=bucket, Delete={"Objects": found[start:start + 1000], "Quiet": True})
            for err in resp.get("Errors", []):
                ok = False
                print(f"{bucket}: could not delete {err['Key']} {err.get('VersionId')}: {err['Code']}", file=sys.stderr)
        remaining = len(probe_versions(s3, bucket))
        ok &= remaining == 0
        print(f"{bucket:<18} removed {len(found)} probe versions/markers, {remaining} left")
    return ok


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("create", "cleanup"):
        print(__doc__, file=sys.stderr)
        return 2
    s3 = s3_client()
    if sys.argv[1] == "create":
        create(s3)
        return 0
    return 0 if cleanup(s3) else 1


if __name__ == "__main__":
    sys.exit(main())
