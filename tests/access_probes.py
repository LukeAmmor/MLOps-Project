"""Create or remove the access-test probe objects. Needs setup (RustFS root) credentials:

    docker compose --env-file .env -f infra/docker-compose.yml run --rm setup python -m tests.access_probes create
    docker compose --env-file .env -f infra/docker-compose.yml run --rm setup python -m tests.access_probes cleanup

tests/run_access_tests.sh creates them before the access tests and removes them
afterwards, with every version and delete marker, so versioned buckets only hold
real lineage. Only keys under tools.storage.PROBE_PREFIX (and under the probe
folders of EXTRA_PROBE_PREFIXES, for the run-record, correction and approval-interface
tests) are ever deleted.
"""
import sys

from tools.run_record import RUNS_PREFIX
from tools.storage import PROBE_PREFIX, s3_client

BUCKETS = ["raw-data", "processed-data", "models", "reports", "mlflow-artifacts", "interface"]
PROBE_KEY = PROBE_PREFIX + "probe.txt"  # read by tests/test_access.py
# Inside the run-record prefix of reports, which no step may read, write or list.
RUN_RECORD_PROBE_PREFIX = RUNS_PREFIX + PROBE_PREFIX
RUN_RECORD_PROBE_KEY = RUN_RECORD_PROBE_PREFIX + "probe.json"
# Where a wrongly allowed approval-correction write by the registry would land.
CORRECTION_PROBE_PREFIX = "candidates/" + PROBE_PREFIX
# What the approval interface reads (tests/test_access_ui.py): a QA report, a deployment
# report and a candidate's registry facts next to a model file it must not read.
QA_PROBE_PREFIX = "qa/" + PROBE_PREFIX
DEPLOYMENT_PROBE_PREFIX = "deployments/" + PROBE_PREFIX
UI_PROBES = {
    "reports": [QA_PROBE_PREFIX + "evaluation.json", DEPLOYMENT_PROBE_PREFIX + "report.json"],
    "models": [CORRECTION_PROBE_PREFIX + name for name in ("metadata.json", "gate_decision.json", "model.skops")],
}
# The interface's mailbox (tools/mailbox.py): an upload (file and request), a decision item and a
# run state, each where the real ones go, read or refused by approval-ui, the relay and data.
MAILBOX_PROBES = {"upload_data": "uploads/" + PROBE_PREFIX + "data.csv",
                  "upload_request": "uploads/" + PROBE_PREFIX + "request.json",
                  "decision": "decisions/" + PROBE_PREFIX + "item.json",
                  "state": "state/" + PROBE_PREFIX + "state.json"}
EXTRA_PROBE_PREFIXES = {"reports": [RUN_RECORD_PROBE_PREFIX, QA_PROBE_PREFIX, DEPLOYMENT_PROBE_PREFIX],
                        "models": [CORRECTION_PROBE_PREFIX],
                        "interface": ["uploads/" + PROBE_PREFIX, "decisions/" + PROBE_PREFIX,
                                      "state/" + PROBE_PREFIX]}


def probe_prefixes(bucket: str) -> list[str]:
    return [PROBE_PREFIX] + EXTRA_PROBE_PREFIXES.get(bucket, [])


def create(s3) -> None:
    for bucket in BUCKETS:
        s3.put_object(Bucket=bucket, Key=PROBE_KEY, Body=b"access probe, see tests/test_access.py\n")
        print(f"{bucket:<18} probe created")
    s3.put_object(Bucket="reports", Key=RUN_RECORD_PROBE_KEY, Body=b'{"probe": "see tests/test_access.py"}\n')
    print(f"{'reports':<18} run-record probe created")
    for bucket, keys in UI_PROBES.items():
        for key in keys:
            s3.put_object(Bucket=bucket, Key=key, Body=b'{"probe": "see tests/test_access_ui.py"}\n')
        print(f"{bucket:<18} {len(keys)} approval-interface probes created")
    for key in MAILBOX_PROBES.values():
        s3.put_object(Bucket="interface", Key=key, Body=b'{"probe": "see tests/test_access.py"}\n')
    print(f"{'interface':<18} {len(MAILBOX_PROBES)} mailbox probes created")


def probe_versions(s3, bucket: str) -> list[dict]:
    """Every version and delete marker under the bucket's probe prefixes."""
    found = []
    for prefix in probe_prefixes(bucket):
        for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Versions", []) + page.get("DeleteMarkers", []):
                found.append({"Key": item["Key"], "VersionId": item["VersionId"]})
    return found


def cleanup(s3) -> bool:
    ok = True
    for bucket in BUCKETS:
        found = probe_versions(s3, bucket)
        # Defence in depth: never delete anything outside the probe prefix.
        prefixes = tuple(probe_prefixes(bucket))
        assert all(v["Key"].startswith(prefixes) for v in found), "refusing to delete outside the probe prefixes"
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
