"""Tasks run inside the step containers, one per container call:

    python -m pipeline.tasks <task> < inputs.json     (one JSON result on stdout)

Each task runs in the container of its step, with only that step's credentials
(infra/docker-compose.yml): it calls the shared tools and prints one JSON result. Logs go
to stderr. The host starts them (host/containers.py run_task). A task never decides
anything: what to do comes in its inputs (a person's decision).

Phase 6 Block 1: moved from pipeline_classic/steps.py, without the credit-specific
stages (data, training, qa: kept at tag classic-final) and without decision layers.
Phase 7 adds the new steps' tasks (Block I: ingest, profile; Block K: the graph). The old
registry write path (tasks register and record_gate_decision) was superseded by the graph's
registry step (pipeline/steps.py Registry) and deleted at the Block L review.

    task                  step      reads                              writes
    advance               any step  the run's checkpoint (/state)      the checkpoint; what the run's nodes of
                                                                       this identity write (pipeline/steps.py)
    check_decision        any step  the run's checkpoint, the data     -
    chat                  any step  the run's checkpoint, the data     - (asks the agent, Ollama)
    relay_sync            relay     interface/uploads/, decisions/     interface/state/ (tools/mailbox.py)
    ingest                data      the CSV file (in its inputs)       raw-data/datasets/<sha256>/<name>,
                                                                       processed-data/profiles/<run>/profile.json
    profile               data      raw-data/datasets/<sha256>/<name>  processed-data/profiles/<run>/choices-<hash>.json
    approve               registry  registry                           approval.json, production.json
    family_production     registry  models/production/<family>.json    - (each family's production model and the
                                                                       fields it accepts empty, for the model step)
    find_dataset          data      raw-data/datasets/                 -
    release_prepare       release   registry (candidate, model file)   (refusal report)
    release_rollback      release   registry, cluster                  cluster, reports/deployments/<id>/
    release_restore       release   registry, cluster                  cluster, reports/deployments/<id>/
    release_retire        release   cluster                            cluster, reports/deployments/<id>/
    release_failed        release   -                                  reports/deployments/<id>/
    release_status        release   cluster                            -

The canary and its promotion are nodes of the graph (pipeline/steps.py Release, Promote), each
after a person's decision. The release tasks are the host's part of them (host/release.py):
checking a candidate and handing over its files for the image build, recording a failed
build, the manual rollback and the status; their record is the deployment report (tools/release.py).

Result: {"outputs", "artifacts" (reports written), "step_runtime_s", "cpu_s"}.
step_runtime_s and cpu_s count the whole process, imports included (user + system CPU of
all threads).
"""
import time

_STARTED = time.monotonic()  # before the heavy imports: they are part of the step's cost

import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402

from tools.run_record import check_run_id  # noqa: E402
from tools.storage import get_json, s3_client, sha256_bytes  # noqa: E402

GRAPH_STEPS = frozenset({"data", "training", "qa", "registry", "release"})
STEP_OF = {
    # The graph tasks run in whichever step container owns the run's next node; pipeline/flow.py
    # refuses to run a node of another identity.
    "advance": GRAPH_STEPS,
    "check_decision": GRAPH_STEPS,
    "chat": GRAPH_STEPS,
    "relay_sync": "relay",
    "ingest": "data",
    "profile": "data",
    "find_dataset": "data",
    "approve": "registry",
    "family_production": "registry",
    "release_prepare": "release",
    "release_rollback": "release",
    "release_restore": "release",
    "release_retire": "release",
    "release_failed": "release",
    "release_status": "release",
}
RELEASE_TASKS = {task for task, step in STEP_OF.items() if step == "release"}
NO_RUN_ID = RELEASE_TASKS | {"relay_sync", "find_dataset", "family_production"}   # release tasks check their own
# ids; the relay serves every run; find_dataset comes before one; family_production reads no run


def runs_in(task: str, step: str | None) -> bool:
    allowed = STEP_OF[task]
    return step in allowed if isinstance(allowed, frozenset) else step == allowed


# --- data: ingest and profile (Block I) -------------------------------------------------------

PROFILE_BUCKET = "processed-data"


def profile_key(run_id: str, choices: dict | None = None) -> str:
    """profiles/<run>/profile.json before any choice; with the person's choices (target,
    retypings, task type), one file per distinct set of choices, named by their hash."""
    base = f"profiles/{check_run_id(run_id)}/"
    if not choices:
        return base + "profile.json"
    canonical = json.dumps(choices, sort_keys=True, separators=(",", ":"))
    return base + f"choices-{sha256_bytes(canonical.encode())[:12]}.json"


def store_profile(s3, run_id: str, profile: dict, choices: dict | None = None) -> dict:
    """Write-once next to the run; the same choices profiled twice in a run are read back."""
    from tools.storage import exists, put_json

    key = profile_key(run_id, choices)
    if exists(s3, PROFILE_BUCKET, key):
        stored, info = get_json(s3, PROFILE_BUCKET, key)
        if stored != profile:
            raise ValueError(f"s3://{PROFILE_BUCKET}/{key} holds another profile")
        return {"bucket": PROFILE_BUCKET, "key": key, "sha256": info["sha256"], "version_id": info["version_id"]}
    ref = put_json(s3, PROFILE_BUCKET, key, profile, new=True)
    return {k: ref[k] for k in ("bucket", "key", "sha256", "version_id")}


def mailbox_file(s3, upload: dict) -> dict:
    """A file uploaded through the interface (tools/mailbox.py), read by the data step itself
    and refused unless its SHA-256 is the one in the upload's request."""
    import base64

    from tools.mailbox import BUCKET, upload_keys
    from tools.storage import get_verified

    data_key, _ = upload_keys(upload["upload_id"])
    data, info = get_verified(s3, BUCKET, data_key)
    if info["sha256"] != upload["sha256"]:
        raise ValueError(f"upload {upload['upload_id']}: sha256 {info['sha256']} != requested {upload['sha256']}")
    return {"name": upload["name"], "data_b64": base64.b64encode(data).decode()}


def stored_upload(s3, file: dict) -> dict:
    """Read the uploaded CSV (refusing what load_csv refuses) and keep it as received, by hash."""
    import base64

    from pipeline.ingest import load_csv, store_raw

    data = base64.b64decode(file["data_b64"], validate=True)
    frame, info = load_csv(data, file["name"])
    raw = store_raw(s3, data, info)
    return {k: raw[k] for k in ("bucket", "key", "sha256", "version_id")} | {"info": info}


# --- the graph (Block K, pipeline/flow.py) -------------------------------------------------------

def task_advance(inp: dict, ctx=None) -> dict:
    """{"run_id", "start": {"file": {"name", "data_b64"}, "trigger"}} to start a run (data step):
    the file is stored first, so only its reference enters the run's state. A file uploaded
    through the interface comes as "upload": {"upload_id", "name", "sha256"} instead, and the
    data step reads it from the mailbox.
    {"run_id", "decision": {...}} or {"run_id"} to continue it (flow.advance).
    A file that cannot be ingested is an answer, not a crash: {"status": "file_refused", "reason"}."""
    from pipeline.flow import advance, default_ctx
    from pipeline.ingest import IngestError

    ctx = ctx or default_ctx(os.environ["PIPELINE_STEP"])
    if "start" in inp:
        start = inp["start"]
        file = start.get("file") or (mailbox_file(ctx.s3(), start["upload"]) if "upload" in start else None)
        try:
            dataset = start.get("dataset") or stored_upload(ctx.s3(), file)
        except IngestError as e:
            return {"outputs": {"status": "file_refused", "reason": str(e)}}
        inp = {"run_id": inp["run_id"], "start": {"dataset": dataset, "trigger": start["trigger"]}}
    return {"outputs": advance(ctx, inp)}


def task_check_decision(inp: dict, ctx=None) -> dict:
    """{"run_id", "decision"} -> {"status": "valid" | "rejected", ...}; the run is not changed."""
    from pipeline.flow import check_decision, default_ctx

    return {"outputs": check_decision(ctx or default_ctx(os.environ["PIPELINE_STEP"]), inp)}


def task_chat(inp: dict, ctx=None) -> dict:
    """{"run_id", "question", "history"} -> one chat turn with the agent at the run's pause;
    the run is not changed and nothing is executed (flow.chat)."""
    from pipeline.flow import chat, default_ctx

    return {"outputs": chat(ctx or default_ctx(os.environ["PIPELINE_STEP"]), inp)}


def task_find_dataset(inp: dict, s3=None) -> dict:
    """{"dataset": a file name or a SHA-256} -> a dataset already stored, as a run's start needs it
    ({"status": "found", "dataset"}), or {"status": "not_found" | "ambiguous", "reason"}. Listing goes
    through tools.storage (no probe objects). The file is read back: the run starts only on what
    the rules accept today."""
    from pipeline.ingest import RAW_BUCKET, RAW_PREFIX, load_csv
    from tools.storage import get_verified, iter_objects

    s3, wanted = s3 or s3_client(), str(inp["dataset"]).strip()
    keys = [o["Key"] for o in iter_objects(s3, RAW_BUCKET, RAW_PREFIX)]
    matches = [k for k in keys if wanted in (k.split("/")[1], k.split("/", 2)[2])]
    if not matches:
        return {"outputs": {"status": "not_found", "reason": f"no stored dataset named {wanted!r}, or with that SHA-256"}}
    if len(matches) > 1:
        hashes = sorted(k.split("/")[1][:12] for k in matches)
        return {"outputs": {"status": "ambiguous", "reason": f"{len(matches)} stored files match {wanted!r} (SHA-256 "
                                                             f"{', '.join(hashes)}…): give the SHA-256"}}
    key = matches[0]
    data, info = get_verified(s3, RAW_BUCKET, key)
    _, loaded = load_csv(data, key.rsplit("/", 1)[1])
    dataset = {"bucket": RAW_BUCKET, "key": key, "sha256": info["sha256"], "version_id": info["version_id"], "info": loaded}
    return {"outputs": {"status": "found", "dataset": dataset, "name": key.rsplit("/", 1)[1]}}


def task_ingest(inp: dict) -> dict:
    """{"run_id", "file": {"name", "data_b64"}} -> the stored raw file and its profile. The
    file comes in the inputs: the host or the interface reads it, the data step stores it."""
    from pipeline.ingest import load_raw
    from pipeline.profiling import build_profile

    s3 = s3_client()
    dataset = stored_upload(s3, inp["file"])
    frame, info = load_raw(s3, dataset)
    profile = build_profile(frame, info)
    ref = store_profile(s3, inp["run_id"], profile)
    return {"outputs": {"dataset": dataset, "profile_ref": ref, "profile": profile},
            "artifacts": [ref | {"kind": "profile"}]}


def task_profile(inp: dict) -> dict:
    """{"run_id", "dataset": stored raw file ref, "target", optional "kinds" (the person's
    retypings) and "task_type"} -> the profile with the target's analysis (task type, class
    balance or distribution, suspected leakage)."""
    from pipeline.ingest import load_raw
    from pipeline.profiling import build_profile

    s3 = s3_client()
    frame, info = load_raw(s3, inp["dataset"])
    choices = {"target": inp["target"], "kinds": inp.get("kinds") or {}, "task_type": inp.get("task_type")}
    profile = build_profile(frame, info, **choices)
    ref = store_profile(s3, inp["run_id"], profile, choices)
    return {"outputs": {"profile_ref": ref, "profile": profile}, "artifacts": [ref | {"kind": "target_profile"}]}


# --- the interface's relay (Block M, tools/mailbox.py) ------------------------------------------

def task_relay_sync(inp: dict, s3=None) -> dict:
    """{"publish": {state key: document}, "seen_uploads": [ids], "seen_items": [keys], "wait_s"}
    -> {"published", "uploads", "items"}: write the run states the host gives, then return the
    uploads and decision items it has not handled yet (waiting up to wait_s for one). Moves
    messages only: what to do with them is the host's (host/mailbox.py)."""
    from tools import mailbox

    s3 = s3 or s3_client()
    published = mailbox.publish(s3, inp.get("publish") or {})
    found = mailbox.new_items(s3, inp.get("seen_uploads") or [], inp.get("seen_items") or [],
                              float(inp.get("wait_s") or 0))
    return {"outputs": {"published": published} | found}


# --- registry -------------------------------------------------------------------------------

def task_family_production(inp: dict, s3=None) -> dict:
    """{} -> {"families": [{"family", "run_id", "identity"}]}: the production pointer of every
    family (tools/registry.py), read by the registry identity and handed by the host to the model
    step, whose identity cannot read the registry. Names, field names and kinds only: no data."""
    from tools.registry import family_pointers

    pointers = family_pointers(s3 or s3_client())
    return {"outputs": {"families": [{"family": p["family"], "run_id": p["run_id"], "identity": p["identity"]}
                                     for p in pointers if p.get("identity")]}}


def task_approve(inp: dict) -> dict:
    from tools.registry import record_approval

    return {"outputs": record_approval(s3_client(), inp["run_id"], decision=inp["decision"],
                                       approver=inp["approver"], reason=inp["reason"])}


# --- release (the only step with cluster credentials) ------------------------------------

def _requested(inp: dict) -> dict:
    """Who asked, how and for what, as the host built it (checked by the report's validation)."""
    return dict(inp["requested"])


def _stored_report(s3, report: dict) -> dict:
    from tools.release import write_report

    ref = write_report(s3, report)
    return {"outputs": {"report": report, "report_ref": ref}, "artifacts": [ref | {"kind": "deployment_report"}]}


def task_release_prepare(inp: dict) -> dict:
    """Check the candidate; hand its verified model file and input schema to the host-side
    image build. A refusal is reported here, before anything is built."""
    from tools import release

    s3 = s3_client()
    try:
        return {"outputs": release.prepared(s3, inp["target_run_id"], release.KubectlCluster())}
    except release.ReleaseRefused as e:
        return _stored_report(s3, release.closed_report(
            deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="refused",
            reason=str(e)))


def task_release_rollback(inp: dict) -> dict:
    from tools import release

    s3 = s3_client()
    report = release.rollback(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                              requested=_requested(inp), family=inp["family"])
    return _stored_report(s3, report)


def task_release_restore(inp: dict) -> dict:
    """The demo reset (host/demo_reset.py): an endpoint back to a model it served before."""
    from tools import release

    s3 = s3_client()
    report = release.restore(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                             requested=_requested(inp), endpoint_number=int(inp["endpoint"]), family=inp["family"],
                             run_id=inp["run_id"])
    return _stored_report(s3, report)


def task_release_retire(inp: dict) -> dict:
    from tools import release

    s3 = s3_client()
    report = release.retire(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                            requested=_requested(inp), family=inp["family"])
    return _stored_report(s3, report)


def task_release_failed(inp: dict) -> dict:
    """The host could not build or push the image: record the failed release."""
    from tools import release

    target = inp.get("target")
    return _stored_report(s3_client(), release.closed_report(
        deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="failed",
        reason=inp["reason"], target=target, phases=inp.get("host_phases", []),
        pipeline=(target or {}).get("pipeline")))


def task_release_status(inp: dict) -> dict:
    from tools import release

    return {"outputs": release.status(release.KubectlCluster(), inp.get("family"))}


TASKS = {
    "advance": task_advance,
    "check_decision": task_check_decision,
    "relay_sync": task_relay_sync,
    "chat": task_chat,
    "ingest": task_ingest,
    "profile": task_profile,
    "find_dataset": task_find_dataset,
    "approve": task_approve,
    "family_production": task_family_production,
    "release_prepare": task_release_prepare,
    "release_rollback": task_release_rollback,
    "release_restore": task_release_restore,
    "release_retire": task_release_retire,
    "release_failed": task_release_failed,
    "release_status": task_release_status,
}


def run(task: str, inputs: dict) -> dict:
    if task not in NO_RUN_ID:
        check_run_id(inputs["run_id"])
    result = {"artifacts": []} | TASKS[task](inputs)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result["cpu_s"] = round(usage.ru_utime + usage.ru_stime, 3)
    result["step_runtime_s"] = round(time.monotonic() - _STARTED, 3)
    return result


def main() -> int:
    """Entry point of a step container."""
    if len(sys.argv) != 2 or sys.argv[1] not in TASKS:
        print(f"usage: python -m pipeline.tasks {{{'|'.join(TASKS)}}} < inputs.json", file=sys.stderr)
        return 2
    task = sys.argv[1]
    step = os.environ.get("PIPELINE_STEP")
    if not runs_in(task, step):
        print(f"task {task} runs in the {STEP_OF[task]} step, not in {step!r}", file=sys.stderr)
        return 2
    inputs = json.load(sys.stdin)
    # stdout carries only the result: anything a library prints goes to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        result = run(task, inputs)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
