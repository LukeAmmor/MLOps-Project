"""Tasks run inside the step containers, one per container call:

    python -m pipeline.tasks <task> < inputs.json     (one JSON result on stdout)

Each task runs in the container of its step, with only that step's credentials
(infra/docker-compose.yml): it calls the shared tools and prints one JSON result. Logs go
to stderr. The host starts them (host/containers.py run_task). A task never decides
anything: what to do comes in its inputs (a person's decision, or the fixed canary rule
for release_deploy).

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
    release_prepare       release   registry (approval, model file)    (refusal report)
    release_deploy        release   registry, cluster                  cluster, reports/deployments/<id>/
    release_rollback      release   registry, cluster                  cluster, reports/deployments/<id>/
    release_failed        release   -                                  reports/deployments/<id>/
    release_status        release   cluster                            -

The release tasks run after a human approval, driven by host/release.py; their record is
the deployment report (tools/release.py). Only release_deploy has a decision point (after
the canary checks), decided by the fixed canary rule (tools/release.py canary_rule).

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
    "approve": "registry",
    "release_prepare": "release",
    "release_deploy": "release",
    "release_rollback": "release",
    "release_failed": "release",
    "release_status": "release",
}
RELEASE_TASKS = {task for task, step in STEP_OF.items() if step == "release"}
NO_RUN_ID = RELEASE_TASKS | {"relay_sync"}   # release tasks check their own ids; the relay serves every run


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
    """Check the approval and the model file; hand the verified file to the host-side
    image build. A refusal is reported here, before anything is built."""
    from tools import release

    s3 = s3_client()
    try:
        target, model_bytes = release.resolve_target(s3, inp["target_run_id"])
    except release.ReleaseRefused as e:
        return _stored_report(s3, release.closed_report(
            deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="refused",
            reason=str(e)))
    return {"outputs": {"target": target, "model_b64": release.model_b64(model_bytes)}}


def task_release_deploy(inp: dict) -> dict:
    from tools import release

    s3 = s3_client()
    report = release.deploy(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                            run_id=inp["target_run_id"], image=inp["image"], requested=_requested(inp),
                            decide=release.canary_rule, host_phases=inp.get("host_phases", []))
    return _stored_report(s3, report)


def task_release_rollback(inp: dict) -> dict:
    from tools import release

    s3 = s3_client()
    report = release.rollback(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                              requested=_requested(inp))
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

    return {"outputs": release.status(release.KubectlCluster())}


TASKS = {
    "advance": task_advance,
    "check_decision": task_check_decision,
    "relay_sync": task_relay_sync,
    "chat": task_chat,
    "ingest": task_ingest,
    "profile": task_profile,
    "approve": task_approve,
    "release_prepare": task_release_prepare,
    "release_deploy": task_release_deploy,
    "release_rollback": task_release_rollback,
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
