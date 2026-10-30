"""Classic pipeline orchestrator, run on the host (standard library only).

    python3 -m pipeline_classic.run --upload upload-01
    python3 -m pipeline_classic.run --upload upload-05 --gate configs/ablations/group_distribution_on.yaml

It starts the step containers, so it runs where Docker is (WSL now, the self-hosted
CI runner later), and it holds no storage or MLflow credentials itself. One run:
  1. builds the pipeline image from the current commit (a tree with uncommitted
     changes to image files is refused unless --allow-dirty) and checks that the
     image carries that commit;
  2. runs the stages of pipeline_classic/steps.py in order, each in its own step
     container with only that step's identity: JSON inputs on stdin, one JSON
     result on stdout;
  3. stops at the first stop decision or failure. After QA the registry records the
     gate decision either way, so no candidate is left undecided;
  4. validates the run record (tools/run_record.py) and stores it with the recorder
     identity at reports/runs/<run_id>/run_record.json; --out also keeps a local copy;
  5. announces the outcome on Discord, and in the job summary under CI
     (pipeline_classic/notify.py), unless --no-notify; also when it cannot finish.
A run never reaches production: it ends at best awaiting human approval
(pipeline_classic/approve.py).

The agentic pipeline runs through this same code (pipeline_agentic/run.py): execute()
and run() take the pipeline's name, its decision layer and the stage runner, and nothing
else differs.

Secrets come from MLOPS_ENV_FILE (default: the repository's .env), so the CI runner's
checkout uses the one .env in ~/MLOps-Project without copying it.

Exit code: 0 awaiting approval, 2 stopped by a decision, 1 failed.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from pipeline_classic import notify
from tools import run_record as rr

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.environ.get("MLOPS_ENV_FILE") or ROOT / ".env")
COMPOSE = ["docker", "compose", "--env-file", str(ENV_FILE), "-f", str(ROOT / "infra" / "docker-compose.yml")]
IMAGE = "mlops-pipeline:local"
DEFAULT_GATE = "configs/quality_gate.yaml"
PIPELINE = "classic"
DECISION_LAYER = {"kind": "fixed_rules", "module": "pipeline_classic/rules.py"}
STAGE_TIMEOUT_S = 1800
# tools/data.py (_UPLOAD_ID), mirrored here: the host side imports no pipeline library.
UPLOAD_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
# What the pipeline image contains (infra/pipeline/Dockerfile, .dockerignore): uncommitted
# changes here would make the recorded commit lie about the code that ran.
IMAGE_PATHS = ["pytest.ini", "tools", "pipeline_classic", "pipeline_agentic", "agents", "serving", "configs",
               "experiments", "tests", "infra/pipeline", ":(exclude)experiments/results", ":(exclude)experiments/manifests",
               ":(exclude)experiments/datasets.yaml", ":(exclude)experiments/*.md"]


class PipelineError(RuntimeError):
    """The orchestrator cannot start a run (dirty tree, image, services, arguments)."""


def _out(*cmd) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def git_state() -> tuple[str, bool]:
    commit = _out("git", "-C", str(ROOT), "rev-parse", "HEAD")
    dirty = bool(_out("git", "-C", str(ROOT), "status", "--porcelain", "--", *IMAGE_PATHS))
    return commit, dirty


def git_user() -> str:
    try:
        return _out("git", "-C", str(ROOT), "config", "user.name") or os.environ.get("USER", "unknown")
    except subprocess.CalledProcessError:
        return os.environ.get("USER", "unknown")


def trigger(by: str | None = None) -> dict:
    """Who starts this and how: under CI, the GitHub user who started the workflow and
    the link to its run; otherwise --by or git user.name."""
    if os.environ.get("CI") == "true":
        ci_run = notify.ci_run_url()
        if not ci_run:
            raise PipelineError("CI=true but no GitHub Actions run to link (GITHUB_SERVER_URL, GITHUB_REPOSITORY, "
                                "GITHUB_RUN_ID unset)")
        return {"by": by or os.environ.get("GITHUB_ACTOR") or git_user(), "via": "ci", "ci_run": ci_run}
    return {"by": by or git_user(), "via": "manual"}


def announce(content: str, enabled: bool = True) -> None:
    if enabled:
        notify.announce(content, env_file=ENV_FILE)


def gate_ref(path: str) -> dict:
    """The gate config as the run will name it: a path under configs/ and its SHA-256.
    Each step recomputes the hash inside the image and refuses a mismatch."""
    full = (ROOT / path).resolve()
    if (ROOT / "configs") not in full.parents or not full.is_file():
        raise PipelineError(f"--gate must be a file under configs/: {path!r}")
    return {"path": full.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(full.read_bytes()).hexdigest()}


def build_image(commit: str) -> str:
    """Build the pipeline image stamped with `commit`; returns the image id."""
    subprocess.run(COMPOSE + ["--profile", "pipeline", "build", "--quiet", "--build-arg", f"GIT_COMMIT={commit}",
                              "data"], check=True)
    info = json.loads(_out("docker", "image", "inspect", IMAGE))[0]
    env = dict(item.split("=", 1) for item in info["Config"]["Env"])
    if env.get("PIPELINE_GIT_COMMIT") != commit:
        raise PipelineError(f"{IMAGE} carries commit {env.get('PIPELINE_GIT_COMMIT')!r}, expected {commit}")
    return info["Id"]


def check_services() -> None:
    """RustFS and MLflow must be up and healthy (steps run with --no-deps)."""
    raw = _out(*COMPOSE, "ps", "--format", "json", "rustfs", "mlflow")
    rows = json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line]
    health = {row["Service"]: row.get("Health") for row in rows}
    unhealthy = {s: health.get(s) for s in ("rustfs", "mlflow") if health.get(s) != "healthy"}
    if unhealthy:
        raise PipelineError(f"services not healthy: {unhealthy}; start them with docker compose up -d --wait")


def run_container(cmd: list[str], document: dict, label: str, timeout: float = STAGE_TIMEOUT_S) -> dict:
    """Run a one-shot container with `document` as JSON on stdin. Its stderr is shown
    live; its last stdout line must be the JSON result."""
    started = rr.utc_now()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    tail = deque(maxlen=12)

    def pump_stderr():
        for line in proc.stderr:
            sys.stderr.write(f"  [{label}] {line}")
            if line.strip() and not line.startswith(" Container "):
                tail.append(line.rstrip())

    reader = threading.Thread(target=pump_stderr, daemon=True)
    reader.start()
    killer = threading.Timer(timeout, proc.kill)
    killer.start()
    try:
        proc.stdin.write(json.dumps(document))
        proc.stdin.close()
        stdout = proc.stdout.read()
        proc.wait()
    finally:
        killer.cancel()
    reader.join()
    ended = rr.utc_now()
    lines = [line for line in stdout.splitlines() if line.strip()]
    if proc.returncode == 0 and lines:
        try:
            return {"status": "completed", "result": json.loads(lines[-1]), "error": None,
                    "started_at": started, "ended_at": ended}
        except json.JSONDecodeError:
            tail.append(f"last stdout line is not JSON: {lines[-1][:200]}")
    error = "\n".join(tail) or f"exit code {proc.returncode}"
    if proc.returncode < 0:
        error = f"killed after {timeout}s\n{error}"
    return {"status": "failed", "result": None, "error": error, "started_at": started, "ended_at": ended}


def run_stage(stage: str, step: str, inputs: dict, module: str = "pipeline_classic.steps") -> dict:
    """One stage in its step container; the agentic pipeline passes module="pipeline_agentic.steps"."""
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", step, "python", "-m", module, stage]
    return run_container(cmd, inputs, stage)


def store_with_recorder(kind: str, document: dict) -> dict:
    """Write a run record or approval record with the write-only recorder identity."""
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", "recorder", "python", "-m", "tools.run_record", kind]
    res = run_container(cmd, document, "recorder", timeout=300)
    if res["status"] != "completed":
        raise PipelineError(f"recorder failed: {res['error']}")
    return res["result"]


def start_record(*, pipeline: str, decision_layer: dict, upload_id: str, gate: dict, author: str, via: str,
                 code: dict, ci_run: str | None = None) -> dict:
    """A new run record for one upload; the dataset is filled in by the data stage."""
    return rr.start(run_id=rr.new_run_id(pipeline), pipeline=pipeline, decision_layer=decision_layer,
                    trigger={"by": author, "via": via} | ({"ci_run": ci_run} if ci_run else {}), code=code, gate=gate,
                    dataset={"id": upload_id, "bucket": None, "key": None, "version_id": None, "sha256": None})


def record_stage(record: dict, name: str, step: str, res: dict) -> tuple[bool, dict]:
    """Add what one stage container returned (run_container) to the run record: the stage,
    its decision and its concerns; for the data stage also the upload as received and the
    data gate result. Returns (completed, result)."""
    result = res["result"] or {}
    rr.add_stage(record, stage=name, step=step, status=res["status"], started_at=res["started_at"],
                 ended_at=res["ended_at"], outputs=result.get("outputs"), error=res["error"],
                 cpu_s=result.get("cpu_s"), step_runtime_s=result.get("step_runtime_s"), llm=result.get("llm"))
    if result.get("decision"):
        rr.add_decision(record, stage=name, at=res["ended_at"], **result["decision"])
    for concern in result.get("concerns", []):
        rr.add_concern(record, stage=name, **concern)
    if name == "data":
        upload = (result.get("outputs") or {}).get("upload")
        if upload:
            record["dataset"] |= {k: upload[k] for k in ("bucket", "key", "version_id", "sha256")}
        record["gate"]["results"]["data"] = result.get("gate")
    return res["status"] == "completed", result


def execute(*, upload_id: str, gate: dict, author: str, via: str, code: dict, runner=run_stage,
            ci_run: str | None = None, pipeline: str = PIPELINE, decision_layer: dict = DECISION_LAYER) -> dict:
    """Run every stage for one upload and return the finished (unvalidated) run record.
    `runner(stage, step, inputs)` runs one stage; tests pass a fake."""
    record = start_record(pipeline=pipeline, decision_layer=decision_layer, upload_id=upload_id, gate=gate,
                          author=author, via=via, code=code, ci_run=ci_run)
    run_id = record["run_id"]

    def stage(name: str, step: str, inputs: dict) -> tuple[bool, dict]:
        return record_stage(record, name, step, runner(name, step, {"run_id": run_id} | inputs))

    def failed(name: str) -> dict:
        last_line = record["stages"][-1]["error"].splitlines()[-1]
        return rr.finish(record, "failed", stage=name, reason=f"stage {name} failed: {last_line}")

    def stopped(name: str) -> dict:
        return rr.finish(record, "stopped", stage=name, reason=record["decisions"][-1]["reason"])

    ok, data = stage("data", "data", {"upload_id": upload_id, "gate": gate})
    if not ok:
        return failed("data")
    if data["decision"]["decision"] == "stop":
        return stopped("data")

    ok, training = stage("training", "training", {
        "pipeline": pipeline, "author": author, "dataset_id": upload_id,
        "upload_sha256": record["dataset"]["sha256"], "processed": data["outputs"]["processed"]})
    if not ok:
        return failed("training")
    if training["decision"]["decision"] == "stop":
        return stopped("training")

    ok, register = stage("register", "registry", {"mlflow": training["outputs"]["mlflow"],
                                                  "model_sha256": training["outputs"]["model_sha256"]})
    if not ok:
        return failed("register")
    record["candidate"] = register["outputs"]["candidate"]

    ok, qa = stage("qa", "qa", {"gate": gate})
    if not ok:
        return failed("qa")
    record["gate"]["results"]["qa"] = qa["gate"]
    record["artifacts"] += qa["artifacts"]

    ok, _ = stage("record_gate_decision", "registry", {"decision": qa["decision"],
                                                       "reports": qa["outputs"]["reports"]})
    if not ok:
        return failed("record_gate_decision")
    if qa["decision"]["decision"] == "stop":
        return stopped("qa")
    return rr.finish(record, "awaiting_approval", stage="qa", reason=qa["decision"]["reason"])


EXIT_CODES = {"awaiting_approval": 0, "stopped": 2, "failed": 1}


def main(*, pipeline: str = PIPELINE, decision_layer: dict = DECISION_LAYER, runner=run_stage,
         description: str = __doc__, label: str = "Pipeline run") -> int:
    """Command line of both orchestrators; pipeline_agentic/run.py passes its own layer and runner."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", required=True, help="upload id, e.g. upload-01")
    parser.add_argument("--gate", default=DEFAULT_GATE, help=f"gate config under configs/ (default {DEFAULT_GATE})")
    parser.add_argument("--author", default=None, help="who triggers the run (default: the GitHub user under CI, else git user.name)")
    parser.add_argument("--out", type=Path, help="also write the run record to this directory")
    parser.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (recorded)")
    parser.add_argument("--no-notify", action="store_true", help="no Discord message (e.g. batches of study runs)")
    args = parser.parse_args()
    try:
        return run(args, pipeline=pipeline, decision_layer=decision_layer, runner=runner)
    except Exception as e:
        announce(notify.error_message(f"{label} of upload {args.upload!r}", str(e)), not args.no_notify)
        raise


def run(args, *, pipeline: str = PIPELINE, decision_layer: dict = DECISION_LAYER, runner=run_stage) -> int:
    if not UPLOAD_ID_PATTERN.match(args.upload):
        raise PipelineError(f"invalid upload id {args.upload!r}")
    started_by = trigger(args.author)
    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise PipelineError("uncommitted changes in files that go into the image: commit them or pass --allow-dirty")
    gate = gate_ref(args.gate)
    image_id = build_image(commit)
    check_services()

    record = execute(upload_id=args.upload, gate=gate, author=started_by["by"], via=started_by["via"],
                     ci_run=started_by.get("ci_run"),
                     code={"git_commit": commit, "git_dirty": dirty, "image_id": image_id},
                     runner=runner, pipeline=pipeline, decision_layer=decision_layer)
    rr.validate(record)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{record['run_id']}.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    stored = store_with_recorder("record", record)

    outcome = record["outcome"]
    print(f"\n{record['run_id']}: {outcome['status']} at {outcome['stage']}: {outcome['reason']}", file=sys.stderr)
    print(json.dumps({"run_id": record["run_id"], "outcome": outcome, "run_record": stored}))
    announce(notify.pipeline_message(record), not args.no_notify)
    return EXIT_CODES[outcome["status"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
