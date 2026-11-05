"""Host-side plumbing: start one-shot step containers (standard library only).

Everything on the host that starts containers goes through here: the release command
(host/release.py), the approval command (host/approve.py) and, from Block K, the code
that runs the pipeline. It runs where Docker is (WSL, and the self-hosted CI runner)
and holds no storage or MLflow credentials itself: each container gets only its own
step's identity (infra/docker-compose.yml).

One container call is a task (pipeline/tasks.py): JSON inputs on stdin, one JSON result
on stdout, logs on stderr:

    run_task("release_status", "release", {})

Moved from pipeline_classic/run.py in Phase 6 Block 1; the classic pipeline's fixed
stage sequence (execute, run) was deleted then (kept at tag classic-final).

Secrets come from MLOPS_ENV_FILE (default: the repository's .env), so the CI runner's
checkout uses the one .env in ~/MLOps-Project without copying it.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from host import notify
from tools import run_record as rr

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.environ.get("MLOPS_ENV_FILE") or ROOT / ".env")
COMPOSE = ["docker", "compose", "--env-file", str(ENV_FILE), "-f", str(ROOT / "infra" / "docker-compose.yml")]
IMAGE = "mlops-pipeline:local"
TASKS_MODULE = "pipeline.tasks"
TASK_TIMEOUT_S = 1800
# What the pipeline image contains (infra/pipeline/Dockerfile, .dockerignore): uncommitted
# changes here would make the recorded commit lie about the code that ran.
IMAGE_PATHS = ["pytest.ini", "tools", "pipeline", "agents", "serving", "configs",
               "experiments", "tests", "infra/pipeline", ":(exclude)experiments/results", ":(exclude)experiments/manifests",
               ":(exclude)experiments/datasets.yaml", ":(exclude)experiments/*.md"]


class PipelineError(RuntimeError):
    """The host cannot start or finish a task (dirty tree, image, services, arguments)."""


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


def trigger(by: str | None = None, is_test: bool = False) -> dict:
    """Who starts this and how: under CI, the GitHub user who started the workflow and
    the link to its run; otherwise --by or git user.name. is_test marks a test run (left out
    of analysis by default), carried into its audit records."""
    if is_test:
        return trigger(by) | {"is_test": True}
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
    """A gate config as a task will receive it: a path under configs/ and its SHA-256.
    The task recomputes the hash inside the image and refuses a mismatch
    (pipeline/tasks.py load_gate_ref)."""
    full = (ROOT / path).resolve()
    if (ROOT / "configs") not in full.parents or not full.is_file():
        raise PipelineError(f"the gate must be a file under configs/: {path!r}")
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
    """RustFS and MLflow must be up and healthy (tasks run with --no-deps)."""
    raw = _out(*COMPOSE, "ps", "--format", "json", "rustfs", "mlflow")
    rows = json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line]
    health = {row["Service"]: row.get("Health") for row in rows}
    unhealthy = {s: health.get(s) for s in ("rustfs", "mlflow") if health.get(s) != "healthy"}
    if unhealthy:
        raise PipelineError(f"services not healthy: {unhealthy}; start them with docker compose up -d --wait")


def run_container(cmd: list[str], document: dict, label: str, timeout: float = TASK_TIMEOUT_S) -> dict:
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


def run_task(task: str, step: str, inputs: dict, timeout: float = TASK_TIMEOUT_S) -> dict:
    """One task of pipeline/tasks.py in its step's container (that step's identity only)."""
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", step, "python", "-m", TASKS_MODULE, task]
    return run_container(cmd, inputs, task, timeout=timeout)


def store_with_recorder(kind: str, document: dict) -> dict:
    """Write a run record or approval record with the write-only recorder identity."""
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", "recorder", "python", "-m", "tools.run_record", kind]
    res = run_container(cmd, document, "recorder", timeout=300)
    if res["status"] != "completed":
        raise PipelineError(f"recorder failed: {res['error']}")
    return res["result"]
