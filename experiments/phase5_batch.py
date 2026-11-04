"""Phase 5 batch driver (host side, standard library only): one session of the main matrix of
experiments/phase5_protocol.md, started by the Experiment workflow (.github/workflows/experiment.yml).

    python3 -m experiments.phase5_batch --pipeline-repeats 1-3 --release-repeats none
    python3 -m experiments.phase5_batch --pipeline-repeats 4-5 --release-repeats 1-5
    python3 -m experiments.phase5_batch --pipeline-repeats 1-3 --release-repeats none --dry-run

One session:
  1. prechecks; the session does not start on any difference from the pre-registration: the
     commit is the one tagged PREREGISTRATION_TAG (so it descends from FROZEN_TAG), the tree is
     clean, the agents' prompt and definition hashes are the frozen ones, the gate configs
     have their pre-registered SHA-256, Ollama runs OLLAMA_VERSION with MODEL_DIGEST, the
     registry's production model is PRODUCTION (pipeline runs), the cluster serves it as
     stable with no canary (releases), and no planned repeat is already complete in an
     earlier session;
  2. the plan: each pipeline repeat runs its 28 cells (pipeline x upload x gate) in a random
     order drawn from seed 2026 + repeat; each release repeat runs the classic healthy
     release, the agentic healthy release, then the four fault releases in a random order
     from the same seed rule;
  3. warm-up: one short chat to Ollama with the agents' settings before the session's first
     agentic item (not a run), so that item does not carry a cold model load;
  4. each item through the orchestrators the CI workflows call, one at a time, with
     --no-notify and --out. An item that ends failed (exit 1: a crash, never a decision) is
     run once more and both are kept; anything a decision layer does is a result;
  5. one manifest line per item (JSON lines, written as it goes, so a session cut short
     keeps what ran), then one Discord message and job summary for the whole session.

--dry-run does the prechecks and the warm-up and prints the plan: no run, no release, no
manifest, nothing stored. The Discord message says it was a dry run.

Each item keeps its orchestrator's own limits (30 min per pipeline stage, 15 min per
release stage); the Experiment job's time limit bounds the session.

Exit code: 0 every planned item ran (whatever its outcome), 1 the session could not start
or stopped early; 130 interrupted (the workflow's Notify step reports a cancelled job).
"""
import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # run as a script as well as with -m
    sys.path.insert(0, str(ROOT))

from agents import definitions  # noqa: E402  (standard library only)
from pipeline_classic import notify  # noqa: E402

PREREGISTRATION_TAG = "phase5-preregistration"
FROZEN_TAG = "agents-frozen-v1"
# tests/test_agents.py FROZEN (a test keeps the two equal): (agent, version) -> (prompt, definition) SHA-256.
FROZEN_AGENTS = {
    ("data", 1): ("1edd2352be1901289356f6fcd5d27a00276d9e8b3de10c12482fb10a4bcc0b65",
                  "771aed59d574d428bf35b4d3098fda4b06c69594860e47cfc2dc98163b7ae908"),
    ("training", 1): ("c82b0106f9dcd3eb5fbee904f66994c1aeec61e4ee3795a5d6392643a422018d",
                      "8d02763d9ec3d5d6714e958bf9f28365ef367090861a34cfb9b034057166b053"),
    ("qa", 1): ("51744fd8fde83b84c7c615626dcea0997214cf7aeccd098303c20d8cf5ed9752",
                "bad99cc61a99a4e30764b9a14bd6a46332157f6ca8c959ccb9398853fe663a71"),
    ("release", 1): ("ff170d8f1606de182914bd12a2325e2e1d58b70a59dabdc21c39c14a8b9439a6",
                     "4a9a770dea123b44e7757df5c85d56edf9827314ca02c85e0b2b0c261cf9ecf0"),
}
GATES = {
    "study": ("configs/quality_gate.yaml", "202b4306ebdeebfe4915997d5ed0fafb4c4b0684c35ededb047deb0ccbab1890"),
    "ablation": ("configs/ablations/group_distribution_on.yaml",
                 "6b0d15bb70d906c26066a0cad6193839bd8605d5f901066a466d2a0d217b4334"),
}
OLLAMA_VERSION = "0.40.13"
MODEL_DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
PRODUCTION = "agentic-20261030T231025Z-68579f"
# One approved model per decision layer, with identical predictions (protocol, Main: releases).
RELEASE_TARGETS = {"classic": "classic-20261024T162052Z-f2f41d", "agentic": PRODUCTION}

PIPELINES = ("classic", "agentic")
UPLOADS = tuple(f"upload-0{i}" for i in range(1, 8))
FAULTS = ("crash", "wrong_scores")
REPEATS = range(1, 6)
SEED = 2026
CELLS_PER_REPEAT = {"pipeline": len(PIPELINES) * len(UPLOADS) * len(GATES), "release": 6}
EXIT_FAILED = 1  # both orchestrators: 1 failed (pipeline: 0 awaiting approval, 2 stopped; release: 0, 2, 3)

DEFAULT_OUT_ROOT = Path.home() / "MLOps-Project" / "experiments" / "results" / "phase5"
OLLAMA_URL = "http://host.docker.internal:11434"
WARMUP_TIMEOUT_S = 180

# Run inside the pipeline image (Ollama is reachable from containers only, CLAUDE.md), with the
# agents' own client, so the check and the warm-up use exactly the agents' settings.
OLLAMA_RUNTIME = ("import json; from agents import definitions; from agents.llm import OllamaChat; "
                  "print(json.dumps(OllamaChat.from_env(num_ctx=definitions.NUM_CTX).runtime()))")
OLLAMA_WARMUP = ("import json, time; from agents import definitions; from agents.llm import OllamaChat; "
                 "chat = OllamaChat.from_env(num_ctx=definitions.NUM_CTX); t = time.monotonic(); "
                 "r = chat([{'role': 'user', 'content': 'Reply with one word: ready.'}], [], %d); "
                 "print(json.dumps({'load_s': r['load_s'], 'wall_s': round(time.monotonic() - t, 3), "
                 "'prompt_tokens': r['prompt_tokens'], 'output_tokens': r['output_tokens']}))" % WARMUP_TIMEOUT_S)
PRODUCTION_READ = ("import json; from tools import registry, storage; "
                   "p = registry.get_production(storage.s3_client()); print(json.dumps({'run_id': p and p['run_id']}))")


class SessionError(RuntimeError):
    """The session cannot start (a precheck failed) or cannot go on."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_repeats(text: str) -> list[int]:
    """'none', '3', '1-3' or '1,4' -> sorted repeat numbers within REPEATS."""
    text = text.strip().lower()
    if text in ("", "none"):
        return []
    repeats = set()
    for part in text.split(","):
        low, sep, high = part.strip().partition("-")
        try:
            first, last = int(low), int(high if sep else low)
        except ValueError:
            raise SessionError(f"repeats must look like 'none', '2', '1-3' or '1,4': {text!r}") from None
        if first > last or first not in REPEATS or last not in REPEATS:
            raise SessionError(f"repeats must lie within {REPEATS.start}-{REPEATS.stop - 1}: {text!r}")
        repeats.update(range(first, last + 1))
    return sorted(repeats)


# --- plan ---------------------------------------------------------------------------------------

def pipeline_items(repeat: int) -> list[dict]:
    cells = [{"pipeline": p, "upload": u, "gate": g} for p in PIPELINES for u in UPLOADS for g in GATES]
    random.Random(SEED + repeat).shuffle(cells)
    return [{"kind": "pipeline", "repeat": repeat, "position": i, **cell} for i, cell in enumerate(cells, 1)]


def release_items(repeat: int) -> list[dict]:
    healthy = [{"layer": layer, "fault": None} for layer in ("classic", "agentic")]  # alternate: a real canary each
    faults = [{"layer": layer, "fault": f} for layer in ("classic", "agentic") for f in FAULTS]
    random.Random(SEED + repeat).shuffle(faults)
    return [{"kind": "release", "repeat": repeat, "position": i, "run": RELEASE_TARGETS[c["layer"]], **c}
            for i, c in enumerate(healthy + faults, 1)]


def plan(pipeline_repeats: list[int], release_repeats: list[int]) -> list[dict]:
    """Pipeline runs first, then releases (protocol, Sessions)."""
    return ([item for r in pipeline_repeats for item in pipeline_items(r)]
            + [item for r in release_repeats for item in release_items(r)])


def cell_key(item: dict) -> tuple:
    """A plan item ("kind") or a manifest entry ("type") -> its cell within its repeat."""
    if (item.get("kind") or item["type"]) == "pipeline":
        return ("pipeline", item["repeat"], item["pipeline"], item["upload"], item["gate"])
    return ("release", item["repeat"], item["layer"], item["fault"])


def is_agentic(item: dict) -> bool:
    return item.get("pipeline") == "agentic" or item.get("layer") == "agentic"


def command(item: dict, session_dir: Path) -> list[str]:
    if item["kind"] == "pipeline":
        return [sys.executable, "-m", f"pipeline_{item['pipeline']}.run", "--upload", item["upload"],
                "--gate", GATES[item["gate"]][0], "--no-notify", "--out", str(session_dir / "runs")]
    fault = ["--fault", item["fault"]] if item["fault"] else []
    return [sys.executable, "-m", "pipeline_classic.release", "deploy", "--run", item["run"], *fault,
            "--no-notify", "--out", str(session_dir / "deployments")]


# --- prechecks ----------------------------------------------------------------------------------

def _git(*args: str) -> str:
    res = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise SessionError(f"git {' '.join(args)}: {res.stderr.strip() or f'exit {res.returncode}'}")
    return res.stdout.strip()


def check_code(git=_git) -> dict:
    head = git("rev-parse", "HEAD")
    try:
        tagged = git("rev-parse", f"{PREREGISTRATION_TAG}^{{commit}}")
    except SessionError:
        raise SessionError(f"tag {PREREGISTRATION_TAG} not found (the checkout needs full history and tags)") from None
    if head != tagged:
        raise SessionError(f"HEAD is {head[:12]}, the pre-registration ({PREREGISTRATION_TAG}) is {tagged[:12]}")
    if git("status", "--porcelain"):
        raise SessionError("the checkout has uncommitted or untracked files")
    try:
        git("merge-base", "--is-ancestor", FROZEN_TAG, "HEAD")
    except SessionError:
        raise SessionError(f"HEAD does not descend from {FROZEN_TAG}") from None
    return {"git_commit": head, "tag": PREREGISTRATION_TAG}


def check_agents(layer: dict | None = None) -> dict:
    layer = definitions.decision_layer() if layer is None else layer
    found = {(name, h["version"]): (h["prompt_sha256"], h["definition_sha256"]) for name, h in layer["agents"].items()}
    if found != FROZEN_AGENTS:
        wrong = sorted(f"{a} v{v}" for (a, v) in set(found) | set(FROZEN_AGENTS)
                       if found.get((a, v)) != FROZEN_AGENTS.get((a, v)))
        raise SessionError(f"agents differ from the frozen definitions: {', '.join(wrong)}")
    return {name: h["definition_sha256"][:12] for name, h in layer["agents"].items()}


def check_gates(root: Path = ROOT) -> dict:
    for name, (path, expected) in GATES.items():
        actual = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if actual != expected:
            raise SessionError(f"{name} gate {path} has SHA-256 {actual[:12]}, pre-registered {expected[:12]}")
    return {name: sha[:12] for name, (_, sha) in GATES.items()}


def check_ollama(runtime: dict) -> dict:
    if runtime.get("ollama_version") != OLLAMA_VERSION:
        raise SessionError(f"Ollama {runtime.get('ollama_version')}, pre-registered {OLLAMA_VERSION}")
    if runtime.get("model_digest") != MODEL_DIGEST:
        raise SessionError(f"{runtime.get('model')} digest {str(runtime.get('model_digest'))[:12]}, "
                           f"pre-registered {MODEL_DIGEST[:12]}")
    return {"ollama_version": OLLAMA_VERSION, "model": runtime.get("model"), "model_digest": MODEL_DIGEST[:12]}


def check_production(run_id: str | None) -> dict:
    if run_id != PRODUCTION:
        raise SessionError(f"the registry's production model is {run_id}, the protocol fixes {PRODUCTION}")
    return {"production": run_id}


def check_cluster(status: dict) -> dict:
    stable, canary = status.get("stable") or {}, status.get("canary") or {}
    if stable.get("model_run_id") != PRODUCTION or stable.get("ready_replicas") != stable.get("replicas"):
        raise SessionError(f"the cluster's stable version serves {stable.get('model_run_id')} "
                           f"({stable.get('ready_replicas')}/{stable.get('replicas')} ready), expected {PRODUCTION}")
    if canary.get("replicas"):
        raise SessionError(f"a canary is running ({canary.get('replicas')} replicas)")
    return {"stable": stable.get("model_run_id"), "stable_revision": stable.get("revision")}


def completed_repeats(out_root: Path) -> dict[str, set[int]]:
    """Repeats every cell of which ran in an earlier session (any attempt), per kind."""
    seen: dict[tuple, set] = {}
    for manifest in sorted(out_root.glob("*/manifest.jsonl")):
        for line in manifest.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("type") in ("pipeline", "release") and entry.get("exit_code") is not None:
                key = cell_key(entry)
                seen.setdefault((key[0], key[1]), set()).add(key)
    return {kind: {r for (k, r), cells in seen.items() if k == kind and len(cells) == CELLS_PER_REPEAT[kind]}
            for kind in CELLS_PER_REPEAT}


def check_not_done(out_root: Path, pipeline_repeats: list[int], release_repeats: list[int]) -> None:
    done = completed_repeats(out_root)
    again = ([f"pipeline repeat {r}" for r in pipeline_repeats if r in done["pipeline"]]
             + [f"release repeat {r}" for r in release_repeats if r in done["release"]])
    if again:
        raise SessionError(f"already complete in an earlier session: {', '.join(again)}")


# --- host actions (replaced by fakes in tests) ---------------------------------------------------

class Host:
    """What the driver does on the machine: images, containers, orchestrators."""

    def build_images(self, commit: str, releases: bool) -> None:
        from pipeline_classic import release, run
        if releases:
            release.build_step_images(commit)
        else:
            run.build_image(commit)

    def check_services(self) -> None:
        from pipeline_classic import run
        try:
            run.check_services()
        except run.PipelineError as e:
            raise SessionError(str(e)) from None

    def _python_in_image(self, code: str, timeout: float) -> dict:
        from pipeline_classic.run import IMAGE
        cmd = ["docker", "run", "--rm", "-e", f"OLLAMA_URL={OLLAMA_URL}", "-e", f"OLLAMA_MODEL={definitions.LLM['model']}",
               IMAGE, "python", "-c", code]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise SessionError(f"no answer from Ollama within {timeout}s") from None
        if res.returncode != 0:
            raise SessionError(f"Ollama: {res.stderr.strip().splitlines()[-1] if res.stderr.strip() else res.returncode}")
        return json.loads(res.stdout.strip().splitlines()[-1])

    def ollama_runtime(self) -> dict:
        return self._python_in_image(OLLAMA_RUNTIME, timeout=60)

    def warm_up(self) -> dict:
        return self._python_in_image(OLLAMA_WARMUP, timeout=WARMUP_TIMEOUT_S + 30)

    def production(self) -> str | None:
        from pipeline_classic.run import COMPOSE
        cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", "registry", "python", "-c", PRODUCTION_READ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise SessionError(f"reading the production model failed: {res.stderr.strip()[-300:]}")
        return json.loads(res.stdout.strip().splitlines()[-1])["run_id"]

    def cluster_status(self) -> dict:
        from pipeline_classic import release
        try:
            return release.release_stage("release_status", {}, timeout=120)
        except release.PipelineError as e:
            raise SessionError(str(e)) from None

    def run(self, cmd: list[str]) -> tuple[int, str]:
        """One orchestrator: its stderr goes to the job log, its last stdout line is the result."""
        res = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
        return res.returncode, res.stdout


# --- session ------------------------------------------------------------------------------------

def parse_result(stdout: str) -> dict:
    """The orchestrator's last stdout line: {run_id | deployment_id, outcome, ...}; {} if none."""
    for line in reversed(stdout.splitlines()):
        if line.strip():
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                return {}
            return result if isinstance(result, dict) else {}
    return {}


class Manifest:
    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, entry: dict) -> None:
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")


def run_item(item: dict, session: str, session_dir: Path, host: Host, manifest: Manifest) -> list[dict]:
    """The item, and once more if it ended failed. Returns its manifest entries."""
    entries = []
    for attempt in (1, 2):
        cmd = command(item, session_dir)
        started, clock = utc_now(), time.monotonic()
        code, stdout = host.run(cmd)
        result = parse_result(stdout)
        entry = {"type": item["kind"], "session": session, **{k: v for k, v in item.items() if k != "kind"},
                 "attempt": attempt, "command": cmd[1:], "exit_code": code,
                 "id": result.get("run_id") or result.get("deployment_id"),
                 "status": (result.get("outcome") or {}).get("status") or "no_result",
                 "started_at": started, "ended_at": utc_now(), "wall_s": round(time.monotonic() - clock, 3)}
        manifest.write(entry)
        entries.append(entry)
        if code != EXIT_FAILED and entry["status"] != "no_result":
            break
    return entries


def describe_items(items: list[dict]) -> str:
    def repeats(kind):
        found = sorted({i["repeat"] for i in items if i["kind"] == kind})
        return ", ".join(map(str, found)) or "none"
    n = {k: sum(i["kind"] == k for i in items) for k in ("pipeline", "release")}
    return (f"{n['pipeline']} pipeline runs (repeats {repeats('pipeline')}), "
            f"{n['release']} releases (repeats {repeats('release')})")


def summary_message(session: str, code: dict, items: list[dict], entries: list[dict], duration_s: float,
                    manifest_path: Path, environ=os.environ) -> str:
    lines = [f"🧪 **Phase 5 session {session}** (commit `{code['git_commit'][:7]}`, {code['tag']}): "
             f"{describe_items(items)}, all run"]
    final = {}
    for e in entries:  # the last attempt of each item
        final[(cell_key(e), e["position"])] = e
    for kind in ("pipeline", "release"):
        for group in (PIPELINES if kind == "pipeline" else ("classic", "agentic")):
            mine = [e for e in final.values() if e["type"] == kind and (e.get("pipeline") or e.get("layer")) == group]
            if mine:
                counts = {}
                for e in mine:
                    counts[e["status"]] = counts.get(e["status"], 0) + 1
                what = "runs" if kind == "pipeline" else "releases"
                lines.append(f"{group.capitalize()} {what}: " + ", ".join(f"{v} {k.replace('_', ' ')}"
                                                                           for k, v in sorted(counts.items())))
    reruns = [e for e in entries if e["attempt"] == 2]
    lines.append(f"Run again after a failure: {len(reruns)}" + (
        " (" + ", ".join(f"{e['id'] or 'no record'} {e['status']}" for e in reruns) + ")" if reruns else ""))
    lines.append(f"Duration {duration_s / 60:.0f} min. Manifest: `{manifest_path}`")
    if notify.ci_run_url(environ):
        lines.append(f"CI run: {notify.ci_run_url(environ)}")
    return "\n".join(lines)


def dry_run_message(code: dict, items: list[dict], prechecks: dict, environ=os.environ) -> str:
    lines = [f"🧪 **Phase 5 dry run** (commit `{code['git_commit'][:7]}`, {code['tag']}): prechecks passed, "
             "nothing was run or stored",
             f"Plan: {describe_items(items)}",
             f"Ollama {prechecks['ollama']['ollama_version']}, model digest {prechecks['ollama']['model_digest']}; "
             f"warm-up {prechecks['warmup']['wall_s']} s (model load {prechecks['warmup']['load_s']} s)"]
    if "production" in prechecks:
        lines.append(f"Production: {prechecks['production']['production']}")
    if "cluster" in prechecks:
        lines.append(f"Cluster: stable {prechecks['cluster']['stable']}, no canary")
    if notify.ci_run_url(environ):
        lines.append(f"CI run: {notify.ci_run_url(environ)}")
    return "\n".join(lines)


def write_plan_summary(items: list[dict], session_dir: Path, environ=os.environ) -> None:
    """The plan as a table in the job summary (dry run), and on stderr."""
    rows = ["| # | Repeat | Item | Command |", "|---|---|---|---|"]
    for n, item in enumerate(items, 1):
        what = (f"{item['pipeline']} {item['upload']} {item['gate']}" if item["kind"] == "pipeline"
                else f"{item['layer']} release, {item['fault'] or 'healthy'}")
        rows.append(f"| {n} | {item['repeat']} | {what} | `{' '.join(command(item, session_dir)[1:])}` |")
    print("\n".join(rows), file=sys.stderr)
    if environ.get("GITHUB_STEP_SUMMARY"):
        with open(environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("\n".join(rows) + "\n\n")


def session(*, pipeline_repeats: list[int], release_repeats: list[int], dry_run: bool, out_root: Path,
            host: Host, git=_git, announce=None, environ=os.environ) -> int:
    from pipeline_classic.run import ENV_FILE
    announce = announce or (lambda content: notify.announce(content, env_file=ENV_FILE))
    started, clock = utc_now(), time.monotonic()
    session_id = f"phase5-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    items = plan(pipeline_repeats, release_repeats)
    if not items:
        raise SessionError("nothing to run: give pipeline repeats, release repeats or both")

    code = check_code(git)
    prechecks = {"code": code, "agents": check_agents(), "gates": check_gates()}
    if not dry_run:
        check_not_done(out_root, pipeline_repeats, release_repeats)
    host.check_services()
    host.build_images(code["git_commit"], releases=bool(release_repeats))
    prechecks["ollama"] = check_ollama(host.ollama_runtime())
    if pipeline_repeats:
        prechecks["production"] = check_production(host.production())
    if release_repeats:
        prechecks["cluster"] = check_cluster(host.cluster_status())

    session_dir = out_root / session_id
    if dry_run:
        prechecks["warmup"] = host.warm_up()
        write_plan_summary(items, session_dir, environ)
        announce(dry_run_message(code, items, prechecks, environ))
        return 0

    manifest = Manifest(session_dir / "manifest.jsonl")
    manifest.write({"type": "session", "session": session_id, "started_at": started, "dry_run": False,
                    "pipeline_repeats": pipeline_repeats, "release_repeats": release_repeats,
                    "planned": len(items), "prechecks": prechecks, "ci_run": notify.ci_run_url(environ)})
    entries, warmed = [], False
    try:
        for n, item in enumerate(items, 1):
            if is_agentic(item) and not warmed:
                manifest.write({"type": "warmup", "session": session_id, "at": utc_now(), **host.warm_up()})
                warmed = True
            print(f"\n=== Phase 5 item {n}/{len(items)}: {item}", file=sys.stderr, flush=True)
            entries += run_item(item, session_id, session_dir, host, manifest)
    except BaseException as e:  # cancelled, or the driver itself failed: a session cut short
        manifest.write({"type": "end", "session": session_id, "ended_at": utc_now(),
                        "status": "interrupted" if isinstance(e, KeyboardInterrupt) else "error",
                        "error": str(e)[:300], "items": len(items), "attempts": len(entries)})
        raise
    duration = time.monotonic() - clock
    manifest.write({"type": "end", "session": session_id, "ended_at": utc_now(), "status": "complete",
                    "items": len(items), "attempts": len(entries), "duration_s": round(duration, 1)})
    announce(summary_message(session_id, code, items, entries, duration, session_dir / "manifest.jsonl", environ))
    return 0


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m experiments.phase5_batch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline-repeats", default="none", help="e.g. 1-3, 4-5 or none")
    parser.add_argument("--release-repeats", default="none", help="e.g. 1-5 or none")
    parser.add_argument("--dry-run", action="store_true", help="prechecks, warm-up and the plan only: nothing runs")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                        help=f"sessions go to <out-root>/<session>/ (default {DEFAULT_OUT_ROOT})")
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)
    from pipeline_classic.run import ENV_FILE
    try:
        return session(pipeline_repeats=parse_repeats(args.pipeline_repeats),
                       release_repeats=parse_repeats(args.release_repeats), dry_run=args.dry_run,
                       out_root=args.out_root, host=Host())
    except KeyboardInterrupt:
        print("interrupted: the manifest keeps what ran", file=sys.stderr)
        return 130  # cancelled: the workflow's Notify step reports it
    except Exception as e:
        what = "Phase 5 dry run" if args.dry_run else "Phase 5 session"
        notify.announce(notify.error_message(what, f"{type(e).__name__}: {e}" if not isinstance(e, SessionError)
                                             else str(e)), env_file=ENV_FILE)
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
