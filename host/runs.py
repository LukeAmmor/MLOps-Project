"""Runs on the host: each run's folder, how the host runs the graph's containers, and the
commands to start a run and look at it (standard library only).

    python -m host.runs start <file.csv> [--by NAME] [--test]   ask the watcher to start a run
    python -m host.runs start-stored <name or SHA-256> --by NAME [--test [--fault KIND]]
                                                        ... on a dataset already stored (the Pipeline workflow)
    python -m host.runs status                          every run and where it stands
    python -m host.runs show <run_id>                   the decision a run waits for: facts, options
    python -m host.runs retry <run_id>                  let the watcher go on after a failure
    python -m host.runs mark-test <run_id> --reason TEXT [--by NAME]
                                                        mark a run recorded without is_test as a test run

A run's folder, runs/<run_id>/ (MLOPS_RUNS_DIR, default <repo>/runs, not in git), is the
mailbox between people and the watcher; the run itself (its checkpoint) is in the SQLite
file on the graph-state volume, which only containers open:
    start.json        the start request (file path, interface upload or stored dataset, its SHA-256, who)
    view.json         where the run stands, as the last container left it (status, step, the
                      pending decision with its facts and options)
    decision.json     a decision filed by host/decide.py, waiting for the watcher
    rejected.json     decisions refused for the current pause, and requests no catalog option does
                      (they go into its audit record)
    chat.json         the chat with the agent at the current pause (host/chat.py; into the record)
    decisions/        every decision handled: <n>-<step>-applied|rejected|stale.json
    audit_stored.json the audit records the recorder has stored (their seq numbers)
    failed.json       a failure: the watcher leaves the run alone until `retry`
    events.log        what happened, one line each
"""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from host import containers
from tools import run_record as rr

RUNS_DIR = Path(os.environ.get("MLOPS_RUNS_DIR") or containers.ROOT / "runs")
GRAPH_VOLUME = "mlops-graph-state"


# --- a run's folder ------------------------------------------------------------------------------

class RunDir:
    def __init__(self, root: Path, run_id: str):
        rr.check_run_id(run_id)
        self.run_id, self.path = run_id, root / run_id

    def file(self, name: str) -> Path:
        return self.path / name

    def read(self, name: str, default=None):
        path = self.file(name)
        return json.loads(path.read_text()) if path.exists() else default

    def write(self, name: str, document) -> None:
        """Atomic: a reader sees the old file or the new one, never half of it."""
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = self.file(name + ".tmp")
        tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False))
        tmp.replace(self.file(name))

    def remove(self, name: str) -> None:
        self.file(name).unlink(missing_ok=True)

    def event(self, text: str) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with self.file("events.log").open("a") as f:
            f.write(f"{rr.utc_now()} {text}\n")

    def archive_decision(self, decision: dict, step: str, status: str) -> None:
        folder = self.path / "decisions"
        folder.mkdir(parents=True, exist_ok=True)
        n = len(list(folder.glob("*.json"))) + 1
        (folder / f"{n:03d}-{step}-{status}.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False))
        self.remove("decision.json")


def run_dirs(root: Path = RUNS_DIR) -> list[RunDir]:
    if not root.exists():
        return []
    return [RunDir(root, p.name) for p in sorted(root.iterdir()) if p.is_dir() and rr.RUN_ID_PATTERN.match(p.name)]


# --- running the graph's containers --------------------------------------------------------------

class DockerRunner:
    """The containers the watcher and the decide command start, each with one identity:
    advance and check_decision in the step's service, status with no credentials and no
    network, the audit records with the write-only recorder."""

    def advance(self, identity: str, inputs: dict) -> dict:
        return containers.run_task("advance", identity, inputs)

    def check_decision(self, identity: str, inputs: dict) -> dict:
        return containers.run_task("check_decision", identity, inputs, timeout=600)

    def chat(self, identity: str, inputs: dict) -> dict:
        return containers.run_task("chat", identity, inputs, timeout=600)

    def find_dataset(self, dataset: str) -> dict:
        res = containers.run_task("find_dataset", "data", {"dataset": dataset}, timeout=300)
        if res["status"] != "completed":
            raise containers.PipelineError(f"looking for the dataset failed: {res['error']}")
        return res["result"]["outputs"]

    def family_production(self) -> list[dict]:
        """Each family's production model and the fields it accepts empty, read by the registry
        identity (the host holds no storage credentials), for the model step's facts."""
        res = containers.run_task("family_production", "registry", {}, timeout=300)
        if res["status"] != "completed":
            raise containers.PipelineError(f"looking up the production families failed: {res['error']}")
        return res["result"]["outputs"]["families"]

    def build_release(self, run_id: str, by: str, fault: str | None) -> dict:
        """The serving image of a run's candidate, built and pushed (host/release.py)."""
        from host.release import prepare_image

        return prepare_image(run_id, by, fault)

    def relay(self, inputs: dict) -> dict:
        """The interface's mailbox (tools/mailbox.py), with the relay identity only."""
        res = containers.run_task("relay_sync", "relay", inputs, timeout=300)
        if res["status"] != "completed":
            raise containers.PipelineError(f"relay failed: {res['error']}")
        return res["result"]["outputs"]

    def status(self) -> dict:
        cmd = ["docker", "run", "--rm", "-i", "--network", "none", "-v", f"{GRAPH_VOLUME}:/state", containers.IMAGE,
               "python", "-m", "pipeline.flow", "status"]
        res = containers.run_container(cmd, {}, "status", timeout=1900)  # may wait for a running container's lock
        if res["status"] != "completed":
            raise containers.PipelineError(f"could not read the runs' state: {res['error']}")
        return res["result"]

    def mark_test(self, run_id: str, reason: str, by: str) -> dict:
        cmd = containers.COMPOSE + ["run", "--rm", "--no-deps", "-T", "recorder", "python", "-m", "tools.audit",
                                    "mark-test", run_id, "--reason", reason, "--by", by]
        res = containers.run_container(cmd, {}, "recorder", timeout=300)
        if res["status"] != "completed":
            raise containers.PipelineError(f"recorder failed: {res['error']}")
        return res["result"]

    def store_audit(self, records: list[dict]) -> list[dict]:
        cmd = containers.COMPOSE + ["run", "--rm", "--no-deps", "-T", "recorder", "python", "-m", "tools.audit", "store"]
        res = containers.run_container(cmd, records, "recorder", timeout=300)
        if res["status"] != "completed":
            raise containers.PipelineError(f"recorder failed: {res['error']}")
        return res["result"]


# --- commands ----------------------------------------------------------------------------------

def build_images() -> dict:
    """Build the images stamped with the commit, refusing uncommitted changes to what they contain."""
    commit, dirty = containers.git_state()
    if dirty:
        raise containers.PipelineError("uncommitted changes in what the images contain: commit them first")
    code = {"git_commit": commit, "git_dirty": dirty, "image_id": containers.build_image(commit)}
    subprocess.run(containers.COMPOSE + ["--profile", "pipeline", "build", "--quiet", "--build-arg",
                                         f"GIT_COMMIT={commit}", "release"], check=True)
    return code


def request_upload_start(request: dict, root: Path = RUNS_DIR, *, build: bool = True) -> str:
    """A start request for a file uploaded through the interface (host/mailbox.py): the data
    step reads the file from the mailbox; the approver named in the upload form starts the run."""
    code = build_images() if build else {"git_commit": None, "git_dirty": None, "image_id": None}  # tests
    run_id = rr.new_run_id("agentic")
    trigger = {"by": request["by"], "via": "interface", "upload_id": request["upload_id"]}
    run = RunDir(root, run_id)
    run.write("start.json", {"run_id": run_id, "name": request["name"], "sha256": request["sha256"],
                             "upload": {k: request[k] for k in ("upload_id", "name", "sha256")},
                             "trigger": trigger | ({"is_test": True} if request["is_test"] else {}) | {"code": code},
                             "requested_at": rr.utc_now()})
    run.event(f"start requested from the interface by {request['by']}: {request['name']} ({request['upload_id']})"
              + (" (test run)" if request["is_test"] else ""))
    return run_id


def request_start(csv: Path, by: str | None = None, root: Path = RUNS_DIR, *, build: bool = True,
                  is_test: bool = False) -> str:
    """File a start request; the watcher starts the run. Builds the images first (stamped
    with the commit), refusing uncommitted changes to what the images contain."""
    csv = csv.resolve()
    if not csv.is_file():
        raise containers.PipelineError(f"no file {csv}")
    commit, dirty = containers.git_state()
    code = {"git_commit": commit, "git_dirty": dirty, "image_id": None}
    if build:
        code = build_images()
    run_id = rr.new_run_id("agentic")
    run = RunDir(root, run_id)
    run.write("start.json", {"run_id": run_id, "csv": str(csv), "name": csv.name,
                             "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                             "trigger": containers.trigger(by, is_test) | {"code": code},
                             "requested_at": rr.utc_now()})
    run.event(f"start requested: {csv.name}" + (" (test run)" if is_test else ""))
    return run_id


def request_stored_start(dataset: str, by: str, root: Path = RUNS_DIR, *, runner=None, build: bool = True,
                         is_test: bool = False, fault: str | None = None) -> str:
    """A start request on a dataset already stored, found by name or SHA-256 (data identity,
    tools.storage listing). Used by the Pipeline workflow: it files this and exits; the watcher
    and the interface do the rest. A fault (test runs only) breaks the serving image on purpose."""
    if fault and not is_test:
        raise containers.PipelineError("a fault is for a test run only (--test)")
    # The images first: the lookup itself runs in the data image, which must be this commit's.
    code = build_images() if build else {"git_commit": None, "git_dirty": None, "image_id": None}  # tests
    found = (runner or DockerRunner()).find_dataset(dataset)
    if found["status"] != "found":
        raise containers.PipelineError(found["reason"])
    run_id = rr.new_run_id("agentic")
    trigger = containers.trigger(by, is_test) | {"code": code} | ({"fault": fault} if fault else {})
    RunDir(root, run_id).write("start.json", {"run_id": run_id, "name": found["name"], "sha256": found["dataset"]["sha256"],
                                              "dataset": found["dataset"], "trigger": trigger,
                                              "requested_at": rr.utc_now()})
    RunDir(root, run_id).event(f"start requested by {trigger['by']} ({trigger['via']}): stored dataset {found['name']}"
                               + (" (test run)" if is_test else "") + (f", fault {fault}" if fault else ""))
    return run_id


def start_inputs(start: dict) -> dict:
    """What the data container receives to start the run: the file itself, checked against
    the hash taken when the start was requested; for an interface upload, its reference (the
    data step reads it from the mailbox and checks the hash); for a dataset already stored, its
    reference."""
    if "dataset" in start:
        return {"run_id": start["run_id"], "start": {"dataset": start["dataset"], "trigger": start["trigger"]}}
    if "upload" in start:
        return {"run_id": start["run_id"], "start": {"upload": start["upload"], "trigger": start["trigger"]}}
    data = Path(start["csv"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != start["sha256"]:
        raise containers.PipelineError(f"{start['csv']} changed since the start was requested")
    return {"run_id": start["run_id"], "start": {"file": {"name": start["name"],
                                                           "data_b64": base64.b64encode(data).decode()},
                                                  "trigger": start["trigger"]}}


def describe_view(view: dict | None) -> str:
    if not view:
        return "not started yet"
    if view["status"] == "waiting_decision":
        return f"waiting for a decision at step {view['step']} ({view['identity']})"
    if view["status"] == "ready":
        return f"ready to continue at step {view['step']} ({view['identity']})"
    outcome = view.get("outcome") or {}
    return f"{view['status']}" + (f" at step {outcome.get('step')}: {outcome.get('reason')}" if outcome else "")


def show(run: RunDir) -> str:
    """The pending decision as a person reads it in a terminal (Streamlit from Block M)."""
    view = run.read("view.json")
    lines = [f"Run {run.run_id}: {describe_view(view)}"]
    if run.read("failed.json"):
        lines.append(f"FAILED: {run.read('failed.json')['error']}")
    if not view or view["status"] != "waiting_decision":
        return "\n".join(lines)
    payload = view["pending"]["payload"]
    rec = payload["recommendation"]
    lines += ["", f"Step {payload['step']}: facts", payload["summary"], ""]
    agent = payload.get("agent") or {}
    if rec["source"] == "agent":
        lines.append(f"Agent ({agent.get('model')}, {agent.get('latency_s')} s): "
                     + ("explanation" if rec["mode"] == "explain" else "analysis"))
        lines.append(f"  {rec['analysis']}")
        for i, option in enumerate(rec["ranked"], 1):
            lines.append(f"  {i}. {option['option']} {json.dumps(option['params'], ensure_ascii=False)}")
            lines.append(f"     {option['reason']}")
        if rec.get("retry"):
            lines.append(f"  (first answer refused, {rec['retry']['reason']}; the agent was sent the reasons and "
                         "answered again once)")
        for d in rec["dropped"]:
            lines.append(f"  (an invalid option was dropped: {d.get('option')} - {'; '.join(d['errors'])[:300]})")
        for flag in rec["number_flags"]:
            lines.append(f"  ! {flag['number']} ({flag['where']}): {flag.get('message', 'not found in the facts, please verify')}")
        for flag in rec.get("leakage_flags") or []:
            lines.append(f"  ! {flag['where']}: {flag['message']}")
    lines += [f"Recommendation: {rec['note']}", "", "Options (catalog tools):"]
    for option in payload["options"]:
        schema = payload["parameters"][option["option"]]
        params = ", ".join(f"{name}{'' if name in schema['required'] else '?'}"
                           for name in schema["properties"]) or "no parameters"
        lines.append(f"  - {option['option']} ({params}): {option['description']}")
    for tool in payload.get("tools") or []:
        params = ", ".join(tool["parameters"]["properties"]) or "no parameters"
        lines.append(f"      tool {tool['name']} ({params}): {tool['description']}")
    for attempt in run.read("rejected.json", []):
        lines.append(f"Refused earlier ({attempt['at']}, {attempt['by']}): {'; '.join(attempt['errors'])}")
    for turn in run.read("chat.json", []):
        lines.append(f"Chat ({turn.get('by')}): {turn['question']} -> {turn.get('answer') or turn.get('error')}")
    lines += ["", f"Decide with: python -m host.decide {run.run_id} <option> '<JSON parameters>' --by \"Your Name\"",
              f"Ask the agent: python -m host.chat {run.run_id} \"your question\""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m host.runs", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="ask the watcher to start a run on a CSV file")
    start.add_argument("csv", type=Path)
    start.add_argument("--by", help="who starts the run (default: git user.name)")
    start.add_argument("--test", action="store_true", help="a test run: its audit records say is_test, and "
                                                           "analysis leaves it out by default")
    stored = sub.add_parser("start-stored", help="ask the watcher to start a run on a dataset already stored")
    stored.add_argument("dataset", help="the file's name or its SHA-256")
    stored.add_argument("--by", required=True, help="the approver: who starts the run")
    stored.add_argument("--test", action="store_true", help="a test run (see start)")
    stored.add_argument("--fault", choices=("crash", "wrong_scores"), help="test runs only: break the serving image on "
                                                                           "purpose, to see the automatic rollback")
    sub.add_parser("status", help="every run and where it stands")
    for name in ("show", "retry"):
        sub.add_parser(name).add_argument("run_id")
    mark = sub.add_parser("mark-test", help="mark a run recorded without is_test as a test run (write-once)")
    mark.add_argument("run_id")
    mark.add_argument("--reason", required=True)
    mark.add_argument("--by", help="who marks it (default: git user.name)")
    args = parser.parse_args(argv)
    try:
        if args.command == "start":
            run_id = request_start(args.csv, args.by, is_test=args.test)
            print(f"{run_id}: start requested; the watcher (python -m host.watcher) starts it")
        elif args.command == "start-stored":
            run_id = request_stored_start(args.dataset, args.by, is_test=args.test, fault=args.fault)
            print(f"{run_id}: start requested; the watcher (python -m host.watcher --interface) starts it")
        elif args.command == "status":
            for run in run_dirs():
                failed = " [FAILED: retry with python -m host.runs retry]" if run.read("failed.json") else ""
                print(f"{run.run_id}  {describe_view(run.read('view.json'))}{failed}")
        elif args.command == "show":
            print(show(RunDir(RUNS_DIR, args.run_id)))
        elif args.command == "mark-test":
            rr.check_run_id(args.run_id)
            result = DockerRunner().mark_test(args.run_id, args.reason, args.by or containers.git_user())
            RunDir(RUNS_DIR, args.run_id).event(f"marked as a test run: {args.reason}")
            print(f"{args.run_id}: marked as a test run (s3://{result['bucket']}/{result['key']})")
        elif args.command == "retry":
            run = RunDir(RUNS_DIR, args.run_id)
            if not run.read("failed.json"):
                print(f"{args.run_id} has not failed", file=sys.stderr)
                return 1
            run.event(f"retry requested after: {run.read('failed.json')['error'][:300]}")
            run.remove("failed.json")
            print(f"{args.run_id}: the watcher will try again")
    except (containers.PipelineError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
