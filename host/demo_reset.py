"""Demo reset: bring the serving endpoints back to the demo state (standard library only).

    python3 -m host.demo_reset                           dry run: what differs and what would be done
    python3 -m host.demo_reset --apply --reason "..."    do it, then read the cluster again
    python3 -m host.demo_reset --snapshot                write host/demo_state.json from what serves now

The demo state (host/demo_state.json) names, for each endpoint, the family and the run whose model
it serves when the video starts. The script reads the cluster (host.release status), compares, and
plans per endpoint:
  ok       it serves the demo model with every stable pod ready: nothing to do;
  restore  back to the demo model (host.release restore): several revisions back, or after a
           retire, from the revision Kubernetes keeps (10 per endpoint);
  retire   first, a family that holds a demo endpoint but is not its demo family (host.release
           retire), so the demo family can come back there;
  blocked  nothing is done on that endpoint: a canary waits for a person (decide that run first), or
           Kubernetes no longer keeps the demo model (run its dataset again, or take a new snapshot).
--apply carries out the plan through the release container, the only identity allowed to change
the cluster: each action is an operator's decision with the reason given, written as a deployment
report and announced on Discord (unless --no-notify), exactly as the commands above.

Nothing is deleted: no audit record, run record, registry entry, family pointer, deployment report
or image. The registry is not touched at all: a model promoted during a rehearsal stays its family's
production in the registry after the reset (the model step's facts read it). Rehearse with test runs
(--test, or the interface's test box): they write no family pointer.

Exit code: 0 the cluster is in the demo state (a dry run: it is, or the plan would bring it there);
1 it is not (or something is blocked); 2 bad arguments or no demo state.
"""
import argparse
import json
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

from host import release as host_release
from host.containers import PipelineError

STATE_FILE = Path(__file__).resolve().parent / "demo_state.json"
ABOUT = ("The serving state the demo video starts from, one model per endpoint. python3 -m host.demo_reset brings the "
         "cluster back to it; python3 -m host.preflight checks it; python3 -m host.demo_reset --snapshot rewrites this "
         "file from what the endpoints serve now.")
STABLE_REPLICAS = 3   # tools/release.py STABLE_REPLICAS, mirrored: the host side imports no pipeline library


def load_state(path: Path = STATE_FILE) -> dict:
    state = json.loads(path.read_text())
    for entry in state["endpoints"]:
        if set(entry) != {"endpoint", "address", "family", "run_id", "model_sha256"}:
            raise ValueError(f"{path.name}: endpoint entry {entry} must have endpoint, address, family, run_id, "
                             "model_sha256")
        if (entry["family"] is None) != (entry["run_id"] is None):
            raise ValueError(f"{path.name}: endpoint {entry['endpoint']} names a family without a run or a run without "
                             "a family")
    return state


def _live(version: dict | None) -> dict | None:
    return version if version and version.get("replicas") else None


def plan(state: dict, status: dict) -> list[dict]:
    """One line per demo endpoint ({"endpoint", "address", "verdict", "why", "actions"}); the actions
    are host.release commands, retires first, then restores."""
    endpoints = {e["endpoint"]: e for e in status["endpoints"]}
    serving = {e["family"]: e["endpoint"] for e in status["endpoints"] if e["family"]}
    lines = []
    for want in state["endpoints"]:
        number, family, run_id = want["endpoint"], want["family"], want["run_id"]
        line = {"endpoint": number, "address": want["address"], "family": family, "run_id": run_id, "actions": []}
        lines.append(line)
        if family is None:
            line |= {"verdict": "unset", "why": "no demo model for this endpoint yet"}
            continue
        now = endpoints.get(number)
        if now is None:
            line |= {"verdict": "blocked", "why": "the cluster does not report this endpoint"}
            continue
        waiting = _live(now["canary"])
        if waiting:
            line |= {"verdict": "blocked", "why": f"the canary of run {waiting['model_run_id']} waits for a decision: "
                                                  "decide that run first"}
            continue
        stable = _live(now["stable"])
        if (stable and now["family"] == family and stable["model_run_id"] == run_id
                and stable["ready_replicas"] == STABLE_REPLICAS and stable["replicas"] == STABLE_REPLICAS):
            line |= {"verdict": "ok", "why": f"serves {run_id}, {STABLE_REPLICAS}/{STABLE_REPLICAS} pods ready"}
            continue
        if not any(h["model_run_id"] == run_id and h["family"] == family for h in now["history"]):
            line |= {"verdict": "blocked", "why": f"no revision kept on {want['address']} runs {run_id}: run its dataset "
                                                  "again, then take a new snapshot"}
            continue
        if now["family"] and now["family"] != family:
            line["actions"].append({"command": "retire", "family": now["family"],
                                    "why": f"family {now['family']} holds {want['address']}"})
        elsewhere = serving.get(family)
        if elsewhere is not None and elsewhere != number:
            line["actions"].append({"command": "retire", "family": family,
                                    "why": f"family {family} is live on endpoint {elsewhere}, not on {number}"})
        if stable is None:
            was = "nothing (retired)" if now["stable"] else "nothing"
        elif now["family"] != family:
            was = f"family {now['family']}"
        elif stable["model_run_id"] != run_id:
            was = f"{stable['model_run_id']}"
        else:
            was = f"{run_id} with {stable['ready_replicas']}/{stable['replicas']} pods ready"
        line["actions"].append({"command": "restore", "endpoint": number, "family": family, "run": run_id,
                                "why": f"serves {was}, the demo model is {run_id}"})
        line |= {"verdict": "restore", "why": line["actions"][-1]["why"]}
    return lines


def print_plan(lines: list[dict], *, dry_run: bool) -> None:
    for line in lines:
        name = line["family"] or "-"
        print(f"{line['verdict'].upper():<8} endpoint {line['endpoint']} {line['address']} {name}: {line['why']}")
        for action in line["actions"]:
            if action["command"] == "retire":
                command = f"python3 -m host.release retire --family {action['family']}"
            else:
                command = (f"python3 -m host.release restore --endpoint {action['endpoint']} --family {action['family']} "
                           f"--run {action['run']}")
            print(f"         {'would run' if dry_run else 'runs'}: {command} --reason \"...\"   ({action['why']})")


def in_demo_state(lines: list[dict]) -> bool:
    return all(line["verdict"] in ("ok", "unset") for line in lines)


def apply(lines: list[dict], *, reason: str, by: str | None, no_notify: bool, operate=host_release.operate) -> list[str]:
    """Run the plan's actions (retires first, each family once); the failures, in words."""
    retires = []
    for line in lines:
        retires += [a["family"] for a in line["actions"] if a["command"] == "retire" and a["family"] not in retires]
    failures = []

    def run(what: str, **fields) -> None:
        try:
            code = operate(Namespace(**fields, reason=reason, by=by, out=None, no_notify=no_notify))
        except PipelineError as e:   # the release container could not finish: the next actions still run
            failures.append(f"{what}: {e}")
            return
        if code != 0:
            failures.append(f"{what}: {'refused' if code == 3 else 'failed'} (exit code {code}), see the report above")

    for family in retires:
        run(f"retire {family}", command="retire", family=family)
    for line in lines:
        for action in line["actions"]:
            if action["command"] == "restore":
                run(f"restore endpoint {action['endpoint']} to {action['run']}", command="restore",
                    endpoint=action["endpoint"], family=action["family"], run=action["run"])
    return failures


def snapshot(status: dict, now: datetime | None = None) -> dict:
    """The demo state from what the endpoints serve now; refused while a canary waits."""
    entries = []
    for e in status["endpoints"]:
        waiting = _live(e["canary"])
        if waiting:
            raise PipelineError(f"the canary of run {waiting['model_run_id']} waits on {e['address']}: decide that run "
                                "before taking a snapshot")
        stable = _live(e["stable"])
        entries.append({"endpoint": e["endpoint"], "address": e["address"],
                        "family": stable["family"] if stable else None,
                        "run_id": stable["model_run_id"] if stable else None,
                        "model_sha256": stable["model_sha256"] if stable else None})
    return {"about": ABOUT, "recorded_at": f"{(now or datetime.now(timezone.utc)):%Y-%m-%dT%H:%M:%SZ}",
            "endpoints": entries}


def read_status() -> dict:
    return host_release.release_task("release_status", {"family": None}, timeout=120)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="carry out the plan (default: dry run)")
    parser.add_argument("--reason", default=None, help="why (kept in each deployment report); needed with --apply")
    parser.add_argument("--by", default=None, help="who asks (default: git user.name)")
    parser.add_argument("--no-notify", action="store_true", help="no Discord message for each action")
    parser.add_argument("--snapshot", action="store_true", help=f"write {STATE_FILE.name} from what serves now")
    args = parser.parse_args(argv)
    if args.apply and args.snapshot:
        parser.error("--apply and --snapshot are separate steps")
    if args.apply and not (args.reason or "").strip():
        parser.error("--apply needs --reason")

    if args.snapshot:
        state = snapshot(read_status())
        STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")
        for e in state["endpoints"]:
            print(f"endpoint {e['endpoint']} {e['address']}: {e['family'] or '-'} {e['run_id'] or ''}")
        print(f"written to {STATE_FILE}; commit it so the demo state is recorded")
        return 0

    try:
        state = load_state()
    except (OSError, ValueError, KeyError) as e:
        print(f"error: demo state: {e}", file=sys.stderr)
        return 2
    lines = plan(state, read_status())
    print_plan(lines, dry_run=not args.apply)
    if not args.apply:
        todo = sum(len(line["actions"]) for line in lines)
        blocked = [line for line in lines if line["verdict"] == "blocked"]
        print(f"\ndry run: {todo} action(s) planned, {len(blocked)} endpoint(s) blocked. "
              + ("Apply with --apply --reason \"...\"." if todo else ""))
        return 0 if not blocked else 1
    if not any(line["actions"] for line in lines):
        print("\nnothing to do")
        return 0 if in_demo_state(lines) else 1
    failures = apply(lines, reason=args.reason, by=args.by, no_notify=args.no_notify)
    print("\nafter the reset:")
    after = plan(state, read_status())
    print_plan(after, dry_run=True)
    for failure in failures:
        print(f"failed: {failure}", file=sys.stderr)
    return 0 if in_demo_state(after) and not failures else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
