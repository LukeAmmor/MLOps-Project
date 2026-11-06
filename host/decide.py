"""File a person's decision for a paused run (standard library only). The interface's
decisions (Block M, host/mailbox.py) go through file_decision below: the checks are the same,
because they run in the step's container.

    python -m host.decide <run_id> <option> ['<JSON parameters>'] [--by NAME] [--note TEXT]
    python -m host.decide <run_id> '<JSON parameters>'      (the step's one option, if it has one)
    python -m host.decide <run_id> stop_run '{"reason": "..."}'
    python -m host.decide <run_id> --custom "a request in your own words"   (logged, never executed)

    e.g. python -m host.decide agentic-20261105T120000Z-a1b2c3 choose_target '{"target": "y"}' --by "Amine Ammor"

The decision is checked against the catalog and the data by the container of the step the
run waits at (pipeline/flow.py check_decision: the option must be one shown, its parameters
typed and in range, and fit the data). A refused decision is not filed: the run stays
paused, and the refusal goes into that pause's audit record. A valid one is written to
runs/<run_id>/decision.json, where the watcher picks it up; the container that applies it
checks it again before the run receives it.
"""
import argparse
import json
import sys

from host import containers
from host.runs import RUNS_DIR, DockerRunner, RunDir
from tools import run_record as rr


class DecideError(ValueError):
    pass


def log_custom(run: RunDir, request: str, by: str) -> dict:
    """A request in the person's own words: no catalog option does it, so it is logged as an
    unsupported request (followed_agent "custom", in the pause's audit record) and not executed."""
    view = run.read("view.json")
    if not view or view["status"] != "waiting_decision":
        raise DecideError(f"run {run.run_id} is not waiting for a decision")
    if not request.strip():
        raise DecideError("--custom needs the request text")
    attempt = {"at": rr.utc_now(), "by": by, "option": None, "request": request.strip(),
               "errors": ["unsupported request: it maps to no catalog option, so it is logged and not executed"],
               "followed_agent": "custom"}
    run.write("rejected.json", run.read("rejected.json", []) + [attempt])
    run.event(f"unsupported request at {view['step']} ({by}), logged: {request.strip()[:200]}")
    return attempt


def parse_choice(view: dict, choice: str, params: str | None) -> tuple[str, dict]:
    """(option, parameters) from the command line: an option name with optional JSON, or
    JSON alone when the step has a single option besides stop_run."""
    options = [o["option"] for o in view["pending"]["payload"]["options"]]
    if choice.lstrip().startswith("{"):
        if params is not None:
            raise DecideError("give the option name first, then its JSON parameters")
        main_options = [o for o in options if o != "stop_run"]
        if len(main_options) != 1:
            raise DecideError(f"name the option: this step offers {options}")
        choice, params = main_options[0], choice
    try:
        parsed = json.loads(params) if params is not None else {}
    except json.JSONDecodeError as e:
        raise DecideError(f"parameters are not valid JSON: {e}") from None
    if not isinstance(parsed, dict):
        raise DecideError("parameters are a JSON object, e.g. '{\"target\": \"y\"}'")
    return choice, parsed


def decide(run: RunDir, choice: str, params: str | None, by: str, note: str | None, runner) -> dict:
    view = run.read("view.json")
    if not view or view["status"] != "waiting_decision":
        raise DecideError(f"run {run.run_id} is not waiting for a decision")
    option, parsed = parse_choice(view, choice, params)
    return file_decision(run, option, parsed, by, note, runner)


def file_decision(run: RunDir, option: str, params: dict, by: str, note: str | None, runner,
                  decision_id: str | None = None) -> dict:
    """Have the decision checked by the container of the step the run waits at; file it for
    the watcher if valid, else record the refusal for the pause's audit record. decision_id
    (from the interface) must be the pause's: an answer to an earlier pause is refused."""
    view = run.read("view.json")
    if not view or view["status"] != "waiting_decision":
        raise DecideError(f"run {run.run_id} is not waiting for a decision")
    if decision_id is not None and decision_id != view["pending"]["decision_id"]:
        raise DecideError(f"this decision answers an earlier pause; the run now waits at step {view['step']}")
    if run.read("decision.json"):
        raise DecideError("a decision is already filed and not yet applied (is the watcher running?)")
    decision = {"decision_id": view["pending"]["decision_id"], "step": view["step"], "option": option,
                "params": params, "by": by, "at": rr.utc_now(), "note": note}
    result = runner.check_decision(view["identity"], {"run_id": run.run_id, "decision": decision})
    if result["status"] != "completed":
        raise containers.PipelineError(f"the check failed to run: {result['error']}")
    checked = result["result"]["outputs"]
    if checked["status"] != "valid":
        attempts = run.read("rejected.json", [])
        attempts.append({"at": decision["at"], "by": by, "option": option, "errors": checked["errors"],
                         "followed_agent": "custom" if checked.get("unsupported") else None})
        run.write("rejected.json", attempts)
        run.event(f"decision refused at {view['step']} ({by}): {'; '.join(checked['errors'])}")
        return checked
    run.write("decision.json", decision)
    run.event(f"decision filed at {view['step']} by {by}: {option}")
    return checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m host.decide", description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("choice", nargs="?", help="an option name, or the parameters as JSON when the step has "
                                                  "one option")
    parser.add_argument("params", nargs="?", help="the option's parameters as JSON")
    parser.add_argument("--by", help="who decides (default: git user.name)")
    parser.add_argument("--note", help="a short note kept with the decision")
    parser.add_argument("--custom", metavar="TEXT", help="a request no catalog option does: logged, not executed")
    args = parser.parse_args(argv)
    if (args.custom is None) == (args.choice is None):
        parser.error("give an option (or JSON parameters), or --custom TEXT")
    try:
        run = RunDir(RUNS_DIR, args.run_id)
        if args.custom is not None:
            log_custom(run, args.custom, args.by or containers.git_user())
            print("logged as an unsupported request (followed_agent custom); nothing runs, the run stays paused")
            return 0
        result = decide(run, args.choice, args.params, args.by or containers.git_user(), args.note, DockerRunner())
    except (DecideError, containers.PipelineError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if result["status"] != "valid":
        print("decision refused, the run stays paused:", file=sys.stderr)
        for error in result["errors"]:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"decision filed: {result['decision']['option']}; the watcher applies it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
