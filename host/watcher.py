"""The watcher: the host-side loop that moves runs forward (standard library only).

    python -m host.watcher [--once] [--poll SECONDS] [--no-notify] [--interface]

It never decides and never touches data. It looks at the runs' folders (host/runs.py) and,
one action at a time (so one run is processed at a time), starts the container that owns
the run's next node, under that step's identity:
  - a start request                    -> the data container starts the run
  - a run ready at a step boundary     -> that step's container continues it
  - a run waiting, with a decision filed -> that step's container checks the decision and,
                                          if it is valid, resumes the run with it
Each container runs until the run needs a person, another identity, or ends, saves the
checkpoint and exits; the watcher then writes view.json, files the decision as applied or
rejected, and hands the new audit records to the recorder. No container gets the Docker
socket: only this host process starts containers.

Stopping the watcher (or the machine) at any moment loses nothing: on start, it reads every
run's real state from the checkpoints (a container with no credentials) and repairs the
folders: a decision already applied is filed as such, audit records not yet stored are
stored, a run left between two steps is continued.

Any failure (a container, the recorder) stops that run: failed.json, an event line, and a
Discord message. `python -m host.runs retry <run_id>` lets it go on. A run pausing for a person
(with the step and a link to its page), failing or finishing is announced on Discord whenever
DISCORD_WEBHOOK_URL is set (--no-notify: never).

With --interface (Block M), the watcher also serves the Streamlit interface through its
mailbox (host/mailbox.py): when idle, a relay container publishes the runs' state and waits
for uploads and decisions (20 s at first, up to 60 s as the watcher stays idle), which are
then handled as the command line would handle them; before each long action the state is
published, so the interface shows the run as running.
"""
import argparse
import fcntl
import sys
import time
from pathlib import Path

from host import containers, notify
from host.mailbox import IDLE_WAITS, Mailbox
from host.runs import RUNS_DIR, DockerRunner, RunDir, describe_view, run_dirs, start_inputs
from tools import run_record as rr


class Watcher:
    def __init__(self, runner, root: Path = RUNS_DIR, notify_enabled: bool = False, log=print,
                 mailbox: Mailbox | None = None):
        self.runner, self.root, self.notify_enabled, self.log = runner, root, notify_enabled, log
        self.mailbox = mailbox

    def say(self, run: RunDir, text: str, announce: bool = False) -> None:
        run.event(text)
        self.log(f"[{run.run_id}] {text}")
        if announce and self.notify_enabled:
            containers.announce(f"Run {run.run_id}: {text}")

    # --- bookkeeping -----------------------------------------------------------------------

    def store_audit(self, run: RunDir, records: list[dict]) -> None:
        stored = set(run.read("audit_stored.json", []))
        new = [r for r in records if r["seq"] not in stored]
        if not new:
            return
        results = self.runner.store_audit(new)
        stored |= {r["seq"] for r in results}
        run.write("audit_stored.json", sorted(stored))
        for r in results:
            self.say(run, f"audit record {r['seq']} ({r['step']}) {r['status']}: s3://{r['bucket']}/{r['key']}")

    def settle_decision(self, run: RunDir, view: dict) -> None:
        """File away a decision once the run has used it (its id is in an audit record), or
        when it answers a pause the run is no longer at (stale). A run stopped inside the
        decision's step (the container was interrupted after the decision was taken, before
        its record) still has it in hand: it stays until the record is written."""
        decision = run.read("decision.json")
        if not decision:
            return
        applied = {r["decision"]["decision_id"]: r["step"] for r in view.get("audit") or []}
        if decision.get("decision_id") in applied:
            run.archive_decision(decision, applied[decision["decision_id"]], "applied")
            run.remove("rejected.json")
            run.remove("chat.json")
            return
        pending = (view.get("pending") or {}).get("decision_id")
        if view["status"] == "waiting_decision" and decision.get("decision_id") == pending:
            return  # still to apply
        if view["status"] == "ready" and view.get("step") == decision.get("step"):
            return  # taken by the run, which stopped inside that step: its record comes next
        run.archive_decision(decision, view.get("step", "none"), "stale")
        self.say(run, "a filed decision answered a pause the run is no longer at: set aside")

    def after(self, run: RunDir, view: dict) -> None:
        run.write("view.json", view)
        self.settle_decision(run, view)
        self.store_audit(run, view.get("audit") or [])
        if view["status"] == "waiting_decision":
            where = f"{notify.APPROVAL_UI_URL}/?page=pause&run={run.run_id}" if self.mailbox else \
                f"python -m host.runs show {run.run_id}"
            self.say(run, f"waiting for a decision at step {view['step']}: {where}", announce=True)
        elif view["status"] in ("finished", "stopped"):
            self.say(run, describe_view(view), announce=True)

    def fail(self, run: RunDir, step: str, error: str, file_refused: bool = False) -> None:
        run.write("failed.json", {"at": rr.utc_now(), "step": step, "error": error, "file_refused": file_refused})
        self.say(run, f"FAILED at {step}: {error.splitlines()[-1] if error else 'unknown error'}", announce=True)
        # The failed container may have taken the decision before failing: keep the run's
        # real position, so that a retry continues from there instead of re-sending it.
        try:
            view = self.runner.status().get(run.run_id)
        except Exception:  # noqa: BLE001 - best effort: the watcher resynchronises on restart anyway
            return
        if view and view["status"] != "unknown":
            run.write("view.json", view)
            self.settle_decision(run, view)

    # --- the loop ------------------------------------------------------------------------------

    def resync(self) -> None:
        """Bring every run's folder in line with the checkpoints (after a stop, a crash, a
        reboot)."""
        views = self.runner.status()
        known = {run.run_id: run for run in run_dirs(self.root)}
        for run_id in views:
            known.setdefault(run_id, RunDir(self.root, run_id))
        for run_id, run in sorted(known.items()):
            view = views.get(run_id)
            if view is None or view["status"] == "unknown":
                continue  # not started yet: tick() starts it from start.json
            if run.read("view.json") != view:
                run.write("view.json", view)
                self.say(run, f"resynchronised: {describe_view(view)}")
            self.settle_decision(run, view)
            if not run.read("failed.json"):
                try:
                    self.store_audit(run, view.get("audit") or [])
                except Exception as e:  # noqa: BLE001 - any failure stops the run and is reported
                    self.fail(run, view.get("step", "record"), f"storing audit records: {e}")

    def next_action(self):
        for run in run_dirs(self.root):
            if run.read("failed.json"):
                continue
            view, start = run.read("view.json"), run.read("start.json")
            if view is None:
                if start:
                    return run, "data", start_inputs(start), None, "start"
                continue
            if view["status"] == "ready":
                return run, view["identity"], {"run_id": run.run_id}, None, view["step"]
            decision = run.read("decision.json")
            if view["status"] == "waiting_decision" and decision:
                extra = {"rejected": run.read("rejected.json", []), "chat": run.read("chat.json", [])}
                inputs = {"run_id": run.run_id, "decision": decision | extra}
                return run, view["identity"], inputs, decision, view["step"]
        return None

    def needs_image(self, run: RunDir) -> bool:
        """The release step starts: only the host can build its serving image."""
        view = run.read("view.json") or {}
        return view.get("status") == "ready" and view.get("node") == "release_profile"

    def needs_families(self, run: RunDir) -> bool:
        """The model step starts: its facts say what the family's production model accepts empty,
        which only the registry identity can read."""
        view = run.read("view.json") or {}
        return view.get("status") == "ready" and view.get("node") == "model_profile"

    def tick(self) -> bool:
        """Do one action; False when there was nothing to do."""
        action = self.next_action()
        if action is None:
            return False
        run, identity, inputs, decision, step = action
        what = "starting the run" if step == "start" else (
            f"applying the decision at step {step}" if decision else f"continuing at step {step}")
        self.say(run, f"{what} ({identity} container)")
        self.sync_mailbox(0)   # the interface shows the run as running before a long container
        try:
            if self.needs_image(run):
                trigger = (run.read("start.json") or {}).get("trigger") or {}
                self.say(run, "building the serving image")
                inputs = inputs | {"host": self.runner.build_release(run.run_id, trigger.get("by"), trigger.get("fault"))}
            elif self.needs_families(run):
                inputs = inputs | {"host": {"families": self.runner.family_production()}}
            result = self.runner.advance(identity, inputs)
        except containers.PipelineError as e:
            self.fail(run, step, str(e))
            return True
        if result["status"] != "completed":
            self.fail(run, step, result["error"] or "container failed")
            return True
        view = result["result"]["outputs"]
        if view["status"] == "file_refused":
            self.fail(run, "ingest", view["reason"], file_refused=True)
            return True
        if view["status"] == "rejected":
            truth, believed = view["run"], run.read("view.json") or {}
            same_pause = truth.get("pending") and \
                truth["pending"]["decision_id"] == (believed.get("pending") or {}).get("decision_id")
            if not same_pause:
                # The run had moved on (a container that outlived a stopped watcher applied
                # this decision already): catch up instead of counting a refusal.
                self.say(run, f"the run was no longer at that pause: {describe_view(truth)}")
                view = truth
            else:
                attempts = run.read("rejected.json", [])
                attempts.append({"at": rr.utc_now(), "by": decision.get("by"), "option": decision.get("option"),
                                 "errors": view["errors"],
                                 "followed_agent": "custom" if view.get("unsupported") else None})
                run.write("rejected.json", attempts)
                run.archive_decision(decision, step, "rejected")
                self.say(run, f"decision refused, the run stays paused at {step}: {'; '.join(view['errors'])}")
                return True
        try:
            self.after(run, view)
        except Exception as e:  # noqa: BLE001 - the recorder failed: stop the run, report
            self.fail(run, step, f"after the container: {e}")
        return True

    def sync_mailbox(self, wait_s: float) -> bool:
        """One mailbox sync (host/mailbox.py); a relay failure is logged, never fatal."""
        if not self.mailbox:
            return False
        try:
            return self.mailbox.sync(wait_s)
        except Exception as e:  # noqa: BLE001 - the interface waits; the runs go on
            self.log(f"[mailbox] sync failed: {e}")
            return False

    def run_forever(self, poll: float = 2.0, once: bool = False) -> None:
        self.resync()
        idle = 0   # looks in a row with nothing to do (the relay's wait grows with it, up to 60 s)
        while True:
            busy = self.tick()
            if not busy and self.mailbox:
                busy = self.sync_mailbox(0 if once else IDLE_WAITS[min(idle, len(IDLE_WAITS) - 1)])
            idle = 0 if busy else idle + 1
            if once and not busy:
                self.sync_mailbox(0)   # publish the last state
                return
            if not busy and not self.mailbox:
                time.sleep(poll)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m host.watcher", description=__doc__.split("\n\n")[0])
    parser.add_argument("--once", action="store_true", help="do what can be done now, then exit")
    parser.add_argument("--poll", type=float, default=2.0, help="seconds between looks when idle")
    parser.add_argument("--no-notify", action="store_true", help="do not post to Discord when a run waits, ends or "
                                                                  "fails (the default posts if the webhook is set)")
    parser.add_argument("--interface", action="store_true", help="serve the Streamlit interface's mailbox "
                                                                  "(uploads, decisions, chat; host/mailbox.py)")
    args = parser.parse_args(argv)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUNS_DIR / ".watcher.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another watcher is running", file=sys.stderr)
            return 1
        containers.check_services()
        print(f"watching {RUNS_DIR} (Ctrl+C to stop; nothing is lost)", flush=True)
        try:
            runner = DockerRunner()
            box = Mailbox(runner, RUNS_DIR) if args.interface else None
            notify_enabled = not args.no_notify and notify.webhook_url(containers.ENV_FILE) is not None
            Watcher(runner, notify_enabled=notify_enabled, mailbox=box).run_forever(args.poll, args.once)
        except KeyboardInterrupt:
            print("stopped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
