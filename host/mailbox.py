"""The watcher's side of the interface's mailbox (Block M; tools/mailbox.py has the layout).
Standard library only, no credentials: every read and write of the mailbox goes through the
relay container (identity pipeline-relay), which the watcher starts like any other.

One sync, when the watcher has nothing else to do:
  1. the relay publishes the run states that changed (state/runs/<run_id>.json, state/index.json);
  2. it returns the uploads and items the host has not handled yet, waiting for one, inside the
     container, for as long as the watcher asks (IDLE_WAITS);
  3. the host handles each one, exactly as the command line would:
       an upload        -> a start request (host/runs.py request_upload_start), the approver
                           from the upload form starting the run;
       a decision       -> checked by the container of the step the run waits at and filed,
                           or refused into the pause's audit record (host/decide.py file_decision);
       a custom request -> logged as unsupported, never executed (host/decide.py log_custom);
       a chat turn      -> kept with the pause (runs/<run_id>/chat.json, into the audit record).
What happened to each upload and item is kept in runs/.mailbox.json and shown in the
interface. Nothing in the mailbox is deleted: decisions and uploads are write-once.
"""
import hashlib
import json
from pathlib import Path

from host import decide
from host.runs import RunDir, request_upload_start, run_dirs
from tools import mailbox
from tools import run_record as rr

# How long one relay container waits for something new, as the watcher stays idle: the longer
# nothing happens, the fewer containers it starts, back to the first value at the next activity.
# The relay looks in the mailbox every second while it waits, so a click is still noticed at
# once; and each sync republishes the index, within the 90 s the page allows (HEARTBEAT_LATE_S).
IDLE_WAITS = (20, 30, 45, 60)
EVENTS_SHOWN = 40    # last lines of a run's events.log in its state
HANDLED_SHOWN = 20   # last handled items of a run in its state


def _sha(document) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Mailbox:
    def __init__(self, runner, root: Path, *, build: bool = True, log=print):
        self.runner, self.root, self.build, self.log = runner, root, build, log
        self.file = root / ".mailbox.json"

    # --- the host's memory of the mailbox ------------------------------------------------------

    def memory(self) -> dict:
        if self.file.exists():
            return json.loads(self.file.read_text())
        return {"uploads": {}, "items": {}, "published": {}}

    def remember(self, memory: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(memory, indent=2, ensure_ascii=False))
        tmp.replace(self.file)

    # --- what the interface sees ---------------------------------------------------------------

    def state_of(self, run: RunDir, memory: dict) -> dict:
        view, failed, start = run.read("view.json"), run.read("failed.json"), run.read("start.json") or {}
        filed = run.read("decision.json")
        events = run.file("events.log").read_text().splitlines()[-EVENTS_SHOWN:] if run.file("events.log").exists() \
            else []
        handled = [dict(v, key=k) for k, v in memory["items"].items() if v.get("run_id") == run.run_id]
        trigger = start.get("trigger") or {}
        return {"run_id": run.run_id, "view": view, "failed": failed,
                "status": mailbox.run_status(view, failed, bool(filed)),
                "start": {"name": start.get("name"), "by": trigger.get("by"), "via": trigger.get("via"),
                          "is_test": bool(trigger.get("is_test")), "upload_id": trigger.get("upload_id"),
                          "requested_at": start.get("requested_at")},
                "decision_filed": {k: filed.get(k) for k in ("option", "by", "at")} if filed else None,
                "rejected": run.read("rejected.json", []), "chat": run.read("chat.json", []),
                "handled": handled[-HANDLED_SHOWN:], "events": events}

    def documents(self, memory: dict) -> dict:
        """Every state document whose content changed since it was last published."""
        states = {run.run_id: self.state_of(run, memory) for run in run_dirs(self.root)}
        index = {"runs": [{"run_id": s["run_id"], "status": s["status"], **s["start"]}
                          for s in sorted(states.values(), key=lambda s: s["run_id"], reverse=True)],
                 "uploads": memory["uploads"]}
        documents = {mailbox.state_key(run_id): state for run_id, state in states.items()}
        documents[mailbox.INDEX_KEY] = index
        changed = {k: d for k, d in documents.items() if memory["published"].get(k) != _sha(d)}
        changed[mailbox.INDEX_KEY] = index   # always: its time stamp tells the interface the watcher is alive
        stamp = rr.utc_now()
        return {k: d | {"published_at": stamp} for k, d in changed.items()}

    # --- one sync ------------------------------------------------------------------------------

    def sync(self, wait_s: float = 0) -> bool:
        """Publish what changed, then handle what arrived; True when something arrived."""
        memory = self.memory()
        documents = self.documents(memory)
        result = self.runner.relay({"publish": documents, "seen_uploads": sorted(memory["uploads"]),
                                    "seen_items": sorted(memory["items"]), "wait_s": wait_s})
        for key in result["published"]:
            memory["published"][key] = _sha({k: v for k, v in documents[key].items() if k != "published_at"})
        self.remember(memory)
        for upload in result["uploads"]:
            memory["uploads"][upload["upload_id"]] = self.handle_upload(upload)
            self.remember(memory)
        for item in result["items"]:
            memory["items"][item["key"]] = self.handle_item(item)
            self.remember(memory)
        return bool(result["uploads"] or result["items"])

    def handle_upload(self, upload: dict) -> dict:
        request = upload.get("request") or {}
        base = {"name": request.get("name"), "by": request.get("by"), "at": rr.utc_now()}
        if upload["errors"]:
            self.log(f"[mailbox] upload {upload['upload_id']} refused: {'; '.join(upload['errors'])}")
            return base | {"status": "refused", "errors": upload["errors"]}
        try:
            run_id = request_upload_start(request, self.root, build=self.build)
        except Exception as e:  # noqa: BLE001 - e.g. uncommitted code: refused, shown in the interface
            self.log(f"[mailbox] upload {upload['upload_id']} not started: {e}")
            return base | {"status": "refused", "errors": [str(e)]}
        self.log(f"[mailbox] upload {upload['upload_id']} ({request['name']}, {request['by']}): run {run_id}")
        return base | {"status": "started", "run_id": run_id}

    def handle_item(self, entry: dict) -> dict:
        item, run_id = entry.get("item") or {}, entry.get("run_id")
        result = {"run_id": run_id, "kind": item.get("kind"), "by": item.get("by"), "at": rr.utc_now(),
                  "decision_id": item.get("decision_id")}
        if entry["errors"]:
            return result | {"status": "not_filed", "errors": entry["errors"]}
        run = RunDir(self.root, run_id)
        view = run.read("view.json")
        if not view or view["status"] != "waiting_decision" or view["pending"]["decision_id"] != item["decision_id"]:
            run.event(f"interface {item['kind']} by {item['by']} answers a pause the run is not at: set aside")
            return result | {"status": "stale", "errors": ["the run is no longer at that pause"]}
        try:
            if item["kind"] == "custom":
                decide.log_custom(run, item["request"], item["by"])
                return result | {"status": "logged", "errors": ["unsupported request: logged, not executed"]}
            if item["kind"] == "chat":
                turn = item["turn"] | {"by": item["by"], "decision_id": item["decision_id"], "step": view["step"]}
                run.write("chat.json", [t for t in run.read("chat.json", [])
                                        if t.get("decision_id") == item["decision_id"]] + [turn])
                run.event(f"chat at {view['step']} ({item['by']}, interface): {turn['question'][:120]}")
                return result | {"status": "added", "errors": []}
            checked = decide.file_decision(run, item["option"], item["params"], item["by"], item.get("note"),
                                           self.runner, decision_id=item["decision_id"])
        except decide.DecideError as e:   # not checked at all (e.g. a decision already filed)
            run.event(f"interface decision by {item['by']} not filed: {e}")
            return result | {"status": "not_filed", "errors": [str(e)]}
        if checked["status"] == "valid":
            self.log(f"[mailbox] {run_id}: decision {item['option']} by {item['by']} filed")
            return result | {"status": "filed", "option": item["option"], "errors": []}
        self.log(f"[mailbox] {run_id}: decision {item['option']} by {item['by']} refused: {'; '.join(checked['errors'])}")
        return result | {"status": "refused", "option": item["option"], "errors": checked["errors"]}
