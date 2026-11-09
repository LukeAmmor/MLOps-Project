"""The interface's mailbox (Block M): how the Streamlit interface, the relay and the host
exchange uploads, decisions and run state through one bucket, without any of them sharing
credentials, a folder or the Docker socket.

    bucket "interface"
      uploads/<upload_id>/data.csv        a CSV a person uploaded             written by approval-ui
      uploads/<upload_id>/request.json    who, the file's name, hash, test?   written by approval-ui
      decisions/<run_id>/<item>.json      a decision, a custom request or a   written by approval-ui
                                          chat turn at a run's pause          (write-once)
      state/index.json                    every run in short, and what became written by the relay
                                          of each upload
      state/runs/<run_id>.json            one run's state: where it stands,   written by the relay
                                          the pending decision (facts, options,
                                          agent), refusals, chat, audit records

The interface (identity approval-ui) reads state/ and writes uploads/ and decisions/ only. The
relay (identity pipeline-relay), started by the host watcher like every container, writes
state/ and reads uploads/ and decisions/; it never decides. The watcher has every decision
checked in the container of the step the run waits at, exactly as host/decide.py does, and
the data step reads the uploaded file itself (pipeline-data may read uploads/ only).

The formats and their checks are standard library only: the host imports this module too.
The storage functions take an S3 client and are used in containers only.
"""
import json
import re
import secrets
import time
from datetime import datetime, timezone

BUCKET = "interface"
UPLOADS = "uploads/"
DECISIONS = "decisions/"
STATE = "state/"
INDEX_KEY = STATE + "index.json"
MAX_UPLOAD_BYTES = 50_000_000      # pipeline/ingest.py MAX_BYTES: the data step refuses more anyway
MAX_ITEM_BYTES = 256_000           # a decision or chat turn; a chat turn carries the agent's raw answer
MAX_TEXT = 4000                    # a note, a custom request, a question
MAX_NAME = 200                     # a person's name
POLL_S = 1.0                       # the relay looks for new items this often while it waits
MAX_WAIT_S = 60                    # ... for at most this long per container
HEARTBEAT_LATE_S = 90              # the interface warns when the index is older than this
ITEM_KINDS = ("decision", "custom", "chat")
UPLOAD_ID = re.compile(r"^upload-\d{8}T\d{6}Z-[0-9a-f]{6}$")
RUN_ID = re.compile(r"^agentic-\d{8}T\d{6}Z-[0-9a-f]{6}$")
ITEM_KEY = re.compile(r"^decisions/(agentic-\d{8}T\d{6}Z-[0-9a-f]{6})/\d{8}T\d{12}Z-(decision|custom|chat)-[0-9a-f]{6}\.json$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()-]{0,120}\.csv$", re.IGNORECASE)


class MailboxError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_upload_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"upload-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def upload_keys(upload_id: str) -> tuple[str, str]:
    """(data key, request key) of an upload."""
    if not UPLOAD_ID.match(upload_id or ""):
        raise MailboxError(f"invalid upload id {upload_id!r}")
    return f"{UPLOADS}{upload_id}/data.csv", f"{UPLOADS}{upload_id}/request.json"


def item_key(run_id: str, kind: str, now: datetime | None = None) -> str:
    """Sortable by time; random suffix so two items never collide (they are write-once)."""
    if not RUN_ID.match(run_id or "") or kind not in ITEM_KINDS:
        raise MailboxError(f"invalid item for run {run_id!r}, kind {kind!r}")
    now = now or datetime.now(timezone.utc)
    return f"{DECISIONS}{run_id}/{now.strftime('%Y%m%dT%H%M%S%fZ')}-{kind}-{secrets.token_hex(3)}.json"


def state_key(run_id: str) -> str:
    if not RUN_ID.match(run_id or ""):
        raise MailboxError(f"invalid run id {run_id!r}")
    return f"{STATE}runs/{run_id}.json"


# --- where a run stands (the host writes it into the index, the interface shows it) -------------

STEPS = ("ingest", "cleaning", "split", "model", "train", "gate", "registry", "release", "promote")   # tools/audit.py


def run_status(view: dict | None, failed: dict | None = None, decision_filed: bool = False) -> dict:
    """{"code", "text", "step", "done"}: code one of starting, running, paused, finished,
    stopped, failed; done = the steps whose decision is recorded (0 to 8)."""
    view = view or {}
    done = len(view.get("audit") or [])
    step = view.get("step")
    if failed:
        error = (failed.get("error") or "unknown error").strip().splitlines()
        reason = error[-1] if error else "unknown error"
        text = (f"The file was not accepted: {reason}. Correct it and upload it again." if failed.get("file_refused")
                else f"failed at step {failed.get('step') or step}: {reason}")
        return {"code": "failed", "step": failed.get("step") or step, "done": done, "text": text}
    status = view.get("status")
    if status in (None, "unknown"):
        return {"code": "starting", "step": None, "done": 0, "text": "starting (the watcher picks it up)"}
    if status == "ready":
        return {"code": "running", "step": step, "done": done, "text": f"running step {step}"}
    if status == "waiting_decision":
        if decision_filed:
            return {"code": "running", "step": step, "done": done, "text": f"applying the decision at step {step}"}
        return {"code": "paused", "step": step, "done": done, "text": f"paused at step {step}: waiting for a decision"}
    outcome = view.get("outcome") or {}
    return {"code": status, "step": outcome.get("step"), "done": done,
            "text": f"{status}" + (f" at step {outcome['step']}: {outcome.get('reason')}" if outcome.get("step") else "")}


# --- checks (standard library: the host and the relay run them) --------------------------------

def _text(value, name: str, limit: int, required: bool = True) -> list[str]:
    if value is None and not required:
        return []
    if not isinstance(value, str) or (required and not value.strip()):
        return [f"{name}: text required"]
    return [f"{name}: at most {limit} characters"] if len(value) > limit else []


def check_request(request) -> list[str]:
    """An upload's request.json."""
    if not isinstance(request, dict):
        return ["the upload request is not a JSON object"]
    errors = []
    if not UPLOAD_ID.match(str(request.get("upload_id"))):
        errors.append("upload_id: invalid")
    if not FILE_NAME.match(str(request.get("name"))):
        errors.append("name: a .csv file name of letters, digits, spaces and ._()-")
    if not re.fullmatch(r"[0-9a-f]{64}", str(request.get("sha256"))):
        errors.append("sha256: 64 hex characters")
    size = request.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_UPLOAD_BYTES:
        errors.append(f"size: 1 to {MAX_UPLOAD_BYTES} bytes")
    errors += _text(request.get("by"), "by (the approver's name)", MAX_NAME)
    if not isinstance(request.get("is_test"), bool):
        errors.append("is_test: true or false")
    return errors


def check_item(item, run_id: str | None = None) -> list[str]:
    """A decision, custom request or chat turn as the interface writes it. The decision itself
    is checked by the step's container (pipeline/flow.py check_decision), not here."""
    if not isinstance(item, dict):
        return ["the item is not a JSON object"]
    errors = []
    kind = item.get("kind")
    if kind not in ITEM_KINDS:
        return [f"kind: one of {ITEM_KINDS}"]
    if not RUN_ID.match(str(item.get("run_id"))) or (run_id and item.get("run_id") != run_id):
        errors.append("run_id: invalid or not the run of its folder")
    if not isinstance(item.get("decision_id"), str) or not item["decision_id"]:
        errors.append("decision_id: the pause it answers")
    errors += _text(item.get("by"), "by (the approver's name)", MAX_NAME)
    if kind == "decision":
        errors += _text(item.get("option"), "option", MAX_NAME)
        if not isinstance(item.get("params"), dict):
            errors.append("params: a JSON object")
        errors += _text(item.get("note"), "note", MAX_TEXT, required=False)
    elif kind == "custom":
        errors += _text(item.get("request"), "request", MAX_TEXT)
    else:
        turn = item.get("turn")
        if not isinstance(turn, dict):
            errors.append("turn: the chat turn")
        else:
            errors += _text(turn.get("question"), "turn.question", MAX_TEXT)
    return errors


# --- storage (containers only: the interface and the relay) -------------------------------------

def put_upload(s3, data: bytes, name: str, by: str, is_test: bool) -> dict:
    """The interface's upload: the file, then its request (the request's presence means the
    file is complete). Both write-once."""
    from tools.storage import put_json, put_new, sha256_bytes

    upload_id = new_upload_id()
    request = {"upload_id": upload_id, "name": name, "sha256": sha256_bytes(data), "size": len(data),
               "by": (by or "").strip(), "is_test": bool(is_test), "at": utc_now()}
    errors = check_request(request)
    if errors:
        raise MailboxError("; ".join(errors))
    data_key, request_key = upload_keys(upload_id)
    put_new(s3, BUCKET, data_key, data, {"upload-id": upload_id}, "text/csv")
    put_json(s3, BUCKET, request_key, request, {"upload-id": upload_id}, new=True)
    return request


def put_item(s3, item: dict) -> str:
    """A decision, custom request or chat turn, write-once; returns its key."""
    from tools.storage import json_bytes, put_json

    item = item | {"at": item.get("at") or utc_now()}
    errors = check_item(item)
    if not errors and len(json_bytes(item)) > MAX_ITEM_BYTES:
        errors = [f"the item is larger than {MAX_ITEM_BYTES} bytes"]
    if errors:
        raise MailboxError("; ".join(errors))
    key = item_key(item["run_id"], item["kind"])
    put_json(s3, BUCKET, key, item, {"run-id": item["run_id"]}, new=True)
    return key


def read_index(s3) -> dict:
    from tools.storage import exists, get_json

    if not exists(s3, BUCKET, INDEX_KEY):
        return {"published_at": None, "runs": [], "uploads": {}, "watcher": None}
    return get_json(s3, BUCKET, INDEX_KEY)[0]


def read_state(s3, run_id: str) -> dict | None:
    from tools.storage import exists, get_json

    key = state_key(run_id)
    return get_json(s3, BUCKET, key)[0] if exists(s3, BUCKET, key) else None


def publish(s3, documents: dict) -> list[str]:
    """The relay: write run states and the index (only under state/)."""
    from tools.storage import put_json

    written = []
    for key, document in documents.items():
        if not (key == INDEX_KEY or re.fullmatch(r"state/runs/agentic-\d{8}T\d{6}Z-[0-9a-f]{6}\.json", key)):
            raise MailboxError(f"the relay writes only under {STATE}: {key!r}")
        put_json(s3, BUCKET, key, document)
        written.append(key)
    return written


def new_items(s3, seen_uploads, seen_items, wait_s: float = 0, clock=time.monotonic, sleep=time.sleep) -> dict:
    """The relay: uploads and items the host has not handled yet, waiting up to wait_s for
    the first one. Each comes back read and format-checked: {"key", "request" | "item"} or
    {"key", "error"} (the host records the refusal; nothing is deleted)."""
    from tools.storage import get_json, iter_objects

    seen_uploads, seen_items = set(seen_uploads), set(seen_items)
    deadline = clock() + min(max(wait_s, 0), MAX_WAIT_S)
    while True:
        uploads = sorted(o["Key"] for o in iter_objects(s3, BUCKET, UPLOADS)
                         if o["Key"].endswith("/request.json") and o["Key"].split("/")[1] not in seen_uploads)
        items = sorted(o["Key"] for o in iter_objects(s3, BUCKET, DECISIONS) if o["Key"] not in seen_items)
        if uploads or items or clock() >= deadline:
            break
        sleep(POLL_S)
    out = {"uploads": [], "items": []}
    for key in uploads:
        upload_id = key.split("/")[1]
        try:
            request = get_json(s3, BUCKET, key)[0]
            errors = check_request(request) or ([] if request["upload_id"] == upload_id else ["upload_id: not its folder"])
        except Exception as e:  # noqa: BLE001 - unreadable: reported, never fatal for the relay
            request, errors = None, [f"unreadable: {type(e).__name__}: {e}"]
        out["uploads"].append({"key": key, "upload_id": upload_id, "request": request, "errors": errors})
    for key in items:
        match = ITEM_KEY.match(key)
        try:
            if not match:
                raise MailboxError("not an item key")
            item = get_json(s3, BUCKET, key)[0]
            errors = check_item(item, match.group(1))
            if not errors and item["kind"] != match.group(2):
                errors = ["kind: not the kind in its key"]
        except Exception as e:  # noqa: BLE001
            item, errors = None, [f"unreadable: {type(e).__name__}: {e}"]
        out["items"].append({"key": key, "run_id": match.group(1) if match else None, "item": item, "errors": errors})
    return out


def dumps(document) -> str:
    return json.dumps(document, ensure_ascii=False, sort_keys=True)
