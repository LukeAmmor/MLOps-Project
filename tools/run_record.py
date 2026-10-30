"""Run record: the structured account of one pipeline run, shared by the classic
and the agentic pipeline (same schema, same validation).

One JSON document per run, written once by the recorder identity to
reports/runs/<run_id>/run_record.json; a human approval later adds
reports/runs/<run_id>/approval.json next to it. Both are write-once: the server
refuses to replace them (conditional write). The recorder is write-only, and
every step identity is denied reading, writing and listing reports/runs/
(infra/iam/policies/), so neither pipeline's decision layer can see or alter
the full record, including the gate rules it was judged by.

Standard library only: the host-side orchestrator imports it as well.

    record = start(run_id=..., pipeline="classic", ...)
    add_stage(record, ...); add_decision(record, ...)
    finish(record, "awaiting_approval", stage="qa", reason="...")
    validate(record)

Top-level fields (validate() enforces types, enums and consistency):
  schema_version  SCHEMA_VERSION
  run_id          "<pipeline>-<yyyymmddThhmmssZ>-<6 hex>", e.g. classic-20261024T153012Z-a1b2c3
  pipeline        "classic" | "agentic"
  decision_layer  {"kind": "fixed_rules" | "llm_agents", ...}  what made the decisions
  trigger         {"by": who started the run, "via": "manual" | "ci"}, plus "ci_run" (link
                  to the GitHub Actions run that started it) when via is "ci"
  code            {"git_commit", "git_dirty", "image_id"}
  gate            {"path", "sha256", "results": {"data": ..., "qa": ...}}  full gate results,
                  disabled rules included; None for a stage that did not run
  dataset         {"id", "bucket", "key", "version_id", "sha256"}  the upload as received
  started_at, ended_at, duration_s
  stages          what ran, in order (see add_stage)
  decisions       every proceed / stop / request_approval and its reason (see add_decision)
  concerns        issues raised beyond the gate rules; the agents escalate them to the
                  human approver. The classic pipeline has none.
  candidate       registry entry of the trained model, or None
  artifacts       [{"kind", "bucket", "key", "sha256"}]  reports written during the run
  outcome         {"status": OUTCOMES, "stage", "reason"}
"""
import json
import re
import secrets
import sys
from datetime import datetime, timezone

SCHEMA_VERSION = 1

BUCKET = "reports"
RUNS_PREFIX = "runs/"

PIPELINES = {"classic", "agentic"}
DECISION_LAYERS = {"fixed_rules", "llm_agents"}
TRIGGERS = {"manual", "ci"}
STAGE_STATUSES = {"completed", "failed"}
DECISIONS = {"proceed", "stop", "request_approval"}
OUTCOMES = {
    "awaiting_approval",  # every automated stage passed; a human must approve or reject
    "stopped",            # the decision layer stopped the run (e.g. a gate rule failed)
    "failed",             # an error stopped the run (a step crashed or broke a check)
}
APPROVAL_DECISIONS = {"approve", "reject"}

RUN_ID_PATTERN = re.compile(r"^(classic|agentic)-\d{8}T\d{6}Z-[0-9a-f]{6}$")
ZERO_LLM = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}


class RunRecordError(ValueError):
    """A run record or approval record does not follow the schema."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def seconds_between(start: str, end: str) -> float:
    return round((parse_time(end) - parse_time(start)).total_seconds(), 3)


def new_run_id(pipeline: str, now: datetime | None = None) -> str:
    """Unique and sortable by start time. Carries nothing about the data or the outcome."""
    if pipeline not in PIPELINES:
        raise RunRecordError(f"unknown pipeline {pipeline!r}")
    now = now or datetime.now(timezone.utc)
    return f"{pipeline}-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def check_run_id(run_id: str) -> str:
    """The run id is used in object keys: refuse anything but the expected shape."""
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
        raise RunRecordError(f"invalid run id {run_id!r}")
    return run_id


def record_key(run_id: str) -> str:
    return f"{RUNS_PREFIX}{check_run_id(run_id)}/run_record.json"


def approval_key(run_id: str) -> str:
    return f"{RUNS_PREFIX}{check_run_id(run_id)}/approval.json"


# --- building ---------------------------------------------------------------------------

def start(*, run_id: str, pipeline: str, decision_layer: dict, trigger: dict, code: dict,
          gate: dict, dataset: dict, started_at: str | None = None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "pipeline": pipeline,
        "decision_layer": decision_layer,
        "trigger": trigger,
        "code": code,
        "gate": {"path": gate["path"], "sha256": gate["sha256"], "results": {"data": None, "qa": None}},
        "dataset": dataset,
        "started_at": started_at or utc_now(),
        "ended_at": None,
        "duration_s": None,
        "stages": [],
        "decisions": [],
        "concerns": [],
        "candidate": None,
        "artifacts": [],
        "outcome": None,
    }


def add_stage(record: dict, *, stage: str, step: str, status: str, started_at: str, ended_at: str,
              outputs: dict | None = None, error: str | None = None, cpu_s: float | None = None,
              step_runtime_s: float | None = None, llm: dict | None = None) -> dict:
    """One executed stage. started_at/ended_at are taken around the step container
    (startup included); step_runtime_s and cpu_s are measured inside the step process.
    llm counts calls, tokens and time spent in the LLM (zero for the classic pipeline)."""
    entry = {
        "stage": stage,
        "step": step,
        "status": status,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_s": seconds_between(started_at, ended_at),
        "step_runtime_s": step_runtime_s,
        "cpu_s": cpu_s,
        "llm": dict(llm or ZERO_LLM),
        "outputs": outputs or {},
        "error": error,
    }
    record["stages"].append(entry)
    return entry


def add_decision(record: dict, *, stage: str, decision: str, reason: str, decided_by: str,
                 at: str | None = None, details: dict | None = None) -> dict:
    entry = {"stage": stage, "decision": decision, "reason": reason, "decided_by": decided_by,
             "at": at or utc_now(), "details": details or {}}
    record["decisions"].append(entry)
    return entry


def add_concern(record: dict, *, stage: str, concern: str, raised_by: str, at: str | None = None) -> dict:
    entry = {"stage": stage, "concern": concern, "raised_by": raised_by, "at": at or utc_now()}
    record["concerns"].append(entry)
    return entry


def finish(record: dict, status: str, *, stage: str, reason: str, ended_at: str | None = None) -> dict:
    record["ended_at"] = ended_at or utc_now()
    record["duration_s"] = seconds_between(record["started_at"], record["ended_at"])
    record["outcome"] = {"status": status, "stage": stage, "reason": reason}
    return record


# --- validation -------------------------------------------------------------------------

def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RunRecordError(message)


def _fields(obj, keys: set[str], where: str) -> None:
    _require(isinstance(obj, dict), f"{where} must be an object")
    _require(set(obj) == keys, f"{where}: fields must be exactly {sorted(keys)}, got {sorted(obj)}")


def _time(value, where: str) -> datetime:
    _require(isinstance(value, str), f"{where} must be an ISO 8601 string")
    try:
        parsed = parse_time(value)
    except ValueError:
        raise RunRecordError(f"{where} is not ISO 8601: {value!r}") from None
    _require(parsed.tzinfo is not None, f"{where} must carry a time zone")
    return parsed


def _text(value, where: str) -> None:
    _require(isinstance(value, str) and value.strip() != "", f"{where} must be a non-empty string")


def _sha(value, where: str, optional: bool = False) -> None:
    if optional and value is None:
        return
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             f"{where} must be a SHA-256 hex digest")


def validate(record: dict) -> dict:
    """Raise RunRecordError unless `record` is a complete, consistent run record."""
    _fields(record, {"schema_version", "run_id", "pipeline", "decision_layer", "trigger", "code", "gate",
                     "dataset", "started_at", "ended_at", "duration_s", "stages", "decisions", "concerns",
                     "candidate", "artifacts", "outcome"}, "run record")
    _require(record["schema_version"] == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}")
    check_run_id(record["run_id"])
    _require(record["pipeline"] in PIPELINES, f"pipeline must be one of {sorted(PIPELINES)}")
    _require(record["run_id"].startswith(record["pipeline"] + "-"), "run_id must start with the pipeline name")

    layer = record["decision_layer"]
    _require(isinstance(layer, dict) and layer.get("kind") in DECISION_LAYERS,
             f"decision_layer.kind must be one of {sorted(DECISION_LAYERS)}")
    trigger = record["trigger"]
    _require(isinstance(trigger, dict), "trigger must be an object")
    _fields(trigger, {"by", "via", "ci_run"} if trigger.get("via") == "ci" else {"by", "via"}, "trigger")
    _text(trigger["by"], "trigger.by")
    _require(trigger["via"] in TRIGGERS, f"trigger.via must be one of {sorted(TRIGGERS)}")
    if trigger["via"] == "ci":
        _require(str(trigger["ci_run"]).startswith("https://"), "trigger.ci_run must link to the CI run")
    _fields(record["code"], {"git_commit", "git_dirty", "image_id"}, "code")
    _require(re.fullmatch(r"[0-9a-f]{40}", str(record["code"]["git_commit"])) is not None,
             "code.git_commit must be a full commit hash")
    _require(isinstance(record["code"]["git_dirty"], bool), "code.git_dirty must be true or false")
    _text(record["code"]["image_id"], "code.image_id")

    gate = record["gate"]
    _fields(gate, {"path", "sha256", "results"}, "gate")
    _text(gate["path"], "gate.path")
    _sha(gate["sha256"], "gate.sha256")
    _fields(gate["results"], {"data", "qa"}, "gate.results")
    for stage, result in gate["results"].items():
        if result is not None:
            _require(result.get("stage") == stage and isinstance(result.get("passed"), bool),
                     f"gate.results.{stage} is not a gate result for that stage")
            _require(result.get("gate_sha256") == gate["sha256"],
                     f"gate.results.{stage} was judged by a different gate file than gate.sha256")

    dataset = record["dataset"]
    _fields(dataset, {"id", "bucket", "key", "version_id", "sha256"}, "dataset")
    _text(dataset["id"], "dataset.id")
    _sha(dataset["sha256"], "dataset.sha256", optional=True)  # None if the upload could not be read

    started = _time(record["started_at"], "started_at")
    ended = _time(record["ended_at"], "ended_at")
    _require(started <= ended, "ended_at is before started_at")
    _require(isinstance(record["duration_s"], (int, float)) and record["duration_s"] >= 0, "duration_s must be >= 0")

    stages = record["stages"]
    _require(isinstance(stages, list) and stages, "stages must be a non-empty list")
    names, previous_end = [], started
    for i, s in enumerate(stages):
        where = f"stages[{i}]"
        _fields(s, {"stage", "step", "status", "started_at", "ended_at", "duration_s", "step_runtime_s",
                    "cpu_s", "llm", "outputs", "error"}, where)
        _text(s["stage"], f"{where}.stage")
        _text(s["step"], f"{where}.step")
        _require(s["status"] in STAGE_STATUSES, f"{where}.status must be one of {sorted(STAGE_STATUSES)}")
        s_start, s_end = _time(s["started_at"], f"{where}.started_at"), _time(s["ended_at"], f"{where}.ended_at")
        _require(previous_end <= s_start <= s_end <= ended, f"{where}: times out of order")
        previous_end = s_end
        _require((s["status"] == "failed") == (s["error"] is not None), f"{where}: error must be set exactly when failed")
        _fields(s["llm"], set(ZERO_LLM), f"{where}.llm")
        _require(isinstance(s["outputs"], dict), f"{where}.outputs must be an object")
        names.append(s["stage"])
    _require(len(names) == len(set(names)), f"stage names repeat: {names}")
    _require(all(s["status"] == "completed" for s in stages[:-1]), "only the last stage may have failed")

    decisions = record["decisions"]
    _require(isinstance(decisions, list), "decisions must be a list")
    for i, d in enumerate(decisions):
        where = f"decisions[{i}]"
        _fields(d, {"stage", "decision", "reason", "decided_by", "at", "details"}, where)
        _require(d["stage"] in names, f"{where}: stage {d['stage']!r} did not run")
        _require(d["decision"] in DECISIONS, f"{where}.decision must be one of {sorted(DECISIONS)}")
        _text(d["reason"], f"{where}.reason")
        _text(d["decided_by"], f"{where}.decided_by")
        _time(d["at"], f"{where}.at")
        _require(isinstance(d["details"], dict), f"{where}.details must be an object")
    _require(all(d["decision"] == "proceed" for d in decisions[:-1]),
             "only the last decision may stop the run or request approval")

    for i, c in enumerate(record["concerns"]):
        _fields(c, {"stage", "concern", "raised_by", "at"}, f"concerns[{i}]")
        _require(c["stage"] in names, f"concerns[{i}]: stage {c['stage']!r} did not run")
        _text(c["concern"], f"concerns[{i}].concern")

    for i, a in enumerate(record["artifacts"]):
        _fields(a, {"kind", "bucket", "key", "sha256"}, f"artifacts[{i}]")
        _sha(a["sha256"], f"artifacts[{i}].sha256")

    candidate = record["candidate"]
    if candidate is not None:
        _require(isinstance(candidate, dict) and {"bucket", "key", "version_id", "sha256"} <= set(candidate),
                 "candidate must hold bucket, key, version_id and sha256")
        _sha(candidate["sha256"], "candidate.sha256")

    outcome = record["outcome"]
    _fields(outcome, {"status", "stage", "reason"}, "outcome")
    _require(outcome["status"] in OUTCOMES, f"outcome.status must be one of {sorted(OUTCOMES)}")
    _require(outcome["stage"] in names, f"outcome.stage {outcome['stage']!r} did not run")
    _text(outcome["reason"], "outcome.reason")
    last = decisions[-1]["decision"] if decisions else None
    if outcome["status"] == "failed":
        _require(stages[-1]["status"] == "failed" and stages[-1]["stage"] == outcome["stage"],
                 "a failed run ends with its failed stage")
    else:
        _require(stages[-1]["status"] == "completed", "a run that did not fail has no failed stage")
    if outcome["status"] == "stopped":
        _require(last == "stop" and decisions[-1]["stage"] == outcome["stage"],
                 "a stopped run ends with a stop decision at outcome.stage")
    if outcome["status"] == "awaiting_approval":
        _require(last == "request_approval", "a run awaiting approval ends with a request_approval decision")
        _require(candidate is not None, "a run awaiting approval has a candidate model")
        _require(gate["results"]["qa"] is not None and gate["results"]["qa"]["passed"],
                 "a run awaiting approval passed the QA gate")
    if outcome["status"] != "failed" and last != "stop":
        _require(last == "request_approval", "a run that neither failed nor stopped must request approval")
    json.dumps(record, allow_nan=False)  # must be strict JSON
    return record


def validate_approval(approval: dict) -> dict:
    """An approval record: the human decision on a run awaiting approval."""
    _fields(approval, {"schema_version", "run_id", "decision", "approver", "reason", "at", "registry"},
            "approval record")
    _require(approval["schema_version"] == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}")
    check_run_id(approval["run_id"])
    _require(approval["decision"] in APPROVAL_DECISIONS, f"decision must be one of {sorted(APPROVAL_DECISIONS)}")
    _text(approval["approver"], "approver")
    _text(approval["reason"], "reason")
    _time(approval["at"], "at")
    _require(isinstance(approval["registry"], dict), "registry must be an object")
    json.dumps(approval, allow_nan=False)
    return approval


# --- recorder entry point (runs in the recorder container) --------------------------------

def write(kind: str, document: dict, s3=None) -> dict:
    """Validate and store a run record or approval record, with the recorder's identity
    (or `s3`: the approval interface stores approval records with its own)."""
    from tools.storage import put_json, s3_client  # boto3: only inside the recorder container

    if kind == "record":
        key = record_key(validate(document)["run_id"])
    elif kind == "approval":
        key = approval_key(validate_approval(document)["run_id"])
    else:
        raise RunRecordError(f"unknown document kind {kind!r}")
    # Write-once: the server refuses to replace an existing record (If-None-Match), even
    # though the write-only recorder cannot see whether one exists.
    stored = put_json(s3 or s3_client(), BUCKET, key, document, {"run-id": document["run_id"]}, new=True)
    return {"bucket": BUCKET, "key": key, "sha256": stored["sha256"]}


def main() -> int:
    """python -m tools.run_record record|approval < document.json  (prints where it was stored)"""
    import os

    if os.environ.get("PIPELINE_STEP") != "recorder":
        print("tools.run_record writes only with the recorder identity", file=sys.stderr)
        return 2
    if len(sys.argv) != 2:
        print(main.__doc__, file=sys.stderr)
        return 2
    print(json.dumps(write(sys.argv[1], json.load(sys.stdin))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
