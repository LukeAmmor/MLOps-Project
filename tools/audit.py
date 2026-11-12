"""Audit records: one per DECIDE stage of a run (pipeline/flow.py RECORD stage), what the
person saw, what they chose and what came of it. They are the evidence for the paper's
question (how often does the human follow the agent, and when do they override it).

Written once by the recorder identity to reports/runs/<run_id>/audit/<seq>-<step>.json
(the recorder is write-only; every step identity is denied reports/runs/, so a step cannot
read or alter what was recorded about it), and logged to MLflow in the experiment
pipeline-audit, one MLflow run per pipeline run, where the recorder may write and nothing
else.

    python -m tools.audit store < records.json     (recorder identity only)
    python -m tools.audit mark-test <run_id> --reason TEXT --by NAME
                                                   (recorder: marks an earlier run as a test run)

Test runs (scripted tests, live checks) say is_test; analysis leaves them out by default
(load). Records are never rewritten: a run recorded before the flag existed (schema 1), or
recorded without it by mistake, is marked by a write-once test_run.json next to its records,
which load applies.

The format check is standard library only, so the host can import it as well.

Fields (validate() enforces them):
  schema_version    SCHEMA_VERSION (1: Block K; 2: is_test added; 3: Block L agents; 4: first_ranking;
                    5: recommendation.retry; 6: recommendation.leakage_flags; 7: the retry also follows
                    an answer that could not be read, with "dropped" empty, in either mode)
  run_id, seq       the run, and 1, 2, ... in the order of the run's decisions
  is_test           true for a test run (from the run's trigger)
  step, identity    the step (ingest ... release) and the identity that ran it
  profile           {"ref": the stored profile (bucket, key, sha256) or None, "sha256": hash of the
                    facts, "facts": the deterministic facts the person saw (small)}
  options           [{"option", "kind", "description"}]: the catalog tools offered, in the order shown
  recommendation    {"source": "agent" | "fail_safe", "mode": "rank" | "explain", "analysis": the
                    agent's analysis or explanation, "ranked": [{"option", "params", "reason"}] best
                    first (empty when explaining or on the fail-safe path), "dropped": the agent's
                    invalid options with their errors, "number_flags": [{"number", "where"}] numbers
                    of the agent's text found in nothing it was given, "leakage_flags": [{"rank", "where",
                    "columns", "message"}] the agent's cleaning plans that keep a column the profiler
                    flagged as leakage (agents/consistency.py; a warning, not a refusal), "fallback_reason": why the
                    fail-safe path was taken, "note", "retry": None, or the one retry, when every option
                    of the first answer was refused (rank mode) or the first answer could not be read:
                    {"reason", "analysis" and "dropped" of the first answer (None and empty when it
                    could not be read), "message": what was sent back to the agent}}
  agent             the LLM call (agents/recommend.py): model, model_digest, ollama_version,
                    settings, prompt {sha256, files, versions}, latency_s, load_s, tokens,
                    raw_response, error; after a retry, the second call, with "first_attempt"
                    (latency, tokens, raw response, error of the first); "timed_out_attempts" when a
                    call timed out and was sent again; None when no call was made
  decision          {"decision_id", "option", "params", "by", "at", "note"}
  followed_agent    against the agent's latest ranking (ranking_source): "yes" (its top option, same
                    parameters), "edited" (the top option's tool, parameters matching no ranked
                    option), "no" (another ranked option exactly, or another tool),
                    "no_recommendation" (nothing ranked); "custom" marks a refused attempt that
                    maps to no catalog option (in rejected), which is never executed
  chosen_rank       the chosen option's place in that ranking (1, 2, 3) or None
  ranking_source    "recommendation" | "chat" (the last chat answer with options) | None
  first_ranking     {"followed_agent", "chosen_rank"}: the same comparison against the agent's first
                    ranking (the recommendation, before any chat), with the same values
  chat              [{"question", "answer", "options", "dropped", "number_flags", "error", "agent",
                    "step", "decision_id", "at", "by"}]: the person's chat with the agent at this pause
  rejected          [{"at", "by", "option", "errors", "followed_agent": "custom" or None}]: decisions
                    refused before this one
  result            {"status": "completed" | "stopped", "summary": {...}, "artifacts": [refs]}
  times             {"profiled_at", "decided_at", "recorded_at"}
"""
import hashlib
import json
import re
import sys

SCHEMA_VERSION = 7
BUCKET = "reports"
EXPERIMENT = "pipeline-audit"
STEPS = ("ingest", "cleaning", "split", "model", "train", "gate", "registry", "release", "promote")
IDENTITIES = ("data", "training", "qa", "registry", "release")
FOLLOWED = ("yes", "no", "edited", "custom", "no_recommendation")
SOURCES = ("fail_safe", "agent")
RESULT_STATUSES = ("completed", "stopped")
RUN_ID = re.compile(r"^agentic-\d{8}T\d{6}Z-[0-9a-f]{6}$")
TEST_MARKER = "test_run.json"
FIELDS = {"schema_version", "run_id", "is_test", "seq", "step", "identity", "profile", "options", "recommendation",
          "agent", "decision", "followed_agent", "chosen_rank", "ranking_source", "first_ranking", "chat",
          "rejected", "result", "times"}
RECOMMENDATION = {"source", "mode", "analysis", "ranked", "dropped", "number_flags", "leakage_flags", "fallback_reason",
                  "note", "retry"}
RETRY = {"reason", "analysis", "dropped", "message"}
MODES = ("rank", "explain")


class AuditError(ValueError):
    """An audit record that does not follow the format."""


def facts_sha256(facts) -> str:
    return hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_last(record: dict) -> bool:
    """The run's last decision: the promote step's, or a stop (a person's, or a rolled-back canary)."""
    return record["step"] == STEPS[-1] or record["result"]["status"] == "stopped"


def key(record: dict) -> str:
    return f"runs/{record['run_id']}/audit/{record['seq']:02d}-{record['step']}.json"


def _require(cond, message: str) -> None:
    if not cond:
        raise AuditError(message)


def validate(record: dict) -> dict:
    _require(isinstance(record, dict), "an audit record is a JSON object")
    _require(set(record) == FIELDS, f"fields differ: missing {sorted(FIELDS - set(record))}, "
                                    f"unexpected {sorted(set(record) - FIELDS)}")
    _require(record["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(isinstance(record["run_id"], str) and RUN_ID.match(record["run_id"]), "run_id")
    _require(isinstance(record["is_test"], bool), "is_test: true or false")
    _require(isinstance(record["seq"], int) and not isinstance(record["seq"], bool) and record["seq"] >= 1, "seq")
    _require(record["step"] in STEPS, f"step {record['step']!r}")
    _require(record["identity"] in IDENTITIES, f"identity {record['identity']!r}")
    profile = record["profile"]
    _require(isinstance(profile, dict) and set(profile) == {"ref", "sha256", "facts"}, "profile fields")
    _require(profile["sha256"] == facts_sha256(profile["facts"]), "profile sha256 does not match its facts")
    options = record["options"]
    _require(isinstance(options, list) and options, "options: at least one")
    names = [o.get("option") for o in options]
    _require(all(isinstance(o, dict) and set(o) == {"option", "kind", "description"} for o in options),
             "option fields")
    rec = record["recommendation"]
    _require(isinstance(rec, dict) and set(rec) == RECOMMENDATION, "recommendation fields")
    _require(rec["source"] in SOURCES and rec["mode"] in MODES, "recommendation source, mode")
    _require(isinstance(rec["ranked"], list) and all(
        isinstance(o, dict) and set(o) == {"option", "params", "reason"} for o in rec["ranked"]), "ranked entries")
    _require({o["option"] for o in rec["ranked"]} <= set(names), "a ranked option was not shown")
    _require(isinstance(rec["dropped"], list) and isinstance(rec["number_flags"], list), "dropped, number_flags")
    _require(isinstance(rec["leakage_flags"], list) and all(
        isinstance(f, dict) and set(f) == {"rank", "where", "columns", "message"} for f in rec["leakage_flags"]),
        "leakage_flags entries")
    retry = rec["retry"]
    _require(retry is None or (isinstance(retry, dict) and set(retry) == RETRY and isinstance(retry["dropped"], list)
                               and isinstance(retry["message"], str) and str(retry["reason"]).strip() != ""
                               and (rec["mode"] == "rank" if retry["dropped"] else retry["analysis"] is None)),
             "retry: None, or the first answer's dropped options (rank mode) or nothing when it could not be read, "
             "and the message sent back")
    if rec["source"] == "fail_safe":
        _require(rec["ranked"] == [] and isinstance(rec["fallback_reason"], str),
                 "fail_safe: nothing ranked, a fallback reason")
    if rec["mode"] == "explain":
        _require(rec["ranked"] == [], "an explaining step ranks nothing")
    _require(record["ranking_source"] in (None, "recommendation", "chat"), "ranking_source")
    if record["ranking_source"] == "recommendation":
        _require(rec["source"] == "agent" and rec["ranked"], "ranking_source recommendation: nothing was ranked")
    if record["ranking_source"] is None:
        _require(record["followed_agent"] == "no_recommendation" and record["chosen_rank"] is None,
                 "no ranking: followed_agent no_recommendation, no rank")
    else:
        _require(record["followed_agent"] in ("yes", "edited", "no"), "a ranking was shown: yes, edited or no")
    rank = record["chosen_rank"]
    _require(rank is None or (isinstance(rank, int) and not isinstance(rank, bool) and 1 <= rank <= 3),
             "chosen_rank: 1 to 3 or None")
    _require(record["agent"] is None or isinstance(record["agent"], dict), "agent: an object or None")
    first = record["first_ranking"]
    _require(isinstance(first, dict) and set(first) == {"followed_agent", "chosen_rank"}, "first_ranking fields")
    ranked_first = rec["source"] == "agent" and bool(rec["ranked"])
    _require(first["followed_agent"] in (("yes", "edited", "no") if ranked_first else ("no_recommendation",)),
             "first_ranking: yes, edited or no when the agent ranked options, else no_recommendation")
    _require(first["chosen_rank"] is None or (ranked_first and first["chosen_rank"] in range(1, len(rec["ranked"]) + 1)),
             "first_ranking chosen_rank: a place in the recommendation or None")
    if record["ranking_source"] == "recommendation":
        _require(first == {"followed_agent": record["followed_agent"], "chosen_rank": record["chosen_rank"]},
                 "without a chat ranking, first_ranking equals followed_agent and chosen_rank")
    decision = record["decision"]
    _require(isinstance(decision, dict) and set(decision) == {"decision_id", "option", "params", "by", "at", "note"},
             "decision fields")
    _require(decision["option"] in names, "the chosen option was not shown")
    _require(isinstance(decision["by"], str) and decision["by"].strip(), "decision by")
    _require(record["followed_agent"] in FOLLOWED, "followed_agent")
    _require(isinstance(record["chat"], list) and isinstance(record["rejected"], list), "chat, rejected")
    _require(all(isinstance(t, dict) and "question" in t and "answer" in t for t in record["chat"]), "chat turns")
    _require(all(isinstance(a, dict) and a.get("followed_agent") in (None, "custom") for a in record["rejected"]),
             "rejected attempts: followed_agent custom or None")
    result = record["result"]
    _require(isinstance(result, dict) and set(result) == {"status", "summary", "artifacts"}, "result fields")
    _require(result["status"] in RESULT_STATUSES, "result status")
    _require(set(record["times"]) == {"profiled_at", "decided_at", "recorded_at"}, "times")
    json.dumps(record, allow_nan=False)
    return record


# --- recorder side: store and log ---------------------------------------------------------------

def _mlflow_run(client, run_id: str) -> str:
    """The MLflow run holding this pipeline run's audit records (created on first use)."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    found = client.search_runs([experiment_id], filter_string=f"tags.run_id = '{run_id}'", max_results=1)
    if found:
        return found[0].info.run_id
    return client.create_run(experiment_id, run_name=run_id, tags={"run_id": run_id}).info.run_id


def store(records: list[dict], s3, client) -> list[dict]:
    """Write each record once and log it to MLflow. A record already stored is not written
    again (the recorder cannot read it back to compare: it is write-only), only re-logged."""
    from tools.storage import AlreadyExistsError, json_bytes, put_new

    out = []
    for record in records:
        validate(record)
        data = json_bytes(record)
        try:
            ref = put_new(s3, BUCKET, key(record), data, {"run-id": record["run_id"]}, "application/json")
            status = "stored"
        except AlreadyExistsError:
            ref, status = {"bucket": BUCKET, "key": key(record), "sha256": hashlib.sha256(data).hexdigest()}, "exists"
        mlflow_run = _mlflow_run(client, record["run_id"])
        client.log_text(mlflow_run, json.dumps(record, indent=2, ensure_ascii=False),
                        f"audit/{record['seq']:02d}-{record['step']}.json")
        client.set_tag(mlflow_run, "is_test", str(record["is_test"]).lower())
        client.set_tag(mlflow_run, f"{record['seq']:02d}_{record['step']}",
                       f"{record['decision']['option']} (followed_agent: {record['followed_agent']})")
        if is_last(record):
            client.set_terminated(mlflow_run)
        out.append({"seq": record["seq"], "step": record["step"], "bucket": BUCKET, "key": ref["key"],
                    "sha256": ref["sha256"], "status": status, "mlflow_run": mlflow_run})
    return out


def marker_key(run_id: str) -> str:
    return f"runs/{run_id}/audit/{TEST_MARKER}"


def mark_test(s3, client, run_id: str, reason: str, by: str, now: str) -> dict:
    """Mark a run as a test run, once (its records stay as written)."""
    from tools.storage import json_bytes, put_new

    _require(isinstance(run_id, str) and bool(RUN_ID.match(run_id)), "run_id")
    _require(bool(reason.strip()) and bool(by.strip()), "a reason and a name are required")
    document = {"run_id": run_id, "is_test": True, "reason": reason.strip(), "marked_by": by.strip(),
                "marked_at": now}
    ref = put_new(s3, BUCKET, marker_key(run_id), json_bytes(document), {"run-id": run_id}, "application/json")
    client.set_tag(_mlflow_run(client, run_id), "is_test", "true")
    return ref | {"document": document}


# --- readers (analysis): an identity that may read reports/runs/ -----------------------------------

def load(s3, include_tests: bool = False) -> list[dict]:
    """Every audit record, test runs left out unless include_tests. Applies the test markers;
    a schema-1 record, written before the flag, is a real run unless marked."""
    from tools.run_record import RUNS_PREFIX
    from tools.storage import get_json, iter_objects

    records, marked = [], set()
    for obj in iter_objects(s3, BUCKET, RUNS_PREFIX):
        parts = obj["Key"].split("/")
        if len(parts) != 4 or parts[2] != "audit":
            continue
        document, _ = get_json(s3, BUCKET, obj["Key"])
        if parts[3] == TEST_MARKER:
            marked.add(document["run_id"])
        elif re.fullmatch(r"\d{2}-[a-z]+\.json", parts[3]):
            records.append(document)
    out = []
    for record in records:
        record = record | {"is_test": bool(record.get("is_test")) or record["run_id"] in marked}
        if include_tests or not record["is_test"]:
            out.append(record)
    return sorted(out, key=lambda r: (r["run_id"], r["seq"]))


def main(argv=None) -> int:
    """python -m tools.audit store < records.json            (prints where each record went)
    python -m tools.audit mark-test <run_id> --reason TEXT --by NAME"""
    import argparse
    import contextlib
    import os

    if os.environ.get("PIPELINE_STEP") != "recorder":
        print("tools.audit writes only with the recorder identity", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(prog="python -m tools.audit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("store")
    mark = sub.add_parser("mark-test")
    mark.add_argument("run_id")
    mark.add_argument("--reason", required=True)
    mark.add_argument("--by", required=True)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit:
        return 2
    records = json.load(sys.stdin) if args.command == "store" else None
    with contextlib.redirect_stdout(sys.stderr):   # the host reads the last stdout line: only the result
        from mlflow import MlflowClient

        from tools.run_record import utc_now
        from tools.storage import s3_client

        if args.command == "store":
            result = store(records, s3_client(), MlflowClient())
        else:
            result = mark_test(s3_client(), MlflowClient(), args.run_id, args.reason, args.by, utc_now())
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
