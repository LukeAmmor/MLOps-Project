"""Audit records (tools/audit.py): the format, the write-once store by the recorder, the
MLflow log; and the host commands that show a pause and parse a decision."""
import copy
import io
import json
import sys

import pytest

from host import decide as decide_cmd
from host.runs import RunDir, show
from tests.fakes import MemoryS3
from tools import audit

RUN = "agentic-20261106T090000Z-a1a1a1"


def record(**changes) -> dict:
    facts = {"rows": 10}
    base = {
        "schema_version": 7, "run_id": RUN, "is_test": True, "seq": 1, "step": "ingest", "identity": "data",
        "profile": {"ref": None, "sha256": audit.facts_sha256(facts), "facts": facts},
        "options": [{"option": "choose_target", "kind": "action", "description": "d"},
                    {"option": "stop_run", "kind": "action", "description": "d"}],
        "recommendation": {"source": "fail_safe", "mode": "rank", "analysis": None, "ranked": [], "dropped": [],
                           "number_flags": [], "leakage_flags": [], "fallback_reason": "LLM failed: timed out", "note": "n", "retry": None},
        "agent": None,
        "decision": {"decision_id": "i1", "option": "choose_target", "params": {"target": "y"}, "by": "Amine Ammor",
                     "at": "2026-11-06T09:00:00Z", "note": None},
        "followed_agent": "no_recommendation", "chosen_rank": None, "ranking_source": None,
        "first_ranking": {"followed_agent": "no_recommendation", "chosen_rank": None}, "chat": [], "rejected": [],
        "result": {"status": "completed", "summary": {}, "artifacts": []},
        "times": {"profiled_at": "a", "decided_at": "b", "recorded_at": "c"},
    }
    for path, value in changes.items():
        target = base
        *parents, last = path.split(".")
        for p in parents:
            target = target[p]
        target[last] = value
    return base


RANKED = [{"option": "choose_target", "params": {"target": "y"}, "reason": "y is the outcome."},
          {"option": "choose_target", "params": {"target": "z"}, "reason": "z could be."}]


def agent_record(**changes) -> dict:
    return record(**{"recommendation.source": "agent", "recommendation.analysis": "a",
                     "recommendation.ranked": RANKED, "recommendation.fallback_reason": None,
                     "agent": {"model": "qwen3.5:9b"}, "followed_agent": "yes", "chosen_rank": 1,
                     "ranking_source": "recommendation",
                     "first_ranking": {"followed_agent": "yes", "chosen_rank": 1}} | changes)


RETRY = {"reason": "the 1 proposed options were all dropped", "analysis": "a",
         "dropped": [{"option": "choose_target", "params": {"target": "q"}, "reason": "r", "errors": ["no column q"]}],
         "message": "None of your options can be shown"}


def test_a_retry_is_recorded_with_the_first_answer():
    assert audit.validate(agent_record(**{"recommendation.retry": RETRY}))
    assert audit.validate(record(**{"recommendation.retry": RETRY}))      # the retry did not help: fail-safe
    for bad in ({}, RETRY | {"dropped": []}, {k: v for k, v in RETRY.items() if k != "message"}):
        with pytest.raises(audit.AuditError, match="retry"):
            audit.validate(agent_record(**{"recommendation.retry": bad}))


UNREADABLE = {"reason": "the first answer could not be read: options: not a list", "analysis": None, "dropped": [],
              "message": "Your answer could not be read: options: not a list. Call submit_recommendation again"}


def test_a_retry_after_an_answer_that_could_not_be_read():
    assert audit.validate(agent_record(**{"recommendation.retry": UNREADABLE}))
    assert audit.validate(record(**{"recommendation.retry": UNREADABLE}))                 # then the fail-safe
    assert audit.validate(record(**{"recommendation.mode": "explain", "recommendation.retry": UNREADABLE}))
    for mode, bad in (("explain", RETRY), ("rank", UNREADABLE | {"analysis": "a"}), ("rank", UNREADABLE | {"reason": " "})):
        with pytest.raises(audit.AuditError, match="retry"):   # refused options exist only when ranking
            audit.validate(record(**{"recommendation.mode": mode, "recommendation.retry": bad}))


def test_a_good_record_validates():
    assert audit.validate(record()) and audit.key(record()) == f"runs/{RUN}/audit/01-ingest.json"
    assert audit.validate(agent_record())
    assert audit.validate(agent_record(followed_agent="no", chosen_rank=2, first_ranking={"followed_agent": "no",
                                                                                          "chosen_rank": 2}))
    assert audit.validate(agent_record(followed_agent="edited", chosen_rank=None,
                                       first_ranking={"followed_agent": "edited", "chosen_rank": None}))
    # the person took the chat's option: followed against the chat, not against the first ranking
    assert audit.validate(agent_record(ranking_source="chat", followed_agent="yes", chosen_rank=1,
                                       first_ranking={"followed_agent": "no", "chosen_rank": None}))
    custom = {"at": "t", "by": "A", "option": None, "request": "x", "errors": ["unsupported"], "followed_agent": "custom"}
    assert audit.validate(agent_record(rejected=[custom]))


@pytest.mark.parametrize("changes, message", [
    ({"seq": 0}, "seq"),
    ({"step": "deploy"}, "step"),
    ({"run_id": "classic-20261024T162052Z-f2f41d"}, "run_id"),
    ({"followed_agent": "yes"}, "no ranking: followed_agent no_recommendation"),   # nothing to follow
    ({"recommendation.ranked": RANKED}, "fail_safe: nothing ranked"),
    ({"recommendation.fallback_reason": None}, "a fallback reason"),
    ({"ranking_source": "recommendation", "followed_agent": "yes", "chosen_rank": 1}, "nothing was ranked"),
    ({"recommendation.ranked": [{"option": "choose_target"}]}, "ranked entries"),
    ({"recommendation.mode": "explain", "recommendation.source": "agent", "recommendation.ranked": RANKED},
     "an explaining step ranks nothing"),
    ({"rejected": [{"option": "x", "errors": [], "followed_agent": "yes"}]}, "custom or None"),
    ({"chat": [{"text": "hi"}]}, "chat turns"),
    ({"decision.option": "delete_everything"}, "not shown"),
    ({"decision.by": " "}, "decision by"),
    ({"profile.facts": {"rows": 11}}, "does not match its facts"),
    ({"result.status": "maybe"}, "result status"),
    ({"is_test": "yes"}, "is_test"),
    ({"is_test": None}, "is_test"),
])
def test_bad_records_are_refused(changes, message):
    with pytest.raises(audit.AuditError, match=message):
        audit.validate(record(**changes))


@pytest.mark.parametrize("changes, message", [
    ({"followed_agent": "no_recommendation"}, "yes, edited or no"),
    ({"chosen_rank": 4}, "chosen_rank"),
    ({"chosen_rank": True}, "chosen_rank"),
    ({"ranking_source": "guess"}, "ranking_source"),
    ({"first_ranking": {"followed_agent": "no", "chosen_rank": None}}, "first_ranking equals followed_agent"),
    ({"first_ranking": {"followed_agent": "no_recommendation", "chosen_rank": None}}, "first_ranking: yes, edited"),
    ({"first_ranking": {"followed_agent": "yes", "chosen_rank": 3}}, "a place in the recommendation"),
    ({"recommendation.ranked": [RANKED[0] | {"option": "deploy"}]}, "not shown"),
])
def test_bad_agent_records_are_refused(changes, message):
    with pytest.raises(audit.AuditError, match=message):
        audit.validate(agent_record(**changes))


def test_an_extra_or_missing_field_is_refused():
    extra = record() | {"comment": "x"}
    with pytest.raises(audit.AuditError, match="unexpected"):
        audit.validate(extra)
    missing = record()
    del missing["chat"]
    with pytest.raises(audit.AuditError, match="missing"):
        audit.validate(missing)


class FakeMlflow:
    def __init__(self):
        self.runs, self.texts, self.tags, self.ended = {}, {}, {}, []

    def get_experiment_by_name(self, name):
        return type("E", (), {"experiment_id": "7"})() if name == audit.EXPERIMENT else None

    def search_runs(self, ids, filter_string, max_results):
        run_id = filter_string.split("'")[1]
        return [type("R", (), {"info": type("I", (), {"run_id": self.runs[run_id]})()})()] if run_id in self.runs else []

    def create_run(self, experiment_id, run_name, tags):
        self.runs[run_name] = f"mlflow-{len(self.runs) + 1}"
        return type("R", (), {"info": type("I", (), {"run_id": self.runs[run_name]})()})()

    def log_text(self, run, text, path):
        self.texts[(run, path)] = text

    def set_tag(self, run, key, value):
        self.tags[(run, key)] = value

    def set_terminated(self, run):
        self.ended.append(run)


def test_the_recorder_writes_once_and_logs_to_mlflow():
    s3, mlflow = MemoryS3(readable=False), FakeMlflow()   # the recorder is write-only
    first = audit.store([record(), record(seq=2, step="cleaning")], s3, mlflow)
    assert [r["status"] for r in first] == ["stored", "stored"] and first[0]["mlflow_run"] == "mlflow-1"
    assert sorted(k for _, k in s3.versions) == [f"runs/{RUN}/audit/01-ingest.json", f"runs/{RUN}/audit/02-cleaning.json"]
    again = audit.store([record()], s3, mlflow)            # the host repeats after a restart
    assert again[0]["status"] == "exists" and len(s3.versions[("reports", f"runs/{RUN}/audit/01-ingest.json")]) == 1
    assert ("mlflow-1", "audit/02-cleaning.json") in mlflow.texts and len(mlflow.runs) == 1
    assert mlflow.tags[("mlflow-1", "01_ingest")] == "choose_target (followed_agent: no_recommendation)"
    assert mlflow.ended == []                              # the run goes on
    stop = record(seq=3, step="split", **{"result.status": "stopped"})
    audit.store([stop], s3, mlflow)
    assert mlflow.ended == ["mlflow-1"]                    # its last record closes the MLflow run
    with pytest.raises(audit.AuditError):
        audit.store([record(seq=-1)], s3, mlflow)


def test_analysis_leaves_test_runs_out_unless_asked():
    s3, mlflow = MemoryS3(), FakeMlflow()
    real = "agentic-20261106T100000Z-c3c3c3"
    old = "agentic-20261105T193238Z-238971"
    audit.store([record(), record(seq=2, step="cleaning")], s3, mlflow)          # a scripted test run
    audit.store([record(run_id=real, is_test=False)], s3, mlflow)                # a real run
    v1 = {k: v for k, v in record(run_id=old).items() if k != "is_test"} | {"schema_version": 1}
    s3.put_object(Bucket="reports", Key=f"runs/{old}/audit/01-ingest.json", Body=json.dumps(v1).encode(),
                  Metadata={"sha256": __import__("hashlib").sha256(json.dumps(v1).encode()).hexdigest()})
    assert [r["run_id"] for r in audit.load(s3)] == [old, real]                  # schema 1, not marked: real
    marked = audit.mark_test(s3, mlflow, old, "Block K live check", "Claude Code", "2026-11-06T10:00:00Z")
    assert marked["key"] == f"runs/{old}/audit/test_run.json" and mlflow.tags[("mlflow-3", "is_test")] == "true"
    assert [r["run_id"] for r in audit.load(s3)] == [real]
    everything = audit.load(s3, include_tests=True)
    assert [(r["run_id"], r["seq"], r["is_test"]) for r in everything] == [
        (old, 1, True), (RUN, 1, True), (RUN, 2, True), (real, 1, False)]
    with pytest.raises(Exception):                                               # write-once
        audit.mark_test(s3, mlflow, old, "again", "Claude Code", "later")
    with pytest.raises(audit.AuditError):
        audit.mark_test(s3, mlflow, old, " ", "Claude Code", "later")


def test_only_the_recorder_identity_stores(monkeypatch):
    monkeypatch.setenv("PIPELINE_STEP", "data")
    monkeypatch.setattr(sys, "argv", ["audit", "store"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("[]"))
    assert audit.main() == 2


# --- host commands -----------------------------------------------------------------------------

PAYLOAD = {"step": "split", "summary": "300 rows after cleaning.",
           "recommendation": {"source": "agent", "mode": "rank", "analysis": "300 rows are enough.",
                              "ranked": [{"option": "split", "params": {"test_size": 0.2}, "reason": "The default."}],
                              "dropped": [{"option": "split", "params": {"test_size": 0.9}, "reason": "r",
                                           "errors": ["test_size: at most 0.5"]}],
                              "number_flags": [{"number": "0.9", "where": "reason 1 (split)", "message": "not found in the facts, please verify"}],
                              "leakage_flags": [], "fallback_reason": None, "note": "The agent's options, best first.", "retry": None},
           "agent": {"model": "qwen3.5:9b", "latency_s": 4.2, "error": None},
           "options": [{"option": "split", "description": "Split the rows."},
                       {"option": "stop_run", "description": "Stop."}],
           "parameters": {"split": {"properties": {"test_size": {}}, "required": []},
                          "stop_run": {"properties": {"reason": {}}, "required": ["reason"]}},
           "tools": []}
VIEW = {"status": "waiting_decision", "step": "split", "identity": "data",
        "pending": {"decision_id": "i9", "payload": PAYLOAD}}


@pytest.mark.parametrize("choice, params, expected", [
    ("split", None, ("split", {})),
    ("split", '{"test_size": 0.3}', ("split", {"test_size": 0.3})),
    ('{"test_size": 0.3}', None, ("split", {"test_size": 0.3})),          # the step's one option
    ("stop_run", '{"reason": "bad data"}', ("stop_run", {"reason": "bad data"})),
])
def test_the_decide_command_reads_an_option_and_its_parameters(choice, params, expected):
    assert decide_cmd.parse_choice(VIEW, choice, params) == expected


@pytest.mark.parametrize("choice, params, message", [
    ("split", "{test_size: 0.3}", "not valid JSON"),
    ("split", "[0.3]", "a JSON object"),
    ('{"a": 1}', '{"b": 2}', "option name first"),
])
def test_the_decide_command_refuses_what_it_cannot_read(choice, params, message):
    with pytest.raises(decide_cmd.DecideError, match=message):
        decide_cmd.parse_choice(VIEW, choice, params)


def test_a_decision_needs_a_paused_run_and_no_filed_decision(tmp_path):
    run = RunDir(tmp_path, RUN)
    with pytest.raises(decide_cmd.DecideError, match="not waiting"):
        decide_cmd.decide(run, "split", None, "A", None, runner=None)
    run.write("view.json", VIEW)
    run.write("decision.json", {"decision_id": "i9"})
    with pytest.raises(decide_cmd.DecideError, match="already filed"):
        decide_cmd.decide(run, "split", None, "A", None, runner=None)


def test_show_prints_the_pause_for_a_person(tmp_path):
    run = RunDir(tmp_path, RUN)
    run.write("view.json", VIEW)
    run.write("rejected.json", [{"at": "t", "by": "A", "option": "split", "errors": ["test_size: too large"]}])
    text = show(run)
    assert "waiting for a decision at step split" in text and "300 rows after cleaning." in text
    assert "  - split (test_size?): Split the rows." in text and "  - stop_run (reason): Stop." in text
    assert "Refused earlier (t, A): test_size: too large" in text and f"python -m host.decide {RUN}" in text
    assert "Agent (qwen3.5:9b, 4.2 s): analysis\n  300 rows are enough." in text
    assert '  1. split {"test_size": 0.2}\n     The default.' in text
    assert "(an invalid option was dropped: split - test_size: at most 0.5)" in text
    assert "! 0.9 (reason 1 (split)): not found in the facts, please verify" in text and f"python -m host.chat {RUN}" in text
    assert copy.deepcopy(VIEW) == run.read("view.json")
    assert json.loads((run.path / "view.json").read_text())["step"] == "split"


def test_a_custom_request_is_logged_not_executed(tmp_path):
    run = RunDir(tmp_path, RUN)
    with pytest.raises(decide_cmd.DecideError, match="not waiting"):
        decide_cmd.log_custom(run, "use a time split", "A")
    run.write("view.json", VIEW)
    with pytest.raises(decide_cmd.DecideError, match="request text"):
        decide_cmd.log_custom(run, " ", "A")
    attempt = decide_cmd.log_custom(run, "use a time split", "A")
    assert attempt["followed_agent"] == "custom" and attempt["option"] is None
    assert run.read("rejected.json") == [attempt] and not run.read("decision.json")     # nothing filed to run
