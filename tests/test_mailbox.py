"""Block M: the interface's mailbox (tools/mailbox.py), its relay task (pipeline/tasks.py
relay_sync) and the watcher's side (host/mailbox.py), with the containers run in-process
(tests/test_flow.py InProcess) on MemoryS3. A run goes from an upload to its end with every
decision sent as a mailbox item, checked by the step's container exactly as host.decide does."""
import pytest

from host.mailbox import IDLE_WAITS
from host.watcher import Watcher
from pipeline import tasks
from tests.mailbox_world import APPROVER, World
from tests.test_flow import SCRIPT, churn_csv, mlflow_client  # noqa: F401 - fixture
from tools import mailbox
from tools.storage import get_json, put_json, put_new


@pytest.fixture
def box(tmp_path, mlflow_client):  # noqa: F811
    world = World(tmp_path, mlflow_client)
    return world.runner, world.runs, world.mailbox, world


def settle(world) -> None:
    world.settle()


def only_run(runs):
    from host.runs import RunDir

    (path,) = [p for p in runs.iterdir() if p.is_dir()]
    return RunDir(runs, path.name)


def item(run, kind, **fields):
    view = run.read("view.json")
    return {"kind": kind, "run_id": run.run_id, "decision_id": view["pending"]["decision_id"],
            "step": view["step"], "by": APPROVER} | fields


# --- formats ---------------------------------------------------------------------------------

def test_uploads_and_items_are_checked_and_written_once():
    from tests.fakes import MemoryS3

    s3 = MemoryS3()
    request = mailbox.put_upload(s3, b"a,b\n1,2\n", "small file.csv", " Amine ", True)
    assert request["by"] == "Amine" and request["is_test"] is True and mailbox.UPLOAD_ID.match(request["upload_id"])
    data_key, request_key = mailbox.upload_keys(request["upload_id"])
    assert get_json(s3, "interface", request_key)[0] == request and set(s3.keys("interface")) == {data_key, request_key}
    for name, by in (("../etc/passwd", "A"), ("data.xlsx", "A"), ("ok.csv", "  ")):
        with pytest.raises(mailbox.MailboxError):
            mailbox.put_upload(s3, b"a\n1\n", name, by, False)
    good = {"kind": "decision", "run_id": "agentic-20261106T090000Z-a1a1a1", "decision_id": "d1", "step": "split",
            "option": "split", "params": {"test_size": 0.2}, "by": "A"}
    key = mailbox.put_item(s3, good)
    assert mailbox.ITEM_KEY.match(key) and get_json(s3, "interface", key)[0]["at"]
    for bad, message in ((good | {"by": ""}, "by"), (good | {"params": "x"}, "params"),
                         (good | {"kind": "approve"}, "kind"), (good | {"run_id": "classic-x"}, "run_id"),
                         ({**good, "kind": "chat"}, "turn"), (good | {"note": "x" * 5000}, "note")):
        with pytest.raises(mailbox.MailboxError, match=message):
            mailbox.put_item(s3, bad)


def test_run_status_in_words():
    assert mailbox.run_status(None)["code"] == "starting"
    waiting = {"status": "waiting_decision", "step": "split", "audit": [{}, {}]}
    assert mailbox.run_status(waiting) == {"code": "paused", "step": "split", "done": 2,
                                           "text": "paused at step split: waiting for a decision"}
    assert mailbox.run_status(waiting, decision_filed=True)["text"] == "applying the decision at step split"
    assert mailbox.run_status(waiting, {"step": "split", "error": "x\nOOM"})["text"] == "failed at step split: OOM"


def test_the_relay_writes_only_state_and_returns_what_is_new():
    from tests.fakes import MemoryS3

    s3 = MemoryS3()
    with pytest.raises(mailbox.MailboxError, match="only under state/"):
        tasks.task_relay_sync({"publish": {"decisions/x.json": {}}}, s3=s3)
    request = mailbox.put_upload(s3, b"a,b\n1,2\n", "f.csv", "A", False)
    key = mailbox.put_item(s3, {"kind": "custom", "run_id": "agentic-20261106T090000Z-a1a1a1", "decision_id": "d",
                                "step": "split", "request": "use xgboost", "by": "A"})
    put_json(s3, "interface", "decisions/agentic-20261106T090000Z-a1a1a1/forged.json", {"kind": "decision"})
    out = tasks.task_relay_sync({"publish": {mailbox.INDEX_KEY: {"runs": []}}}, s3=s3)["outputs"]
    assert out["published"] == [mailbox.INDEX_KEY]
    assert [u["upload_id"] for u in out["uploads"]] == [request["upload_id"]] and out["uploads"][0]["errors"] == []
    by_key = {i["key"]: i for i in out["items"]}
    assert by_key[key]["errors"] == [] and by_key[key]["item"]["request"] == "use xgboost"
    assert by_key["decisions/agentic-20261106T090000Z-a1a1a1/forged.json"]["errors"]   # not an item key
    again = tasks.task_relay_sync({"seen_uploads": [request["upload_id"]], "seen_items": list(by_key)}, s3=s3)
    assert again["outputs"]["uploads"] == [] and again["outputs"]["items"] == []


# --- a run through the mailbox -----------------------------------------------------------------

def test_a_run_from_upload_to_end_through_the_mailbox(box):
    runner, runs, mail, world = box
    request = mailbox.put_upload(runner.s3, churn_csv(), "churn.csv", APPROVER, True)
    settle(world)
    run = only_run(runs)
    start = run.read("start.json")
    assert start["upload"]["upload_id"] == request["upload_id"] and start["trigger"]["by"] == APPROVER
    assert start["trigger"]["via"] == "interface" and start["trigger"]["is_test"] is True
    assert "csv" not in start                              # the data step read the file from the mailbox
    index = mailbox.read_index(runner.s3)
    assert index["uploads"][request["upload_id"]] == index["uploads"][request["upload_id"]] | {
        "status": "started", "run_id": run.run_id}
    assert index["runs"][0]["status"]["code"] == "paused" and index["runs"][0]["by"] == APPROVER

    # at ingest: a chat turn, a custom request and a refused decision, then the script's decisions
    turn = {"question": "Why churn?", "answer": "It is the outcome.", "options": None, "dropped": [],
            "number_flags": [], "error": None, "agent": None, "at": "2026-11-06T09:00:00.000Z"}
    mailbox.put_item(runner.s3, item(run, "chat", turn=turn))
    mailbox.put_item(runner.s3, item(run, "custom", request="Train an XGBoost model"))
    mailbox.put_item(runner.s3, item(run, "decision", option="choose_target", params={"target": "nope"}))
    settle(world)
    state = mailbox.read_state(runner.s3, run.run_id)
    assert state["status"]["code"] == "paused" and state["view"]["step"] == "ingest"
    assert [h["status"] for h in state["handled"]] == ["added", "logged", "refused"]
    assert [a.get("followed_agent") for a in state["rejected"]] == ["custom", None]
    assert "no column named 'nope'" in state["rejected"][1]["errors"][0]
    assert state["chat"][0]["question"] == "Why churn?" and state["chat"][0]["by"] == APPROVER
    stale = item(run, "decision", option="choose_target", params={"target": "churn"})
    for step, option, params in SCRIPT:
        view = run.read("view.json")
        assert view["status"] == "waiting_decision" and view["step"] == step, (step, view["status"])
        mailbox.put_item(runner.s3, item(run, "decision", option=option, params=params))
        settle(world)
    assert run.read("view.json")["status"] == "finished"
    mailbox.put_item(runner.s3, stale)                     # an answer to a pause long gone
    settle(world)
    state = mailbox.read_state(runner.s3, run.run_id)
    assert state["handled"][-1]["status"] == "stale" and state["status"]["code"] == "finished"
    records = state["view"]["audit"]
    assert [r["step"] for r in records] == [s for s, _, _ in SCRIPT]
    assert {r["decision"]["by"] for r in records} == {APPROVER}           # the approver of the form, every time
    assert records[0]["chat"][0]["question"] == "Why churn?"              # the chat went into the record
    assert [a.get("followed_agent") for a in records[0]["rejected"]] == ["custom", None]
    assert all(r["is_test"] for r in records)


def test_an_upload_changed_after_its_request_fails_the_run(box):
    runner, runs, mail, world = box
    request = mailbox.put_upload(runner.s3, churn_csv(), "churn.csv", APPROVER, False)
    data_key, _ = mailbox.upload_keys(request["upload_id"])
    runner.s3.versions[("interface", data_key)][-1]["Body"] = churn_csv(seed=1)   # swapped behind the request
    settle(world)
    run = only_run(runs)
    assert "sha256" in run.read("failed.json")["error"]
    assert mailbox.read_state(runner.s3, run.run_id)["status"]["code"] == "failed"


def test_a_file_the_pipeline_refuses_is_told_in_plain_words(box):
    runner, runs, mail, world = box
    mailbox.put_upload(runner.s3, b"a,a \n1,2\n", "dup.csv", APPROVER, False)
    settle(world)
    run = only_run(runs)
    failed = run.read("failed.json")
    assert failed["file_refused"] is True and failed["step"] == "ingest"
    assert failed["error"] == "duplicate column names (after removing spaces): ['a']"
    status = mailbox.read_state(runner.s3, run.run_id)["status"]
    assert status["code"] == "failed" and status["step"] == "ingest"
    assert status["text"] == ("The file was not accepted: duplicate column names (after removing spaces): ['a']. "
                              "Correct it and upload it again.")


def test_a_bad_upload_request_is_refused_and_shown(box):
    runner, runs, mail, world = box
    upload_id = mailbox.new_upload_id()
    data_key, request_key = mailbox.upload_keys(upload_id)
    put_new(runner.s3, "interface", data_key, b"a\n1\n")
    put_json(runner.s3, "interface", request_key, {"upload_id": upload_id, "name": "x.csv"}, new=True)
    settle(world)
    assert not runs.exists() or not [p for p in runs.iterdir() if p.is_dir()]
    refused = mailbox.read_index(runner.s3)["uploads"][upload_id]
    assert refused["status"] == "refused" and any("sha256" in e for e in refused["errors"])


def test_states_are_published_only_when_they_change(box):
    runner, runs, mail, world = box
    mailbox.put_upload(runner.s3, churn_csv(), "churn.csv", APPROVER, True)
    settle(world)
    run = only_run(runs)
    key = mailbox.state_key(run.run_id)
    versions = len(runner.s3.versions[("interface", key)])
    world.watcher.sync_mailbox(0)
    world.watcher.sync_mailbox(0)
    assert len(runner.s3.versions[("interface", key)]) == versions        # unchanged: not rewritten
    assert len(runner.s3.versions[("interface", mailbox.INDEX_KEY)]) > 2   # the index is the heartbeat


class _Done(BaseException):   # the watcher logs every Exception from a sync and goes on
    pass


class _Box:
    """A mailbox that answers each sync from a script (None: stop the loop) and keeps the waits."""

    def __init__(self, answers):
        self.answers, self.waits = list(answers), []

    def sync(self, wait_s):
        self.waits.append(wait_s)
        answer = self.answers.pop(0)
        if answer is None:
            raise _Done
        return answer


class _NoRuns:
    def status(self):
        return {}


def test_an_idle_watcher_waits_longer_and_longer_and_activity_resets_it(tmp_path):
    box = _Box([False, False, False, False, False, True, False, None])
    with pytest.raises(_Done):
        Watcher(_NoRuns(), tmp_path, log=lambda *_: None, mailbox=box).run_forever()
    assert box.waits == [20, 30, 45, 60, 60, 60, 20, 30]


def test_the_longest_wait_keeps_the_interface_heartbeat_fresh():
    assert max(IDLE_WAITS) == mailbox.MAX_WAIT_S and max(IDLE_WAITS) + 20 <= mailbox.HEARTBEAT_LATE_S
