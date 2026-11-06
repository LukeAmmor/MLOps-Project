"""A whole pipeline in one process, served through the interface's mailbox: the containers
run in-process (tests/test_flow.py InProcess) on MemoryS3 with a throwaway MLflow, the relay
container too, and the host side is the real watcher and mailbox (host/). Used by the mailbox
tests and by the interface's page tests, which read and write the same store."""
import json

from host.mailbox import Mailbox
from host.runs import RunDir
from host.watcher import Watcher
from pipeline import tasks
from tests.test_flow import SCRIPT, InProcess, ScriptedLLM, churn_csv
from tools import mailbox

APPROVER = "Test Approver"


class Runner(InProcess):
    """InProcess plus the relay container (identity pipeline-relay)."""

    def relay(self, inputs):
        self.calls.append(("relay_sync", "relay"))
        return tasks.task_relay_sync(json.loads(json.dumps(inputs)), s3=self.s3)["outputs"]


class World:
    def __init__(self, tmp_path, mlflow_client, llm=None):
        self.llm = llm
        self.runner = Runner(tmp_path, mlflow_client, llm)
        self.s3, self.runs = self.runner.s3, tmp_path / "runs"
        self.mailbox = Mailbox(self.runner, self.runs, build=False, log=lambda *_: None)
        self.watcher = Watcher(self.runner, self.runs, log=lambda *_: None, mailbox=self.mailbox)

    def settle(self) -> None:
        """What the watcher's loop does until nothing is left: actions, then mailbox syncs."""
        while self.watcher.tick() or self.watcher.sync_mailbox(0):
            pass
        self.watcher.sync_mailbox(0)   # publish the last state

    def run(self) -> RunDir:
        (path,) = [p for p in self.runs.iterdir() if p.is_dir()]
        return RunDir(self.runs, path.name)

    def view(self) -> dict:
        return self.run().read("view.json")

    def upload(self, data: bytes | None = None, name: str = "churn.csv", by: str = APPROVER,
               is_test: bool = True) -> dict:
        request = mailbox.put_upload(self.s3, churn_csv() if data is None else data, name, by, is_test)
        self.settle()
        return request

    def item(self, kind: str, by: str = APPROVER, **fields) -> dict:
        view = self.view()
        return {"kind": kind, "run_id": self.run().run_id, "decision_id": view["pending"]["decision_id"],
                "step": view["step"], "by": by} | fields

    def send(self, kind: str, **fields) -> str:
        key = mailbox.put_item(self.s3, self.item(kind, **fields))
        self.settle()
        return key

    def advance_to(self, step: str | None, script=SCRIPT) -> None:
        """Decide through the mailbox, as the script says, until the run pauses at `step`
        (None: until it ends)."""
        decisions = {name: (option, params) for name, option, params in script}
        while self.view()["status"] == "waiting_decision" and self.view()["step"] != step:
            option, params = decisions[self.view()["step"]]
            self.send("decision", option=option, params=params)
        view = self.view()
        assert (view["step"] == step and view["status"] == "waiting_decision") if step else \
            view["status"] in ("finished", "stopped"), (step, view["status"], view.get("step"))

def scripted_world(tmp_path, mlflow_client) -> World:
    return World(tmp_path, mlflow_client, ScriptedLLM())
