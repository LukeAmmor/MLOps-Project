"""Block K: the graph (pipeline/flow.py, pipeline/steps.py), the watcher (host/watcher.py) and
the decide command (host/decide.py), end to end on a small synthetic dataset.

The containers are run in-process (InProcess below): each call gets its own context with one
identity, the graph is rebuilt and reads the checkpoint from the SQLite file, and results
cross a JSON boundary, as they do between a container and the host. Storage is MemoryS3,
MLflow a throwaway SQLite store; the host code is the real one."""
import base64
import io
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from host.decide import decide
from host.runs import RunDir, show, start_inputs
from host.watcher import Watcher
from pipeline import flow, steps, tasks
from tests.fakes import COMMIT, FakeCluster, MemoryS3, image
from tools import audit, registry, release
from tools.model_file import load_model, prediction_fingerprint
from tools.storage import put_json

RUN_A = "agentic-20261106T090000Z-a1a1a1"
RUN_B = "agentic-20261106T090500Z-b2b2b2"


def churn_csv(n: int = 320, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    plan = rng.integers(1, 5, n)
    group = rng.choice(["A", "B"], n)
    churn = (plan == 2) | ((age < 30) & (rng.random(n) < 0.6))
    df = pd.DataFrame({
        "customer_id": [f"K{i:05d}" for i in range(n)],
        "age": [None if i % 15 == 0 else str(a) for i, a in enumerate(age)],
        "income": [f"{v:.2f}" for v in rng.normal(3000, 700, n)],
        "city": [None if i % 20 == 0 else c for i, c in enumerate(rng.choice(["Rabat", "Fes", "Tanger"], n))],
        "plan_code": plan.astype(str),
        "signup": [f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)],
        "source": ["web"] * n,
        "group": group,
        "churn": np.where(churn, "yes", "no"),
    })
    df.loc[[7, 50], "churn"] = None
    df = pd.concat([df, df.iloc[:4]], ignore_index=True)
    return df.to_csv(index=False).encode()


def leaky_churn_csv() -> bytes:
    """churn_csv with a column that copies the target under another name: the profiler flags it
    as leakage (agents/consistency.py tests)."""
    df = pd.read_csv(io.BytesIO(churn_csv()), dtype=str, keep_default_na=False)
    df.insert(len(df.columns) - 1, "renewal_status", df["churn"].map({"yes": "lost", "no": "kept", "": ""}))
    return df.to_csv(index=False).encode()


PLAN = {"row_operations": [{"tool": "drop_duplicates"},
                           {"tool": "drop_missing_target", "params": {"target": "churn"}}],
        "transforms": [{"tool": "impute", "params": {"columns": ["age"], "strategy": "median"}},
                       {"tool": "scale", "params": {"columns": ["age", "income"], "method": "standard"}},
                       {"tool": "impute", "params": {"columns": ["city"], "strategy": "most_frequent"}},
                       {"tool": "encode", "params": {"columns": ["city", "plan_code", "group"], "method": "onehot"}},
                       {"tool": "drop_columns", "params": {"columns": ["signup", "source"]}}]}

SCRIPT = [  # (step, option, parameters): the person's decisions, in order
    ("ingest", "choose_target", {"target": "churn", "sensitive": "group"}),
    ("cleaning", "cleaning_plan", PLAN),
    ("split", "split", {"test_size": 0.25}),
    ("model", "logistic_regression", {"class_weight": "balanced"}),
    ("train", "train_and_evaluate", {}),
    ("gate", "approve_registration", {}),
    ("registry", "register_candidate", {}),
    ("release", "deploy_canary", {}),
    ("promote", "promote_model", {}),
]


class InProcess:
    """Runs the containers' tasks in this process; records which identity ran what."""

    def __init__(self, tmp_path, mlflow_client, llm=None):
        self.s3, self.mlflow, self.llm = MemoryS3(), mlflow_client, llm
        self.db = tmp_path / "state" / "graph.sqlite"
        self.calls = []
        self.cluster = FakeCluster({})
        self.image_kind = "good"     # what the serving image built next does (tests/fakes.py FakeCluster)

    def ctx(self, identity):
        return flow.Ctx(identity=identity, s3=lambda: self.s3, mlflow=lambda: self.mlflow, db_path=self.db,
                        llm=(lambda **_: self.llm) if self.llm else None,
                        cluster=lambda: self.cluster, sleep=lambda _: None)

    def family_production(self):
        """What host/runs.py does: the registry identity reads the production pointers."""
        self.calls.append(("family_production", "registry"))
        return json.loads(json.dumps(tasks.task_family_production({}, s3=self.s3)["outputs"]["families"]))

    def build_release(self, run_id, by, fault):
        """What host/release.py prepare_image does: the checked files become a serving image."""
        self.calls.append(("build_release", by))
        prepared = release.prepared(self.s3, run_id)
        ref = image("a" if self.cluster.images == {} else "b")
        self.cluster.images[ref] = {"kind": self.image_kind, "model_bytes": base64.b64decode(prepared["model_b64"]),
                                    "git_commit": COMMIT, "schema": json.loads(base64.b64decode(prepared["schema_b64"]))}
        return {"deployment_id": "deploy-20261108T120000Z-0a0b0c", "image": {"ref": ref, "git_commit": COMMIT, "fault": fault},
                "phases": []}

    def _container(self, fn, identity, inputs):
        inputs = json.loads(json.dumps(inputs))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = {"status": "completed", "result": json.loads(json.dumps(fn(inputs, ctx=self.ctx(identity)),
                                                                                  allow_nan=False)), "error": None}
        except Exception as e:  # noqa: BLE001 - a failed container
            result = {"status": "failed", "result": None, "error": f"{type(e).__name__}: {e}"}
        return result

    def advance(self, identity, inputs):
        self.calls.append(("advance", identity))
        return self._container(tasks.task_advance, identity, inputs)

    def check_decision(self, identity, inputs):
        self.calls.append(("check_decision", identity))
        return self._container(tasks.task_check_decision, identity, inputs)

    def chat(self, identity, inputs):
        self.calls.append(("chat", identity))
        return self._container(tasks.task_chat, identity, inputs)

    def status(self):
        return json.loads(json.dumps(flow.status(self.ctx("status"))))

    def store_audit(self, records):
        return audit.store(json.loads(json.dumps(records)), self.s3, self.mlflow)


@pytest.fixture(scope="module")
def mlflow_client(tmp_path_factory):
    from mlflow import MlflowClient

    root = tmp_path_factory.mktemp("mlflow")
    client = MlflowClient(tracking_uri=f"sqlite:///{root}/mlflow.db")
    for name in (steps.TRAIN_EXPERIMENT, audit.EXPERIMENT):   # created by mlflow-init in the real stack
        client.create_experiment(name, artifact_location=(root / name).as_uri())
    return client


@pytest.fixture
def setup(tmp_path, mlflow_client):
    runner = InProcess(tmp_path, mlflow_client)
    runs = tmp_path / "runs"
    return runner, runs, tmp_path


def request(runs, tmp_path, run_id, data: bytes, is_test: bool = True) -> RunDir:
    """What host/runs.py request_start files (without building images)."""
    import hashlib

    csv = tmp_path / f"{run_id}.csv"
    csv.write_bytes(data)
    run = RunDir(runs, run_id)
    run.write("start.json", {"run_id": run_id, "csv": str(csv), "name": "churn.csv",
                             "sha256": hashlib.sha256(data).hexdigest(),
                             "trigger": {"by": "Tester", "via": "manual", "code": {"git_commit": COMMIT},
                                         "is_test": is_test},
                             "requested_at": "now"})
    return run


def drain(watcher) -> None:
    while watcher.tick():
        pass


def decide_as(run, runner, option, params, by="Amine Ammor"):
    return decide(run, option, json.dumps(params), by, None, runner)


def run_script(watcher, run, runner, script=SCRIPT):
    for step, option, params in script:
        drain(watcher)
        view = run.read("view.json")
        assert view["status"] == "waiting_decision" and view["step"] == step, (step, view["status"])
        assert decide_as(run, runner, option, params)["status"] == "valid", step
    drain(watcher)


# --- the full run --------------------------------------------------------------------------------

def test_a_full_run_driven_by_scripted_decisions(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner)

    view = run.read("view.json")
    assert view["status"] == "finished" and view["outcome"]["step"] == "promote"
    records = view["audit"]
    assert [r["step"] for r in records] == list(flow.ORDER) and [r["seq"] for r in records] == list(range(1, 10))
    for record, (step, option, _) in zip(records, SCRIPT):
        audit.validate(record)
        assert record["decision"]["option"] == option and record["decision"]["by"] == "Amine Ammor"
        assert record["followed_agent"] == "no_recommendation" and record["recommendation"]["source"] == "fail_safe"
        assert record["is_test"] is True                                     # the trigger says test
        assert record["recommendation"]["ranked"] == [] and record["result"]["status"] == "completed"
        last = [o["option"] for o in record["options"]][-1]
        assert last == ("reject_promotion" if step == "promote" else "stop_run")   # no plain stop with a canary up
    # the fail-safe shows the step's whole catalog: every model of the task, unranked
    assert [o["option"] for o in records[3]["options"]] == ["logistic_regression", "random_forest",
                                                            "hist_gradient_boosting", "stop_run"]
    # the cleaning facts list the columns with missing values by kind, with the strategies allowed
    cleaning = records[1]["profile"]["facts"]
    assert {k: [c["name"] for c in v] for k, v in cleaning["missing_by_kind"].items()} == {
        "numeric": ["age"], "categorical": ["city"]}
    assert cleaning["impute_strategies_by_kind"] == {"numeric": ["mean", "median", "most_frequent", "constant"],
                                                     "categorical": ["most_frequent", "constant"]}
    # the split facts list the exact rows of each test share; the chosen share's match what ran
    shares = {s["test_size"]: s for s in records[2]["profile"]["facts"]["rows_by_test_size"]}
    assert sorted(shares) == [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    ran = records[2]["result"]["summary"]
    assert (shares[0.25]["train_rows"], shares[0.25]["test_rows"]) == (ran["train_rows"], ran["test_rows"])
    assert sum(shares[0.25]["test_class_counts"].values()) == ran["test_rows"]

    # each container ran only its own identity's steps, and stopped where another identity takes over
    assert [c for c in runner.calls if c[0] == "advance"] == [
        ("advance", "data"),       # start: ingest PROFILE..DECIDE
        ("advance", "data"),       # ingest decision; cleaning up to its DECIDE
        ("advance", "data"),       # cleaning decision; split up to its DECIDE
        ("advance", "data"),       # split decision; stops before model (training identity)
        ("advance", "training"),   # model up to its DECIDE
        ("advance", "training"),   # model decision; train up to its DECIDE
        ("advance", "training"),   # train decision; stops before the gate (qa)
        ("advance", "qa"), ("advance", "qa"),
        ("advance", "registry"), ("advance", "registry"),
        ("advance", "release"),    # release up to its DECIDE (after the host built the image)
        ("advance", "release"),    # release decision: the canary; promote up to its DECIDE
        ("advance", "release"),    # promote decision; a test run ends here, nothing goes in the registry
    ]
    assert {c[1] for c in runner.calls if c[0] == "check_decision"} == {"data", "training", "qa", "registry",
                                                                         "release"}

    # audit records: write-once in reports/runs/<run>/audit/, and in MLflow
    keys = runner.s3.keys("reports")
    assert [k for k in keys if "/audit/" in k] == [f"runs/{RUN_A}/audit/{r['seq']:02d}-{r['step']}.json"
                                                    for r in records]
    assert run.read("audit_stored.json") == list(range(1, 10))
    audit_run = runner.mlflow.search_runs([runner.mlflow.get_experiment_by_name(audit.EXPERIMENT).experiment_id],
                                          filter_string=f"tags.run_id = '{RUN_A}'")[0]
    assert len(runner.mlflow.list_artifacts(audit_run.info.run_id, "audit")) == 9
    assert audit_run.info.status == "FINISHED"     # closed by the promote record

    # what the run produced: cleaned and split data, a scored model, a registered candidate
    results = {r["step"]: r["result"]["summary"] for r in records}
    removed = results["cleaning"]["row_operations"]
    assert removed[0]["removed_by_reason"] == {"duplicate": 4} and removed[1]["removed_by_reason"] == {"missing": 2}
    assert results["cleaning"]["id_columns_dropped"] == ["customer_id"]
    assert results["split"]["stratified"] is True
    metrics = results["train"]["metrics"]
    assert metrics["roc_auc"] > 0.8 and results["train"]["baseline"]["roc_auc"] == 0.5
    assert results["train"]["gap"] is not None
    assert set(results["train"]["groups"]) == {"A", "B"} and results["train"]["groups"]["A"]["rows"] > 0
    matrix = results["train"]["confusion"]                      # rows: true class, columns: predicted
    assert matrix["labels"] == ["no", "yes"] and sum(map(sum, matrix["matrix"])) == results["split"]["test_rows"]
    metadata, _ = json.loads(runner.s3.get_object(Bucket="models", Key=f"candidates/{RUN_A}/metadata.json")["Body"]
                             .read()), None
    model = load_model(runner.s3.get_object(Bucket="models", Key=f"candidates/{RUN_A}/model.skops")["Body"].read())
    assert metadata["schema"]["features"] == ["age", "income", "plan_code", "city", "group"]
    raw = pd.read_csv(tmp_path / f"{RUN_A}.csv", dtype=str).head(5)
    assert model.predict_proba(raw.drop(columns="churn")).shape == (5, 2)   # raw rows, same transforms
    # the gate result and the person's decision at the gate, next to the candidate
    gate_decision = json.loads(runner.s3.get_object(Bucket="models", Key=f"candidates/{RUN_A}/gate_decision.json")
                               ["Body"].read())
    gate_record = next(r for r in records if r["step"] == "gate")
    assert gate_decision["status"] == "awaiting_approval" and gate_decision["gate"]["passed"] is True
    assert gate_decision["decision"]["decision_id"] == gate_record["decision"]["decision_id"]
    assert gate_decision["decision"]["option"] == "approve_registration"
    assert gate_decision["metrics"]["primary_metric"] == "roc_auc" and gate_decision["metrics"]["model"] == metrics
    assert gate_decision["is_test"] == metadata["is_test"]


def test_the_saved_state_holds_references_only(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner)
    with flow.opened(runner.ctx("status"), exclusive=False) as (graph, _):
        values = graph.get_state({"configurable": {"thread_id": RUN_A}}).values
    text = json.dumps(values, allow_nan=False)   # plain JSON: no table, no bytes, no model
    assert "data_b64" not in text and len(text) < 120_000
    for name in ("dataset", "clean", "train", "test", "profile_ref"):
        assert len(values[name]["sha256"]) == 64 and values[name]["key"]
    assert set(values["candidate"]) == {"model", "metadata", "gate_decision", "prediction_sha256"}
    assert len(values["training"]["model_sha256"]) == 64


# --- stopping the watcher --------------------------------------------------------------------------

def test_the_watcher_stopped_after_a_container_resumes_correctly(setup):
    """Killed after a container finished and before the host did its bookkeeping: the new
    watcher reads the truth from the checkpoint, files the decision as applied, stores the
    audit records once, and goes on."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())

    class DiesAfterThirdAdvance:
        def __init__(self, inner):
            self.inner, self.advances = inner, 0

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def advance(self, identity, inputs):
            result = self.inner.advance(identity, inputs)
            self.advances += 1
            if self.advances == 3:          # the cleaning decision was applied, then the host died
                raise KeyboardInterrupt
            return result

    first = Watcher(DiesAfterThirdAdvance(runner), runs, log=lambda *_: None)
    first.resync()
    with pytest.raises(KeyboardInterrupt):
        run_script(first, run, runner)
    stale = run.read("view.json")
    assert stale["step"] == "cleaning" and run.read("decision.json")   # what the dead watcher last knew

    second = Watcher(runner, runs, log=lambda *_: None)
    second.resync()                                                    # the restart
    view = run.read("view.json")
    assert view["status"] == "waiting_decision" and view["step"] == "split"
    assert run.read("decision.json") is None
    assert sorted(p.name for p in (run.path / "decisions").iterdir()) == ["001-ingest-applied.json",
                                                                         "002-cleaning-applied.json"]
    run_script(second, run, runner, SCRIPT[2:])
    assert run.read("view.json")["status"] == "finished"
    keys = [k for k in runner.s3.keys("reports") if "/audit/" in k]
    assert len(keys) == 9 and all(len(runner.s3.versions[("reports", k)]) == 1 for k in keys)   # each stored once


def test_the_watcher_stopped_while_a_container_works_resumes_correctly(setup, monkeypatch):
    """Ctrl+C on the watcher stops the container in the middle of training: the checkpoint
    keeps the last finished node (the decision is taken), and after the restart the
    training container re-runs the interrupted node."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    real = steps.Train.execute
    calls = []

    def interrupted_once(self, state, option, params, ctx):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt   # the container is stopped mid-node
        return real(self, state, option, params, ctx)

    monkeypatch.setattr(steps.Train, "execute", interrupted_once)
    first = Watcher(runner, runs, log=lambda *_: None)
    first.resync()
    with pytest.raises(KeyboardInterrupt):
        run_script(first, run, runner)

    second = Watcher(runner, runs, log=lambda *_: None)
    second.resync()
    view = run.read("view.json")
    assert view["status"] == "ready" and view["node"] == "train_execute" and view["identity"] == "training"
    assert run.read("decision.json")["step"] == "train"     # taken by the run; its record comes next
    run_script(second, run, runner, SCRIPT[5:])
    view = run.read("view.json")
    assert view["status"] == "finished" and len(calls) == 2
    assert [r["step"] for r in view["audit"]] == list(flow.ORDER)
    assert (run.path / "decisions" / "005-train-applied.json").exists()


# --- refused decisions -------------------------------------------------------------------------------

def test_columns_left_out_at_ingest_are_dropped_before_the_plan(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    plan = {**PLAN, "transforms": [t for t in PLAN["transforms"] if t["tool"] != "drop_columns"]}
    script = [("ingest", "choose_target", {"target": "churn", "drop": ["signup", "source"]}),
              ("cleaning", "cleaning_plan", plan)]
    run_script(watcher, run, runner, script)
    records = run.read("view.json")["audit"]
    assert records[0]["result"]["summary"]["dropped"] == ["signup", "source"]
    assert records[1]["profile"]["facts"]["dropped_at_ingest"] == ["signup", "source"]
    assert records[1]["result"]["status"] == "completed" and records[1]["result"]["summary"]["features"] == 5


def test_an_invalid_decision_is_refused_and_the_run_stays_paused(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    paused = run.read("view.json")
    assert paused["status"] == "waiting_decision" and paused["step"] == "ingest"

    # 1. through the decide command: checked in the data container, not filed
    refused = decide_as(run, runner, "choose_target", {"target": "nope"})
    assert refused["status"] == "rejected" and "no column named 'nope'" in refused["errors"][0]
    assert run.read("decision.json") is None
    refused = decide_as(run, runner, "choose_target", {"target": "churn", "task_type": "regression"})
    assert "task type 'regression' is not possible here" in refused["errors"][0]
    refused = decide_as(run, runner, "choose_target", {"target": "churn", "drop": ["signup", "nope", "churn", "signup"]})
    assert refused["errors"] == ["drop: no column named ['nope']", "drop: the target cannot be left out",
                                 "drop: a column is listed twice"]

    # 2. written by hand, bypassing decide: refused by the container before the run sees it
    run.write("decision.json", {"decision_id": paused["pending"]["decision_id"], "option": "delete_everything",
                                "params": {}, "by": "Someone", "at": "now", "note": None})
    drain(watcher)
    assert run.read("decision.json") is None
    assert "unsupported request: 'delete_everything'" in run.read("rejected.json")[-1]["errors"][0]
    assert run.read("rejected.json")[-1]["followed_agent"] == "custom"           # maps to no catalog option
    run.write("decision.json", {"decision_id": "an-old-pause", "option": "choose_target",
                                "params": {"target": "churn"}, "by": "Someone", "at": "now", "note": None})
    drain(watcher)
    assert "the run waits for" in run.read("rejected.json")[-1]["errors"][0]

    # the run is paused exactly where it was: same pause, nothing executed, nothing recorded
    truth = runner.status()[RUN_A]
    assert truth["status"] == "waiting_decision" and truth["step"] == "ingest"
    assert truth["pending"]["decision_id"] == paused["pending"]["decision_id"] and truth["audit"] == []
    assert sorted(p.name for p in (run.path / "decisions").iterdir()) == ["001-ingest-rejected.json",
                                                                         "002-ingest-rejected.json"]

    # a valid decision now goes through; the refusals are in its audit record, and the graph
    # received only the valid decision (a refused one never reaches it)
    assert decide_as(run, runner, "choose_target", {"target": "churn"})["status"] == "valid"
    drain(watcher)
    record = run.read("view.json")["audit"][0]
    assert record["decision"]["params"]["target"] == "churn" and record["decision"]["option"] == "choose_target"
    assert len(record["rejected"]) == 5
    assert run.read("rejected.json") is None


def test_a_plan_that_does_not_fit_the_data_is_refused(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:1])
    no_encoding = {"row_operations": PLAN["row_operations"], "transforms": PLAN["transforms"][:3]}
    errors = decide_as(run, runner, "cleaning_plan", no_encoding)["errors"]
    assert any("city (categorical) must be encoded or dropped" in e for e in errors)
    errors = decide_as(run, runner, "cleaning_plan", {"transforms": PLAN["transforms"]})["errors"]
    assert errors == ["the target has 2 missing values: add drop_missing_target"]
    assert run.read("view.json")["step"] == "cleaning"


def test_a_container_refuses_another_identitys_step(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    pending = run.read("view.json")["pending"]["decision_id"]
    decision = {"decision_id": pending, "option": "choose_target", "params": {"target": "churn"}, "by": "X"}
    result = runner.advance("training", {"run_id": RUN_A, "decision": decision})
    assert result["status"] == "failed" and "runs with the data identity, not training" in result["error"]
    result = runner.advance("release", start_inputs(run.read("start.json")) | {"run_id": RUN_B})
    assert result["status"] == "failed" and "a run starts with the data identity" in result["error"]
    assert runner.advance("qa", {"run_id": RUN_A})["result"]["outputs"]["step"] == "ingest"   # nothing run
    assert runner.status()[RUN_A]["audit"] == []


def test_a_container_that_outlived_a_stopped_watcher(setup):
    """Seen live: the watcher was stopped, its container went on and applied the decision;
    the restarted watcher read the folder before that container took the file's lock, so
    it sends the same decision again. The second container changes nothing, and the watcher
    catches up instead of counting a refusal."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    decide_as(run, runner, "choose_target", {"target": "churn"})
    orphan = runner.advance("data", {"run_id": RUN_A, "decision": run.read("decision.json")})   # unseen by the host
    assert orphan["result"]["outputs"]["step"] == "cleaning"
    assert run.read("view.json")["step"] == "ingest"           # the folder still says ingest
    drain(watcher)                                              # sends the ingest decision again
    view = run.read("view.json")
    assert view["status"] == "waiting_decision" and view["step"] == "cleaning"
    assert run.read("rejected.json") is None and run.read("decision.json") is None
    assert sorted(p.name for p in (run.path / "decisions").iterdir()) == ["001-ingest-applied.json"]
    assert [r["step"] for r in runner.status()[RUN_A]["audit"]] == ["ingest"] and run.read("audit_stored.json") == [1]


# --- several runs, stopping, failures --------------------------------------------------------------

def test_several_paused_runs_live_side_by_side(setup):
    runner, runs, tmp_path = setup
    first = request(runs, tmp_path, RUN_A, churn_csv())
    second = request(runs, tmp_path, RUN_B, churn_csv(seed=1))
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    truth = runner.status()
    assert {run_id: v["step"] for run_id, v in truth.items()} == {RUN_A: "ingest", RUN_B: "ingest"}
    decide_as(second, runner, "choose_target", {"target": "churn"})
    drain(watcher)
    truth = runner.status()
    assert truth[RUN_A]["step"] == "ingest" and truth[RUN_B]["step"] == "cleaning"
    assert first.read("view.json")["pending"]["decision_id"] == truth[RUN_A]["pending"]["decision_id"]


def test_stop_run_ends_the_run_at_that_step(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:1])
    assert decide_as(run, runner, "stop_run", {"reason": "wrong file"})["status"] == "valid"
    drain(watcher)
    view = run.read("view.json")
    assert view["status"] == "stopped" and view["outcome"]["step"] == "cleaning"
    assert view["outcome"]["reason"] == "wrong file" and [r["step"] for r in view["audit"]] == ["ingest", "cleaning"]
    assert view["audit"][1]["result"]["status"] == "stopped"
    assert "runs/" not in " ".join(runner.s3.keys("processed-data")).replace(f"profiles/{RUN_A}", "")


def test_a_trailing_comma_file_reaches_the_ingest_pause_with_the_warning(setup):
    runner, runs, tmp_path = setup
    lines = churn_csv().splitlines()
    run = request(runs, tmp_path, RUN_A, b"\n".join(line + b"," for line in lines) + b"\n")
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    view = run.read("view.json")
    assert view["status"] == "waiting_decision" and view["step"] == "ingest"
    facts = view["pending"]["payload"]["facts"]
    position = lines[0].count(b",") + 2
    assert f"empty unnamed column {position} removed, likely trailing delimiter" in [i["message"] for i in facts["issues"]]
    assert not [c for c in facts["columns"] if c["name"].startswith("unnamed")]


def test_a_failed_container_stops_the_run_until_retry(setup, monkeypatch):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    real = steps.Split.execute
    monkeypatch.setattr(steps.Split, "execute", lambda *a: (_ for _ in ()).throw(OSError("storage unreachable")))
    run_script(watcher, run, runner, SCRIPT[:3])
    assert "storage unreachable" in run.read("failed.json")["error"]
    assert watcher.tick() is False                      # the watcher leaves a failed run alone
    monkeypatch.setattr(steps.Split, "execute", real)
    run.remove("failed.json")                           # python -m host.runs retry
    drain(watcher)
    assert run.read("view.json")["status"] == "waiting_decision" and run.read("view.json")["step"] == "model"


def test_the_gate_offers_registration_only_when_it_passed():
    assert flow.options_for("gate", {"current": {"facts": {"passed": False}}}) == ["stop_run"]
    assert flow.options_for("gate", {"current": {"facts": {"passed": True}}}) == ["approve_registration", "stop_run"]


def test_a_failed_gate_rule_ends_the_run_at_the_gate(setup, monkeypatch):
    """The gate is a hard floor: with min_rows above the data, registration is not offered."""
    from pipeline import gate

    runner, runs, tmp_path = setup
    strict = tmp_path / "gate.yaml"
    config = gate.load_gate()["config"]
    config["rules"]["min_rows"]["value"] = 10_000
    strict.write_text(__import__("yaml").safe_dump(config))
    monkeypatch.setattr(steps, "load_gate", lambda: gate.load_gate(strict))
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:5])
    view = run.read("view.json")
    assert view["step"] == "gate" and [o["option"] for o in view["pending"]["payload"]["options"]] == ["stop_run"]
    facts = view["pending"]["payload"]["facts"]
    assert facts["passed"] is False
    passed = {r["rule"]: r["passed"] for r in facts["rules"]}
    assert list(passed) == list(gate.RULES) and passed["min_rows"] is False and passed["beats_baseline"] is True
    assert passed["no_worse_than_production"] is None and passed["target_drift"] is None   # a test run: no family pointer
    refused = decide_as(run, runner, "approve_registration", {})
    assert "unsupported request: 'approve_registration'" in refused["errors"][0]


def test_a_regression_dataset_goes_through_the_same_graph(setup):
    runner, runs, tmp_path = setup
    rng = np.random.default_rng(3)
    n = 240
    rooms = rng.integers(1, 6, n)
    frame = pd.DataFrame({"rooms": rooms.astype(str), "area": [f"{v:.1f}" for v in rng.normal(80, 20, n)],
                          "district": rng.choice(["north", "south"], n)})
    frame["price"] = [f"{v:.1f}" for v in 1000 * rooms + 20 * frame["area"].astype(float) + rng.normal(0, 200, n)]
    frame.loc[3, "price"] = "unknown"
    run = request(runs, tmp_path, RUN_A, frame.to_csv(index=False).encode())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    assert decide_as(run, runner, "choose_target", {"target": "price"})["status"] == "valid"
    drain(watcher)
    assert run.read("view.json")["audit"][0]["result"]["summary"]["task_type"] == "regression"
    script = [("cleaning", "cleaning_plan", {
                  "row_operations": [{"tool": "drop_missing_target", "params": {"target": "price"}}],
                  "transforms": [{"tool": "encode", "params": {"columns": ["district"], "method": "onehot"}}]}),
              ("split", "split", {}), ("model", "hist_gradient_boosting_regressor", {}),
              ("train", "train_and_evaluate", {}), ("gate", "approve_registration", {}),
              ("registry", "register_candidate", {}), ("release", "deploy_canary", {}),
              ("promote", "promote_model", {})]
    run_script(watcher, run, runner, script)
    view = run.read("view.json")
    assert view["status"] == "finished"
    summary = {r["step"]: r["result"]["summary"] for r in view["audit"]}
    assert summary["cleaning"]["row_operations"][0]["removed_by_reason"] == {"missing": 0, "not_a_number": 1}
    assert summary["train"]["metrics"]["r2"] > 0.8 and summary["split"]["stratified"] is False
    # Blanking a tenth of rooms (which sets the price) more than doubles the RMSE, but the model still
    # beats the baseline by the margin: the robustness rule as redefined after the Block P live tests.
    stored = json.loads(runner.s3.get_object(Bucket="reports", Key=f"qa/{RUN_A}/gate.json")["Body"].read())["gate"]
    robust = next(r for r in stored["rules"] if r["rule"] == "robustness")
    measured = stored["facts"]["robustness"]
    assert robust["passed"] is True and measured["missing"]["drop"] > 1.0 and robust["value"] <= robust["limit"]


# --- Block N: the canary and the promotion ---------------------------------------------------------

UNTIL_RELEASE = SCRIPT[:7]


def paused_at_promote(setup, kind="good", is_test=True):
    runner, runs, tmp_path = setup
    runner.image_kind = kind
    run = request(runs, tmp_path, RUN_A, churn_csv(), is_test=is_test)
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:8])
    return runner, run, watcher


def registry_files(runner) -> list[str]:
    return [k for k in runner.s3.keys("models") if k.endswith("approval.json") or k.startswith("production")]


def test_the_release_step_shows_the_image_and_touches_nothing_before_the_decision(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)
    view = run.read("view.json")
    assert view["step"] == "release" and view["status"] == "waiting_decision"
    assert view["pending"]["payload"]["facts"]["image"] == image("a")
    assert ("build_release", "Tester") in runner.calls and runner.cluster.calls == []
    assert [o["option"] for o in view["pending"]["payload"]["options"]] == ["deploy_canary", "stop_run"]


def test_the_release_step_says_a_new_endpoint_for_a_first_model(setup):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)
    payload = run.read("view.json")["pending"]["payload"]
    assert payload["facts"]["question"] == "New endpoint for family churn (localhost:8080). Deploy it and check it?"
    assert "New endpoint for family churn (localhost:8080)." in payload["summary"]
    assert "no canary beside anything" in payload["summary"]


def test_the_promote_step_says_what_is_being_promoted(setup):
    _, run, _ = paused_at_promote(setup)
    payload = run.read("view.json")["pending"]["payload"]
    assert payload["facts"]["question"].startswith("New endpoint for family churn (localhost:8080). Every check passed")
    assert "running alone on its endpoint" in payload["summary"]


def test_the_person_sees_the_checks_and_cannot_stop_with_a_canary_up(setup):
    runner, run, _ = paused_at_promote(setup)
    view = run.read("view.json")
    assert view["step"] == "promote" and view["status"] == "waiting_decision"
    payload = view["pending"]["payload"]
    assert [o["option"] for o in payload["options"]] == ["promote_model", "reject_promotion"]
    assert payload["facts"]["checks_passed"] == 4 and payload["facts"]["checks_failed"] == 0
    assert "every check" in payload["summary"]
    assert runner.cluster.calls == [("apply", release.ENDPOINTS[0].canary, 1, image("a"))]   # the canary, nothing else
    assert decide_as(run, runner, "stop_run", {"reason": "no"})["status"] != "valid"


def test_a_failed_canary_is_rolled_back_recorded_and_ends_the_run(setup):
    runner, run, _ = paused_at_promote(setup, kind="wrong_scores")
    view = run.read("view.json")
    assert view["status"] == "stopped" and view["outcome"]["step"] == "release"
    assert view["outcome"]["reason"].startswith("rolled_back") and view["outcome"]["by"] == "the canary checks"
    last = view["audit"][-1]
    assert last["step"] == "release" and last["result"]["status"] == "stopped"
    assert last["result"]["summary"]["canary"] == "rolled_back"
    assert runner.cluster.calls[-1] == ("scale", release.ENDPOINTS[0].canary, 0)
    [key] = [k for k in runner.s3.keys("reports") if k.startswith("deployments/")]
    report = json.loads(runner.s3.get_object(Bucket="reports", Key=key)["Body"].read())
    assert report["outcome"]["status"] == "rolled_back" and report["decision"]["decided_by"] == "fixed_rules"
    assert registry_files(runner) == []


def test_a_promotion_is_written_to_the_registry_by_the_registry_identity(setup):
    runner, run, watcher = paused_at_promote(setup, is_test=False)
    assert decide_as(run, runner, "promote_model", {})["status"] == "valid"
    drain(watcher)
    view = run.read("view.json")
    assert view["status"] == "finished" and view["outcome"]["reason"].startswith("promoted")
    assert runner.calls[-3:][0] != ("advance", "registry") and ("advance", "registry") == [
        c for c in runner.calls if c[0] == "advance"][-1]
    assert registry.status(runner.s3, RUN_A) == "approved"
    approval = registry.read_approval(runner.s3, RUN_A)
    assert approval["approver"] == "Amine Ammor" and approval["decision"] == "approve"
    assert registry.get_family_production(runner.s3, "churn")["run_id"] == RUN_A
    assert registry.get_production(runner.s3) is None   # the pointer from before families is not touched
    assert ("apply", release.ENDPOINTS[0].stable, release.STABLE_REPLICAS, image("a")) in runner.cluster.calls
    report_key = next(k for k in runner.s3.keys("reports") if k.startswith("deployments/"))
    report = json.loads(runner.s3.get_object(Bucket="reports", Key=report_key)["Body"].read())
    assert report["outcome"]["status"] == "promoted" and report["decision"]["decided_by"] == "person:Amine Ammor"


def test_a_refused_promotion_removes_the_canary_and_records_the_reason(setup):
    runner, run, watcher = paused_at_promote(setup, is_test=False)
    assert decide_as(run, runner, "reject_promotion", {"reason": "the demo is on Friday"})["status"] == "valid"
    drain(watcher)
    view = run.read("view.json")
    assert view["status"] == "stopped" and view["outcome"]["reason"].startswith("rolled_back: the demo is on Friday")
    assert view["audit"][-1]["result"]["status"] == "completed"   # the step did what the person asked
    assert runner.cluster.calls[-1] == ("scale", release.ENDPOINTS[0].canary, 0)
    assert registry.status(runner.s3, RUN_A) == "rejected" and registry.family_pointers(runner.s3) == []


def test_refusing_needs_a_reason(setup):
    runner, run, _ = paused_at_promote(setup)
    assert decide_as(run, runner, "reject_promotion", {})["status"] != "valid"


@pytest.mark.parametrize("option, params, status", [("promote_model", {}, "finished"),
                                                    ("reject_promotion", {"reason": "only a test"}, "stopped")])
def test_a_test_run_never_writes_the_registrys_approval_or_production(setup, option, params, status):
    runner, run, watcher = paused_at_promote(setup)
    assert decide_as(run, runner, option, params)["status"] == "valid"
    drain(watcher)
    assert run.read("view.json")["status"] == status
    assert registry_files(runner) == [] and registry.get_production(runner.s3) is None
    assert ("advance", "registry") == [c for c in runner.calls if c[0] == "advance"][-4]   # the registry step only


def test_the_production_node_may_be_repeated_after_a_crash(setup):
    runner, run, watcher = paused_at_promote(setup, is_test=False)
    assert decide_as(run, runner, "promote_model", {})["status"] == "valid"
    drain(watcher)
    state = {"run_id": RUN_A, "promotion": {"decision": "approve", "by": "Amine Ammor", "reason": "r", "family": "churn"}}
    updates = flow._production(runner.ctx("registry"))(state)   # the write happened, the checkpoint did not
    assert updates["promotion"]["written_at"]


def test_the_production_node_runs_only_with_the_registry_identity(setup):
    runner, _, _ = paused_at_promote(setup, is_test=False)
    state = {"run_id": RUN_A, "promotion": {"decision": "approve", "by": "A", "reason": "r"}}
    with pytest.raises(flow.FlowError, match="registry identity"):
        flow._production(runner.ctx("release"))(state)


def test_a_failed_image_build_stops_the_run_and_says_why(setup):
    from host.containers import PipelineError

    runner, runs, tmp_path = setup

    def broken(run_id, by, fault):
        raise PipelineError("image build or push failed: no space left")

    runner.build_release = broken
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)
    failed = run.read("failed.json")
    assert failed["step"] == "release" and "no space left" in failed["error"]
    assert runner.cluster.calls == []


def test_the_smoke_sample_is_stored_with_the_candidate_and_matches_the_model(setup):
    runner, run, _ = paused_at_promote(setup)
    metadata = json.loads(runner.s3.get_object(Bucket="models", Key=f"candidates/{RUN_A}/metadata.json")["Body"].read())
    assert metadata["smoke"]["key"] == f"candidates/{RUN_A}/smoke.json"
    assert metadata["git_commit"] == COMMIT
    schema = metadata["schema"]
    assert set(schema["features"]) == {"age", "income", "city", "plan_code", "group"}
    assert set(schema["nullable"]) == {"age", "city", "plan_code", "group"}   # imputed or encoded, not income
    assert schema["categories"]["city"] == ["Fes", "Rabat", "Tanger"]
    sample = release.load_smoke(runner.s3, RUN_A)
    assert len(sample["records"]) == 6 and {a["class"] for a in sample["expected"]} <= {"no", "yes"}


def test_the_prediction_fingerprint_is_recorded_with_the_candidate_and_shown_by_the_file_hash(setup):
    # skops writes other bytes at every save of the same model; the outputs on the smoke sample do not change.
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)
    metadata = json.loads(runner.s3.get_object(Bucket="models", Key=f"candidates/{RUN_A}/metadata.json")["Body"].read())
    fingerprint = prediction_fingerprint(release.load_smoke(runner.s3, RUN_A)["expected"])
    assert metadata["prediction_sha256"] == fingerprint
    experiment = runner.mlflow.get_experiment_by_name(steps.TRAIN_EXPERIMENT).experiment_id
    trained = runner.mlflow.search_runs([experiment], filter_string=f"tags.run_id = '{RUN_A}'")[0]
    assert trained.data.tags["prediction_sha256"] == fingerprint
    payload = run.read("view.json")["pending"]["payload"]                    # the release step
    assert payload["facts"]["prediction_sha256"] == fingerprint
    assert f"(model {metadata['model']['sha256'][:12]}, predictions {fingerprint[:12]})" in payload["summary"]



# --- the model step: what the family's production model accepts empty ------------------------------

def paused_at_model(runner, runs, tmp_path, run_id):
    run = request(runs, tmp_path, run_id, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:3])
    drain(watcher)
    return run.read("view.json")["pending"]["payload"]


def test_the_model_step_says_when_no_family_in_production_has_these_fields(setup):
    runner, runs, tmp_path = setup
    payload = paused_at_model(runner, runs, tmp_path, RUN_A)
    assert payload["step"] == "model" and payload["facts"]["production_family"] is None
    assert "No family in production has this target and these fields" in payload["summary"]
    # the registry identity looked the pointers up, just before the training container computed the facts
    assert runner.calls.index(("family_production", "registry")) == runner.calls.index(("advance", "training")) - 1


def production_pointer(runner, run_id, family="churn", accepts_empty=None):
    """A family's production pointer as record_approval writes it, for a candidate already registered."""
    metadata = json.loads(runner.s3.get_object(Bucket="models", Key=f"candidates/{run_id}/metadata.json")["Body"].read())
    identity = metadata["family"] | ({"accepts_empty": accepts_empty} if accepts_empty is not None else {})
    pointer = {"run_id": run_id, "model": metadata["model"], "dataset": metadata["dataset"], "git_commit": COMMIT,
               "approved_by": "Owner", "approved_at": "2026-11-10T12:00:00Z", "reason": "test",
               "previous_run_id": None, "family": family, "identity": identity}
    put_json(runner.s3, "models", registry.family_key(family), pointer)
    return identity


@pytest.mark.parametrize("accepts, refused_by_logistic", [(None, []), (["age", "city", "group", "income", "plan_code"], ["income"])])
def test_the_model_step_says_which_fields_the_production_model_accepts_empty(setup, accepts, refused_by_logistic):
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)                      # RUN_A registered: a candidate with a family
    identity = production_pointer(runner, RUN_A, accepts_empty=accepts)  # ...in production (a random forest, when income is in)
    payload = paused_at_model(runner, runs, tmp_path, RUN_B)             # same file, same plan: the same family
    facts, summary = payload["facts"], payload["summary"]
    kept = sorted(identity["accepts_empty"])
    assert facts["production_family"] == "churn" and facts["production_model"] == RUN_A
    assert facts["production_accepts_empty"] == kept
    assert f"Family churn is in production with {RUN_A}" in summary
    assert f"it accepts empty values in {len(kept)} of the 5 fields: {', '.join(kept)}." in summary
    assert "cannot replace it: it starts a new family on its own endpoint." in summary
    if refused_by_logistic:   # logistic regression fills only what the plan imputes or encodes
        assert facts["new_family_if_chosen"] == {"logistic_regression": 1}
        assert "Here logistic_regression would refuse 1 of them (income): a new family." in summary
        assert "Here random_forest, hist_gradient_boosting accept all of them." in summary
    else:
        assert facts["new_family_if_chosen"] == {}
        assert "Here logistic_regression, random_forest, hist_gradient_boosting accept all of them." in summary


def test_the_gate_compares_with_the_familys_production_model_on_the_same_test_rows(setup):
    """Block P: the qa identity scores the family's production model on this run's test rows and
    measures the target drift against its training rows; the drift report is stored next to gate.json."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, UNTIL_RELEASE)                      # RUN_A registered
    production_pointer(runner, RUN_A)                                    # ...and in production
    second = request(runs, tmp_path, RUN_B, churn_csv(seed=1))           # other rows, same fields: the same family
    run_script(watcher, second, runner, SCRIPT[:5])
    view = second.read("view.json")
    assert view["step"] == "gate"
    facts = view["pending"]["payload"]["facts"]
    inner, rules = facts["facts"], {r["rule"]: r for r in facts["rules"]}
    production = inner["production"]
    assert production["run_id"] == RUN_A and production["family"] == "churn" and production["overlap_rows"] == 0
    assert set(production["metrics"]) == {"roc_auc", "f1_macro", "balanced_accuracy"}
    assert production["score"] == production["metrics"]["roc_auc"]
    assert rules["no_worse_than_production"]["passed"] is (inner["model_score"] >= production["score"] - 0.01)
    assert f"vs {production['score']} for the production model {RUN_A} (family churn)" in \
        rules["no_worse_than_production"]["detail"]
    compared = inner["versus_production"]
    assert compared["direction"] in ("better", "worse", "equal") and compared["production"] == production["score"]
    assert f"Candidate against production: {compared['sentence']}" in view["pending"]["payload"]["summary"]
    drift = inner["target_drift"]
    assert drift["reference_run"] == RUN_A and drift["method"] == "jensenshannon" and 0 <= drift["score"] < 1
    assert set(drift["current_shares"]) == {"no", "yes"} and rules["target_drift"]["value"] == drift["score"]
    assert rules["target_drift"]["passed"] is None and rules["target_drift"]["detail"].startswith("off in the gate file")
    assert drift["report"]["key"] == f"qa/{RUN_B}/target_drift.html" in runner.s3.keys("reports")
    robustness = inner["robustness"]
    assert robustness["metric"] == "roc_auc" and robustness["noise"]["columns"] == ["age", "income"]
    assert sorted(robustness["missing"]["columns"]) == ["age", "city", "group", "plan_code"]   # imputed or encoded
    assert ("advance", "qa") in runner.calls


def test_the_same_row_in_two_tables_has_the_same_key():
    a = pd.DataFrame({"x": [1, 2, 3], "y": ["u", "v", "w"], "z": [0, 0, 0]})
    b = pd.DataFrame({"y": ["v", "q"], "x": ["2", "3"]})                 # columns in another order, numbers as text
    assert steps._row_keys(a, ["x", "y"]).isin(set(steps._row_keys(b, ["x", "y"]))).tolist() == [False, True, False]


def test_the_model_step_works_without_the_lookup(setup):
    # A container started without the host's lookup (an older watcher) still computes the step's facts.
    runner, runs, tmp_path = setup
    runner.family_production = None
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.needs_families = lambda run: False
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:3])
    drain(watcher)
    payload = run.read("view.json")["pending"]["payload"]
    assert payload["step"] == "model" and "production_family" not in payload["facts"]
    assert "family" not in payload["summary"].lower()

def stored_start(runner, runs, name="churn.csv", **kwargs):
    """What the Pipeline workflow does: the file is already stored; only the request is filed."""
    import hashlib

    from host.runs import request_stored_start
    from pipeline.ingest import load_csv, store_raw

    data = churn_csv()
    _, info = load_csv(data, name)
    raw = store_raw(runner.s3, data, info)
    runner.find_dataset = lambda wanted: tasks.task_find_dataset({"dataset": wanted}, s3=runner.s3)["outputs"]
    assert raw["sha256"] == hashlib.sha256(data).hexdigest()
    return request_stored_start(name, "Amine Ammor", runs, runner=runner, build=False, **kwargs), raw


def test_a_run_starts_from_a_stored_dataset_as_the_workflow_asks(setup):
    runner, runs, _ = setup
    run_id, raw = stored_start(runner, runs, is_test=True)
    assert runner.calls == []                                # filing the request starts no container
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    run = RunDir(runs, run_id)
    view = run.read("view.json")
    assert view["status"] == "waiting_decision" and view["step"] == "ingest"
    assert run.read("start.json")["sha256"] == raw["sha256"]
    assert run.read("start.json")["trigger"]["by"] == "Amine Ammor" and run.read("start.json")["trigger"]["is_test"]


def test_a_stored_start_is_refused_when_the_dataset_is_not_found(setup):
    from host.containers import PipelineError
    from host.runs import request_stored_start

    runner, runs, _ = setup
    runner.find_dataset = lambda wanted: tasks.task_find_dataset({"dataset": wanted}, s3=runner.s3)["outputs"]
    with pytest.raises(PipelineError, match="no stored dataset named"):
        request_stored_start("nothing.csv", "Amine Ammor", runs, runner=runner, build=False)
    assert not runs.exists() or not list(runs.iterdir())


def test_a_stored_start_builds_the_images_before_looking_for_the_dataset(setup, monkeypatch):
    # The lookup runs in the data image: a stale image would not know the task.
    from host import runs as host_runs

    runner, runs, _ = setup
    order = []
    monkeypatch.setattr(host_runs, "build_images", lambda: order.append("build") or {"git_commit": COMMIT})

    class Lookup:
        def find_dataset(self, wanted):
            order.append("find")
            return {"status": "not_found", "reason": "none"}

    with pytest.raises(host_runs.containers.PipelineError):
        host_runs.request_stored_start("x.csv", "A", runs, runner=Lookup())
    assert order == ["build", "find"]


def test_a_fault_is_for_a_test_run_only(setup):
    from host.containers import PipelineError

    runner, runs, _ = setup
    with pytest.raises(PipelineError, match="test run only"):
        stored_start(runner, runs, fault="wrong_scores")


def test_a_test_run_with_a_fault_breaks_only_its_own_image(setup):
    runner, runs, _ = setup
    run_id, _ = stored_start(runner, runs, is_test=True, fault="wrong_scores")
    built = []
    real = runner.build_release
    runner.build_release = lambda run, by, fault: built.append((by, fault)) or real(run, by, fault)
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, RunDir(runs, run_id), runner, UNTIL_RELEASE)
    assert built == [("Amine Ammor", "wrong_scores")]


def test_the_watcher_announces_a_pause_with_its_page_a_failure_and_the_end(setup, monkeypatch):
    from host import containers, notify

    posted = []
    monkeypatch.setattr(containers, "announce", lambda content, enabled=True: posted.append(content))
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None, notify_enabled=True, mailbox=NoSyncMailbox())
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT)
    assert any(f"step ingest: {notify.APPROVAL_UI_URL}/?page=pause&run={RUN_A}" in p for p in posted)
    assert any(f"step promote: {notify.APPROVAL_UI_URL}/?page=pause&run={RUN_A}" in p for p in posted)
    assert "finished" in posted[-1]

    posted.clear()
    other = request(runs, tmp_path, RUN_B, b"not,a,table\n")
    other.write("failed.json", {})            # the first run does not matter here
    other.remove("failed.json")
    runner.advance = lambda identity, inputs: {"status": "failed", "result": None, "error": "boom"}
    drain(watcher)
    assert len(posted) == 1 and "FAILED at start: boom" in posted[0]


class NoSyncMailbox:
    def sync(self, wait_s):
        return False


@pytest.mark.parametrize("webhook, flag, posts", [("https://discord.invalid/x", [], True),
                                                  (None, [], False),
                                                  ("https://discord.invalid/x", ["--no-notify"], False)])
def test_discord_is_on_by_default_when_the_webhook_is_set(monkeypatch, tmp_path, webhook, flag, posts):
    from host import containers, notify, watcher as watcher_module

    seen = {}

    class FakeWatcher:
        def __init__(self, runner, notify_enabled, mailbox):
            seen["enabled"] = notify_enabled

        def run_forever(self, poll, once):
            pass

    monkeypatch.setattr(watcher_module, "Watcher", FakeWatcher)
    monkeypatch.setattr(watcher_module, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(watcher_module, "DockerRunner", lambda: None)
    monkeypatch.setattr(containers, "check_services", lambda: None)
    monkeypatch.setattr(notify, "webhook_url", lambda path: webhook)
    assert watcher_module.main(["--once", *flag]) == 0
    assert seen["enabled"] is posts


# --- Block L: the agents in the graph --------------------------------------------------------------

AGENT_PLAN = {"row_operations": [{"tool": "drop_duplicates", "params": {}},
                                 {"tool": "drop_missing_target", "params": {"target": "churn"}}],
              "transforms": [{"tool": "impute", "params": {"columns": ["age"], "strategy": "median"}},
                             {"tool": "scale", "params": {"columns": ["age", "income"], "method": "standard"}},
                             {"tool": "impute", "params": {"columns": ["city"], "strategy": "most_frequent"}},
                             {"tool": "encode", "params": {"columns": ["city", "plan_code", "group"],
                                                           "method": "onehot"}}]}
AGENT_SCRIPT = {
    "ingest": {"analysis": "churn is the outcome; plan_code looks like a code with 4 distinct values.", "options": [
        {"option": "choose_target", "params": {"target": "churn", "kinds": {"plan_code": "categorical"},
                                               "drop": ["signup", "source"], "sensitive": "group"},
         "reason": "plan_code is a code, signup and source carry nothing usable."},
        {"option": "choose_target", "params": {"target": "churn", "drop": ["signup", "source"]},
         "reason": "Keeps the inferred kinds."},
        {"option": "choose_target", "params": {"target": "nope"}, "reason": "An invented column."}]},
    "cleaning": {"analysis": "4 duplicate rows and 2 rows without a target.", "options": [
        {"option": "cleaning_plan", "params": AGENT_PLAN, "reason": "Median is robust."},
        {"option": "cleaning_plan", "params": {**AGENT_PLAN, "transforms": AGENT_PLAN["transforms"][2:]},
         "reason": "Fewer steps."}]},
    "split": {"analysis": "Enough rows for a fifth to be kept apart.", "options": [
        {"option": "split", "params": {"test_size": 0.2}, "reason": "The default."},
        {"option": "split", "params": {"test_size": 0.25}, "reason": "More test rows."}]},
    "model": {"analysis": "A balanced weight helps the smaller class.", "options": [
        {"option": "logistic_regression", "params": {"class_weight": "balanced"}, "reason": "Easy to explain."},
        {"option": "hist_gradient_boosting", "params": {}, "reason": "Often the most accurate."}]},
    ("model", "chat"): {"answer": "A random forest also handles non-linear effects.", "options": [
        {"option": "random_forest", "params": {"class_weight": "balanced"}, "reason": "Non-linear, robust."}]},
    "train": {"explanation": "The model is trained on the training rows and compared with a dummy baseline."},
    "gate": {"explanation": "The gate passed; the model scores 0.999 on the main metric."},   # invented
    "registry": {"explanation": "Registering does not put the model in production."},
    "release": {"explanation": "The canary is checked before any promotion."},
    "promote": {"explanation": "Every check passed; the decision is yours."},
}


class ScriptedLLM:
    """A fake Ollama: answers each step's call from AGENT_SCRIPT (the step is read from the
    message the flow builds), and remembers the calls."""

    def __init__(self, script=AGENT_SCRIPT):
        self.script, self.calls = script, []

    def runtime(self):
        return {"ollama_version": "test", "model": "qwen3.5:9b", "model_digest": "d" * 64, "think": False,
                "options": {"temperature": 0, "seed": 2026, "num_ctx": 8192}}

    def __call__(self, messages, tools, timeout):
        step = messages[1]["content"].split("\n", 1)[0].removeprefix("Step: ")
        tool = tools[0]["function"]["name"]
        key = (step, "chat") if tool == "submit_answer" else step
        self.calls.append(key)
        return {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": tool, "arguments": self.script[key]}}]},
            "prompt_tokens": 1000, "output_tokens": 100, "done_reason": "stop", "load_s": 0.0}


def leaky_script() -> dict:
    """AGENT_SCRIPT where the top cleaning plan keeps renewal_status (a copy of the target) and the
    second drops it."""
    keeps = {**AGENT_PLAN, "transforms": AGENT_PLAN["transforms"][:3] + [
        {"tool": "encode", "params": {"columns": ["city", "plan_code", "group", "renewal_status"], "method": "onehot"}}]}
    drops = {**AGENT_PLAN, "transforms": AGENT_PLAN["transforms"] + [
        {"tool": "drop_columns", "params": {"columns": ["renewal_status"]}}]}
    return AGENT_SCRIPT | {"cleaning": {"analysis": "renewal_status repeats the target.", "options": [
        {"option": "cleaning_plan", "params": keeps, "reason": "Encodes every label."},
        {"option": "cleaning_plan", "params": drops, "reason": "Drops the column that repeats the target."}]}}


def test_the_cleaning_facts_say_the_target_is_never_transformed(setup):
    """Live, 2026-11-12 (breast cancer test run d75439): every cleaning option encoded the target."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:1])
    payload = run.read("view.json")["pending"]["payload"]
    assert payload["step"] == "cleaning"
    sentence = ("The target churn is never transformed: it is what the model predicts, not a feature, so no cleaning "
                "tool (impute, clip_outliers, encode, scale, drop_columns) may list it; the catalog refuses a plan "
                "that does.")
    assert payload["facts"]["target_never_transformed"] == sentence and sentence in payload["summary"]


def test_the_cleaning_facts_say_how_each_boolean_is_read():
    """The bike run (8c5d30): the agent's plans kept yr, holiday and workingday (0/1) without
    encoding them, and were refused. The facts now say those columns are read as 1/0."""
    from pipeline import steps
    from pipeline.profiling import build_profile

    frame = pd.DataFrame({"yr": [str(i % 2) for i in range(60)], "member": [("Yes", "no")[i % 3 == 0] for i in range(60)],
                          "sex": [("M", "F")[i % 2] for i in range(60)], "left": ["x"] * 59 + ["y"],
                          "cnt": [str(10 + i) for i in range(60)]})
    profile = build_profile(frame, target="cnt", kinds={"sex": "boolean"})
    features = [c for c in profile["columns"] if c["name"] != "cnt"]
    booleans = steps.booleans_of(features, left_out={"left"})
    assert booleans == {"read_as_1_0": {"yr": {"1": 1, "0": 0}, "member": {"Yes": 1, "no": 0}},
                        "must_encode": {"sex": ["M", "F"]}}
    lines = steps._boolean_lines(booleans)
    assert lines[0].startswith("Boolean columns read by the model as 1/0 when not encoded (no encode step needed")
    assert "yr (0 -> 0, 1 -> 1); member (Yes -> 1, no -> 0)" in lines[0]
    assert lines[1] == "Boolean columns whose two values are not a yes/no pair, so they must be encoded or dropped: sex (M/F)."
    assert steps._boolean_lines({"read_as_1_0": {}, "must_encode": {}}) == []


def test_a_cleaning_option_that_keeps_a_leakage_flagged_column_is_flagged_not_refused(setup):
    runner, runs, tmp_path = setup
    runner.llm = ScriptedLLM(leaky_script())
    run = request(runs, tmp_path, RUN_A, leaky_churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    ingest = run.read("view.json")["pending"]["payload"]["recommendation"]["ranked"][0]["params"]
    assert decide_as(run, runner, "choose_target", ingest)["status"] == "valid"
    drain(watcher)
    payload = run.read("view.json")["pending"]["payload"]
    assert [f["column"] for f in payload["facts"]["target"]["leakage"]] == ["renewal_status"]
    rec = payload["recommendation"]
    assert len(rec["ranked"]) == 2 and rec["dropped"] == []                 # a warning, not a refusal
    assert rec["leakage_flags"] == [{"rank": 1, "where": "option 1 (cleaning_plan)", "columns": ["renewal_status"],
                                     "message": "keeps leakage-flagged columns: renewal_status"}]
    assert "option 1 (cleaning_plan): keeps leakage-flagged columns: renewal_status" in show(run)
    assert decide_as(run, runner, "cleaning_plan", rec["ranked"][0]["params"])["status"] == "valid"   # still allowed
    drain(watcher)
    record = run.read("view.json")["audit"][1]
    assert record["step"] == "cleaning" and record["followed_agent"] == "yes"
    assert record["recommendation"]["leakage_flags"] == rec["leakage_flags"] and record["schema_version"] == 7


def test_agents_recommend_and_the_record_says_whether_the_person_followed(setup):
    from host.chat import ask
    from host.decide import log_custom

    runner, runs, tmp_path = setup
    runner.llm = ScriptedLLM()
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()

    def pause(step):
        drain(watcher)
        view = run.read("view.json")
        assert view["status"] == "waiting_decision" and view["step"] == step, (step, view["status"])
        return view["pending"]["payload"]["recommendation"]

    rec = pause("ingest")                                       # follows the top option
    assert rec["source"] == "agent" and len(rec["ranked"]) == 2 and rec["dropped"][0]["option"] == "choose_target"
    assert "no column named 'nope'" in rec["dropped"][0]["errors"][0]
    assert decide_as(run, runner, "choose_target", rec["ranked"][0]["params"])["status"] == "valid"
    rec = pause("cleaning")                                     # edits the top plan
    edited = {**AGENT_PLAN, "transforms": [dict(t) for t in AGENT_PLAN["transforms"]]}
    edited["transforms"][1] = {"tool": "scale", "params": {"columns": ["age", "income"], "method": "minmax"}}
    assert decide_as(run, runner, "cleaning_plan", edited)["status"] == "valid"
    rec = pause("split")                                        # a custom request, then the second option
    log_custom(run, "Use a time-based split on signup", "Amine Ammor")
    assert decide_as(run, runner, "split", {"test_size": 0.25})["status"] == "valid"
    pause("model")                                              # asks, then takes the chat's option
    turn = ask(run, "Is there a non-linear option?", "Amine Ammor", runner)
    assert turn["answer"].startswith("A random forest") and turn["options"][0]["option"] == "random_forest"
    assert decide_as(run, runner, "random_forest", {"class_weight": "balanced"})["status"] == "valid"
    for step, option, _ in SCRIPT[4:]:
        rec = pause(step)
        assert rec["mode"] == "explain" and rec["ranked"] == []
        assert decide_as(run, runner, option, {})["status"] == "valid"
    drain(watcher)

    records = run.read("view.json")["audit"]
    assert run.read("view.json")["status"] == "finished"
    followed = [(r["step"], r["followed_agent"], r["chosen_rank"], r["ranking_source"]) for r in records]
    assert followed == [("ingest", "yes", 1, "recommendation"), ("cleaning", "edited", None, "recommendation"),
                        ("split", "no", 2, "recommendation"), ("model", "yes", 1, "chat"),
                        ("train", "no_recommendation", None, None), ("gate", "no_recommendation", None, None),
                        ("registry", "no_recommendation", None, None), ("release", "no_recommendation", None, None),
                        ("promote", "no_recommendation", None, None)]
    by_step = {r["step"]: r for r in records}
    # against the first ranking (before the chat): the model step's random forest was not in it
    assert [r["first_ranking"] for r in records[:4]] == [
        {"followed_agent": "yes", "chosen_rank": 1}, {"followed_agent": "edited", "chosen_rank": None},
        {"followed_agent": "no", "chosen_rank": 2}, {"followed_agent": "no", "chosen_rank": None}]
    assert by_step["split"]["rejected"][0]["followed_agent"] == "custom"
    assert by_step["split"]["rejected"][0]["request"] == "Use a time-based split on signup"
    assert by_step["model"]["chat"][0]["question"] == "Is there a non-linear option?"
    assert by_step["gate"]["recommendation"]["number_flags"] == [{"number": "0.999", "where": "explanation",
                                                                   "message": "not found in the facts, please verify"}]
    for record in records:
        audit.validate(record)
        agent = record["agent"]
        assert agent["model"] == "qwen3.5:9b" and agent["model_digest"] == "d" * 64 and agent["error"] is None
        assert agent["prompt"]["files"].keys() == {"common.md", f"{record['step']}.md"}
        assert agent["raw_response"]["tool_calls"] and agent["latency_s"] is not None
    # the ingest decision retyped plan_code and left signup and source out of the model
    assert by_step["cleaning"]["result"]["summary"]["features"] == 5
    assert runner.llm.calls == ["ingest", "cleaning", "split", "model", ("model", "chat"), "train", "gate",
                                "registry", "release", "promote"]


def test_a_failing_agent_never_blocks_the_run(setup):
    class Broken(ScriptedLLM):
        def __call__(self, messages, tools, timeout):
            raise __import__("agents.llm", fromlist=["LLMError"]).LLMError("Ollama /api/chat: TimeoutError: timed out")

    runner, runs, tmp_path = setup
    runner.llm = Broken()
    run = request(runs, tmp_path, RUN_A, churn_csv())
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    run_script(watcher, run, runner, SCRIPT[:2])
    records = run.read("view.json")["audit"]
    assert [r["recommendation"]["source"] for r in records] == ["fail_safe", "fail_safe"]
    assert "TimeoutError" in records[0]["recommendation"]["fallback_reason"]
    assert records[0]["agent"]["error"].startswith("LLM failed") and records[0]["followed_agent"] == "no_recommendation"
    assert run.read("view.json")["step"] == "split"
