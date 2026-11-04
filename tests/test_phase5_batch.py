"""The Phase 5 batch driver (experiments/phase5_batch.py) with a fake host: no Docker, no
Ollama, no cluster, no run. Plans, prechecks, the manifest, reruns, dry runs, summaries."""
import json
from collections import Counter

import pytest

from agents import definitions
from experiments import phase5_batch as batch
from tests.test_agents import FROZEN

COMMIT = "a" * 40


def fake_git(head=COMMIT, tagged=COMMIT, dirty="", frozen_ancestor=True):
    def git(*args):
        if args[:2] == ("rev-parse", "HEAD"):
            return head
        if args[0] == "rev-parse":
            if tagged is None:
                raise batch.SessionError("unknown revision")
            return tagged
        if args[0] == "status":
            return dirty
        if args[0] == "merge-base":
            if not frozen_ancestor:
                raise batch.SessionError("exit 1")
            return ""
        raise AssertionError(args)
    return git


class FakeHost(batch.Host):
    """Answers like the machine at the pre-registration; `results` scripts the orchestrators."""

    def __init__(self, results=None, production=batch.PRODUCTION, runtime=None, cluster=None):
        self.results = list(results or [])
        self.production_id = production
        self.runtime = runtime or {"ollama_version": batch.OLLAMA_VERSION, "model": "qwen3.5:9b",
                                   "model_digest": batch.MODEL_DIGEST}
        self.cluster = cluster or {"stable": {"model_run_id": batch.PRODUCTION, "replicas": 3, "ready_replicas": 3,
                                              "revision": 8}, "canary": {"replicas": 0}}
        self.calls, self.commands, self.warmups = [], [], 0

    def build_images(self, commit, releases):
        self.calls.append(("build", commit, releases))

    def check_services(self):
        self.calls.append(("services",))

    def ollama_runtime(self):
        return self.runtime

    def warm_up(self):
        self.warmups += 1
        return {"load_s": 8.1, "wall_s": 9.0, "prompt_tokens": 15, "output_tokens": 2}

    def production(self):
        return self.production_id

    def cluster_status(self):
        return self.cluster

    def run(self, cmd):
        self.commands.append(cmd)
        if self.results:
            code, status = self.results.pop(0)
        else:
            code, status = 0, "awaiting_approval"
        if status is None:
            return code, "error: no result\n"
        kind = "deployment_id" if "pipeline_classic.release" in cmd else "run_id"
        return code, json.dumps({kind: f"id-{len(self.commands)}", "outcome": {"status": status}}) + "\n"


def run_session(tmp_path, host, pipeline=(1,), releases=(), dry_run=False, git=None):
    sent = []
    code = batch.session(pipeline_repeats=list(pipeline), release_repeats=list(releases), dry_run=dry_run,
                         out_root=tmp_path, host=host, git=git or fake_git(), announce=sent.append, environ={})
    return code, sent


def manifest_lines(tmp_path):
    [manifest] = tmp_path.glob("*/manifest.jsonl")
    return [json.loads(line) for line in manifest.read_text().splitlines()]


# --- the pre-registered constants ---------------------------------------------------------------

def test_frozen_agents_are_the_ones_tests_pin():
    assert batch.FROZEN_AGENTS == FROZEN


def test_prechecks_pass_on_this_commit_s_agents_and_gates():
    assert set(batch.check_agents()) == set(definitions.AGENTS)
    assert batch.check_gates() == {"study": "202b4306ebde", "ablation": "6b0d15bb70d9"}


def test_a_changed_agent_is_refused():
    layer = definitions.decision_layer()
    layer["agents"]["qa"] = layer["agents"]["qa"] | {"definition_sha256": "0" * 64}
    with pytest.raises(batch.SessionError, match="qa v1"):
        batch.check_agents(layer)


def test_release_targets_are_the_two_approved_models_of_identical_predictions():
    assert batch.RELEASE_TARGETS == {"classic": "classic-20261024T162052Z-f2f41d",
                                     "agentic": "agentic-20261030T231025Z-68579f"}
    assert batch.PRODUCTION == batch.RELEASE_TARGETS["agentic"]


# --- plan ---------------------------------------------------------------------------------------

def test_a_pipeline_repeat_runs_every_cell_once_in_a_seeded_order():
    items = batch.pipeline_items(1)
    assert len(items) == 28 == batch.CELLS_PER_REPEAT["pipeline"]
    assert len({batch.cell_key(i) for i in items}) == 28
    assert Counter(i["pipeline"] for i in items) == {"classic": 14, "agentic": 14}
    assert Counter(i["gate"] for i in items) == {"study": 14, "ablation": 14}
    assert [i["position"] for i in items] == list(range(1, 29))
    assert items == batch.pipeline_items(1)  # same seed, same order
    assert [batch.cell_key(i)[2:] for i in items] != [batch.cell_key(i)[2:] for i in batch.pipeline_items(2)]


def test_a_release_repeat_alternates_the_healthy_releases_then_shuffles_the_faults():
    items = batch.release_items(3)
    assert [(i["layer"], i["fault"]) for i in items[:2]] == [("classic", None), ("agentic", None)]
    assert sorted((i["layer"], i["fault"]) for i in items[2:]) == [
        ("agentic", "crash"), ("agentic", "wrong_scores"), ("classic", "crash"), ("classic", "wrong_scores")]
    assert all(i["run"] == batch.RELEASE_TARGETS[i["layer"]] for i in items)
    assert items == batch.release_items(3)


def test_pipeline_runs_come_before_releases():
    kinds = [i["kind"] for i in batch.plan([4, 5], [1, 2, 3, 4, 5])]
    assert kinds == ["pipeline"] * 56 + ["release"] * 30


@pytest.mark.parametrize("text, expected", [("none", []), ("", []), ("2", [2]), ("1-3", [1, 2, 3]),
                                            ("1,4-5", [1, 4, 5]), (" 4-5 ", [4, 5])])
def test_repeats_are_parsed(text, expected):
    assert batch.parse_repeats(text) == expected


@pytest.mark.parametrize("text", ["0", "6", "1-6", "3-1", "x", "1-"])
def test_repeats_outside_the_design_are_refused(text):
    with pytest.raises(batch.SessionError):
        batch.parse_repeats(text)


def test_commands_are_the_orchestrators_of_the_ci_workflows_without_notifications(tmp_path):
    pipeline = batch.command({"kind": "pipeline", "pipeline": "agentic", "upload": "upload-05", "gate": "ablation"},
                             tmp_path)
    assert pipeline[1:] == ["-m", "pipeline_agentic.run", "--upload", "upload-05", "--gate",
                            "configs/ablations/group_distribution_on.yaml", "--no-notify", "--out", str(tmp_path / "runs")]
    release = batch.command({"kind": "release", "layer": "classic", "run": batch.RELEASE_TARGETS["classic"],
                             "fault": "crash"}, tmp_path)
    assert release[1:] == ["-m", "pipeline_classic.release", "deploy", "--run", batch.RELEASE_TARGETS["classic"],
                           "--fault", "crash", "--no-notify", "--out", str(tmp_path / "deployments")]
    healthy = batch.command({"kind": "release", "layer": "agentic", "run": batch.PRODUCTION, "fault": None}, tmp_path)
    assert "--fault" not in healthy


# --- prechecks ----------------------------------------------------------------------------------

@pytest.mark.parametrize("git, message", [
    (fake_git(head="b" * 40), "pre-registration"),
    (fake_git(tagged=None), "not found"),
    (fake_git(dirty="?? stray.txt"), "uncommitted or untracked"),
    (fake_git(frozen_ancestor=False), "agents-frozen-v1"),
])
def test_the_code_must_be_the_pre_registered_commit(git, message):
    with pytest.raises(batch.SessionError, match=message):
        batch.check_code(git)


def test_ollama_production_and_cluster_must_be_as_pre_registered():
    with pytest.raises(batch.SessionError, match="Ollama 0.41.0"):
        batch.check_ollama({"ollama_version": "0.41.0", "model_digest": batch.MODEL_DIGEST})
    with pytest.raises(batch.SessionError, match="digest"):
        batch.check_ollama({"ollama_version": batch.OLLAMA_VERSION, "model_digest": "f" * 64})
    with pytest.raises(batch.SessionError, match="production model"):
        batch.check_production("classic-20261024T174003Z-2742c1")
    with pytest.raises(batch.SessionError, match="stable version"):
        batch.check_cluster({"stable": {"model_run_id": "x", "replicas": 3, "ready_replicas": 3}, "canary": {}})
    with pytest.raises(batch.SessionError, match="canary is running"):
        batch.check_cluster({"stable": {"model_run_id": batch.PRODUCTION, "replicas": 3, "ready_replicas": 3},
                             "canary": {"replicas": 1}})


def test_a_failed_precheck_runs_nothing(tmp_path):
    host = FakeHost(production="classic-20261024T174003Z-2742c1")
    with pytest.raises(batch.SessionError):
        run_session(tmp_path, host)
    assert host.commands == [] and not list(tmp_path.iterdir())


# --- dry run ------------------------------------------------------------------------------------

def test_a_dry_run_checks_warms_up_and_plans_but_runs_and_stores_nothing(tmp_path):
    host = FakeHost()
    code, sent = run_session(tmp_path, host, pipeline=(1, 2, 3), dry_run=True)
    assert code == 0 and host.commands == [] and not list(tmp_path.iterdir())
    assert host.warmups == 1 and ("build", COMMIT, False) in host.calls
    [message] = sent
    assert "Phase 5 dry run" in message and "nothing was run or stored" in message
    assert "84 pipeline runs (repeats 1, 2, 3), 0 releases" in message
    assert batch.PRODUCTION in message


def test_a_dry_run_with_releases_checks_the_cluster_and_builds_the_release_image(tmp_path):
    host = FakeHost(cluster={"stable": {"model_run_id": "x", "replicas": 3, "ready_replicas": 3}, "canary": {}})
    with pytest.raises(batch.SessionError, match="stable version"):
        run_session(tmp_path, host, pipeline=(), releases=(1,), dry_run=True)
    host = FakeHost()
    run_session(tmp_path, host, pipeline=(), releases=(1,), dry_run=True)
    assert ("build", COMMIT, True) in host.calls


# --- sessions -----------------------------------------------------------------------------------

def test_a_session_runs_every_item_and_writes_the_manifest(tmp_path):
    host = FakeHost()
    code, sent = run_session(tmp_path, host)
    assert code == 0 and len(host.commands) == 28
    lines = manifest_lines(tmp_path)
    assert lines[0]["type"] == "session" and lines[0]["prechecks"]["code"]["git_commit"] == COMMIT
    assert lines[-1]["type"] == "end" and lines[-1]["status"] == "complete"
    items = [x for x in lines if x["type"] == "pipeline"]
    assert [batch.cell_key(x) for x in items] == [batch.cell_key(i) for i in batch.pipeline_items(1)]
    assert all(x["attempt"] == 1 and x["status"] == "awaiting_approval" and x["id"] for x in items)
    # The warm-up comes right before the first agentic item, once.
    first_agentic = next(n for n, x in enumerate(lines) if x.get("pipeline") == "agentic")
    assert lines[first_agentic - 1]["type"] == "warmup" and host.warmups == 1
    [message] = sent
    assert "28 pipeline runs (repeats 1), 0 releases (repeats none), all run" in message
    assert "Classic runs: 14 awaiting approval" in message and "Run again after a failure: 0" in message


def test_a_failed_item_runs_once_more_and_a_decision_never_does(tmp_path):
    # 1: failed then completed; 2: stopped (a decision: never again); 3: no result twice.
    host = FakeHost(results=[(1, "failed"), (0, "awaiting_approval"), (2, "stopped"), (1, None), (1, None)])
    run_session(tmp_path, host)
    items = [x for x in manifest_lines(tmp_path) if x["type"] == "pipeline"]
    assert [(x["position"], x["attempt"], x["status"]) for x in items[:5]] == [
        (1, 1, "failed"), (1, 2, "awaiting_approval"), (2, 1, "stopped"), (3, 1, "no_result"), (3, 2, "no_result")]
    assert len(host.commands) == 28 + 2


def test_a_complete_repeat_is_never_run_again_but_a_cut_short_one_is(tmp_path):
    run_session(tmp_path, FakeHost())
    with pytest.raises(batch.SessionError, match="pipeline repeat 1"):
        run_session(tmp_path, FakeHost())
    # A repeat cut short in an earlier session may run again in full.
    cut = tmp_path / "phase5-cut" / "manifest.jsonl"
    cut.parent.mkdir()
    cut.write_text("".join(json.dumps({"type": "pipeline", **i, "attempt": 1, "exit_code": 0}) + "\n"
                           for i in batch.pipeline_items(2)[:5]))
    assert batch.completed_repeats(tmp_path) == {"pipeline": {1}, "release": set()}


def test_an_interrupted_session_keeps_what_ran(tmp_path):
    class Interrupted(FakeHost):
        def run(self, cmd):
            if len(self.commands) == 3:
                raise KeyboardInterrupt
            return super().run(cmd)

    with pytest.raises(KeyboardInterrupt):
        run_session(tmp_path, Interrupted())
    lines = manifest_lines(tmp_path)
    assert [x["type"] for x in lines].count("pipeline") == 3
    assert lines[-1] == lines[-1] | {"type": "end", "status": "interrupted", "attempts": 3}


def test_a_release_session_summarises_per_layer(tmp_path):
    results = [(0, "promoted"), (0, "promoted")] + [(2, "rolled_back")] * 4
    code, [message] = run_session(tmp_path, FakeHost(results=results), pipeline=(), releases=(1,))
    assert code == 0
    assert "Classic releases: 1 promoted, 2 rolled back" in message
    assert "Agentic releases: 1 promoted, 2 rolled back" in message


def test_main_reports_a_failed_precheck_once_and_exits_1(monkeypatch, tmp_path):
    posted = []
    monkeypatch.setattr(batch.notify, "announce", lambda content, **_: posted.append(content))
    monkeypatch.setattr(batch, "Host", lambda: FakeHost(production="other"))
    monkeypatch.setattr(batch.signal, "signal", lambda *args: None)
    monkeypatch.setattr(batch, "check_code", lambda git=None: {"git_commit": COMMIT, "tag": batch.PREREGISTRATION_TAG})
    assert batch.main(["--pipeline-repeats", "1", "--out-root", str(tmp_path)]) == 1
    [message] = posted
    assert "Phase 5 session could not complete" in message and "production model is other" in message
