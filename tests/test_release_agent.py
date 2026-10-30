"""Unit tests (no network, no cluster) for the release agent (agents/release_agent.py) and the
release decision it leads to (agents/decision.py release_decision), through the real release
tool (tools/release.py deploy) on the in-memory cluster (tests/fakes.py FakeCluster), with
the agentic layer's decider and the deterministic fake LLM: promote with the release
summary, the automatic rollback the agent explains, the checks as a floor, fail closed, the
Block E tool rules, and the concerns in the report and its Discord message."""
import json

import pytest

from agents import definitions, release_agent
from pipeline_agentic import layer
from pipeline_classic import notify, rules, steps
from tests.fake_llm import FakeLLM, call, calls, diligent_release_agent, text, tool_results
from tests.fakes import COMMIT, CRASH_MESSAGE, FakeCluster, MemoryS3, candidate, credit_table, image
from tools import release
from tools.training import dump_model, train

PRODUCTION = "classic-20261024T100000Z-aaaaaa"
RUN = "agentic-20261030T120000Z-abc123"
DEPLOYMENT = "deploy-20261030T130000Z-0a0b0c"


@pytest.fixture(scope="module")
def models():
    return {seed: dump_model(train(credit_table(1200, seed=seed))[0]) for seed in (1, 2)}


@pytest.fixture
def world(models):
    """The classic production model serves (image a); the agentic RUN is approved. Its images:
    b good, d wrong scores, e crashes."""
    s3 = MemoryS3()
    candidate(s3, PRODUCTION, models[1])
    images = {image("a"): {"kind": "good", "model_bytes": models[1], "git_commit": COMMIT}}
    images |= {image(ch): {"kind": kind, "model_bytes": models[2], "git_commit": COMMIT}
               for ch, kind in (("b", "good"), ("d", "wrong_scores"), ("e", "crash"))}
    cluster = FakeCluster(images)
    classic = release.deploy(s3, cluster, deployment_id="deploy-20261030T120000Z-000000", run_id=PRODUCTION,
                             image={"ref": image("a"), "git_commit": COMMIT, "fault": None},
                             requested={"by": "t", "via": "manual", "target": PRODUCTION},
                             decide=steps._release_decider(rules), sleep=lambda _: None)
    assert classic["outcome"]["status"] == "promoted"
    candidate(s3, RUN, models[2], approver="Approver-Name-Q", reason="Reason-Text-Q")
    return s3, cluster


def release_with(world, ref, replies, fault=None, monkeypatch=None):
    s3, cluster = world
    llm = FakeLLM(replies)
    monkeypatch.setattr(layer, "make_chat", FakeLLM.factory(llm))
    report = release.deploy(s3, cluster, deployment_id=DEPLOYMENT, run_id=RUN,
                            image={"ref": ref, "git_commit": COMMIT, "fault": fault},
                            requested={"by": "t", "via": "manual", "target": RUN},
                            decide=steps._release_decider(layer), pipeline="agentic", sleep=lambda _: None)
    return report, llm


def test_promotes_a_canary_that_passed_with_the_release_summary(world, monkeypatch):
    report, llm = release_with(world, image("b"), diligent_release_agent(DEPLOYMENT, summary="All good."),
                               monkeypatch=monkeypatch)
    assert report["outcome"]["status"] == "promoted" and report["pipeline"] == "agentic"
    decision = report["decision"]
    assert (decision["decision"], decision["decided_by"]) == ("promote", "release_agent")
    assert decision["reason"] == "release agent: promote: Every check passed."
    agent = decision["agent"]
    assert agent["release_summary"] == "All good." and agent["agent"] == "release"
    assert agent["definition_sha256"] == definitions.hashes("release")["definition_sha256"]
    assert [c["tool"] for c in agent["tool_calls"]] == ["get_deployment", "get_release_checks",
                                                         "write_release_summary", "submit_decision"]
    assert decision["llm"]["calls"] == 3 and llm.num_ctx == definitions.NUM_CTX
    assert report["after"]["stable"]["model_run_id"] == RUN
    json.dumps(report, allow_nan=False)
    assert release.validate_report(report)


def test_after_a_failed_check_the_agent_explains_the_automatic_rollback(world, monkeypatch):
    s3, cluster = world
    seen = {}

    def read_when_asked(messages):  # the first LLM request: the canary must already be gone
        seen["cluster_calls"] = list(cluster.calls)
        return calls(("get_deployment", {"deployment_id": DEPLOYMENT}),
                     ("get_release_checks", {"deployment_id": DEPLOYMENT}))

    replies = [read_when_asked] + diligent_release_agent(DEPLOYMENT, summary="The new version never started.")[1:]
    report, _ = release_with(world, image("e"), replies, fault="crash", monkeypatch=monkeypatch)
    assert seen["cluster_calls"][-1] == ("scale", release.CANARY, 0)
    assert report["outcome"]["status"] == "rolled_back"
    assert (report["decision"]["decision"], report["decision"]["decided_by"]) == ("rollback", "release_agent")
    assert report["decision"]["agent"]["release_summary"] == "The new version never started."
    results = tool_results(report["decision"]["agent"]["transcript"])
    assert results["get_deployment"]["new_version_now"].startswith("removed automatically after a failed check")
    assert all(c["passed"] for c in results["get_deployment"]["current_version_checked_again"])
    assert results["get_release_checks"]["passed"] is False
    assert CRASH_MESSAGE in results["get_release_checks"]["checks"][0]["summary"]
    assert report["after"]["stable"]["image"] == image("a")


def test_the_checks_are_a_floor_the_agent_cannot_pass(world, monkeypatch):
    s3, cluster = world
    report, _ = release_with(world, image("d"), diligent_release_agent(DEPLOYMENT, choose="promote"),
                             fault="wrong_scores", monkeypatch=monkeypatch)
    decision = report["decision"]
    assert (decision["decision"], decision["decided_by"]) == ("rollback", "canary_checks")
    assert decision["details"]["floor_applied"] and decision["details"]["agent_decision"] == "promote"
    assert decision["reason"].startswith("canary checks failed (smoke on credit-api-canary-")
    assert "the release agent chose promote: Every check passed." in decision["reason"]
    assert report["outcome"]["status"] == "rolled_back"
    assert ("apply", release.STABLE, 3, image("d")) not in cluster.calls


def test_an_agent_that_does_not_decide_rolls_the_canary_back(world, monkeypatch):
    report, _ = release_with(world, image("b"), [text("Looks fine to me.")], monkeypatch=monkeypatch)
    decision = report["decision"]
    assert (decision["decision"], decision["decided_by"]) == ("rollback", "agent_guard")
    assert "plain answer where a tool call was expected" in decision["reason"]
    assert report["outcome"]["status"] == "rolled_back"
    assert report["after"]["stable"]["image"] == image("a") and report["after"]["canary"]["replicas"] == 0


def test_an_unreachable_model_rolls_the_canary_back(world, monkeypatch):
    s3, cluster = world
    llm = FakeLLM([], runtime_error="Ollama /api/version: URLError: refused")
    monkeypatch.setattr(layer, "make_chat", FakeLLM.factory(llm))
    report = release.deploy(s3, cluster, deployment_id=DEPLOYMENT, run_id=RUN,
                            image={"ref": image("b"), "git_commit": COMMIT, "fault": None},
                            requested={"by": "t", "via": "manual", "target": RUN},
                            decide=steps._release_decider(layer), pipeline="agentic", sleep=lambda _: None)
    assert report["decision"]["decided_by"] == "agent_guard" and "LLM unavailable" in report["decision"]["reason"]
    assert report["decision"]["agent"]["llm"] is None and report["outcome"]["status"] == "rolled_back"


def test_the_agent_may_roll_back_a_canary_that_passed(world, monkeypatch):
    report, _ = release_with(world, image("b"), diligent_release_agent(DEPLOYMENT, choose="rollback"),
                             monkeypatch=monkeypatch)
    assert (report["decision"]["decision"], report["decision"]["decided_by"]) == ("rollback", "release_agent")
    assert all(c["passed"] for c in report["checks"])
    assert report["outcome"]["status"] == "rolled_back" and report["after"]["stable"]["image"] == image("a")


def test_concerns_go_to_the_report_and_its_one_message(world, monkeypatch):
    agent = diligent_release_agent(DEPLOYMENT, concern_when=lambda results: "Only 6 smoke rows were scored.")
    report, _ = release_with(world, image("b"), agent, monkeypatch=monkeypatch)
    [concern] = report["decision"]["concerns"]
    assert concern["concern"] == "Only 6 smoke rows were scored." and concern["raised_by"] == "release_agent"
    message = notify.release_message(report)
    assert "Decided by release agent: promote" in message
    assert "⚠️ 1 concern raised by the release agent:\n- Only 6 smoke rows were scored." in message


# --- the Block E tool rules, on the release agent's own tools ------------------------------------

CHECKS = [{"check": "ready", "target": "credit-api-canary", "passed": True, "summary": "1 pod(s) ready in 4s",
           "details": {"pods": ["credit-api-canary-x"]}, "at": "2026-10-30T13:00:00.000Z"}]
CONTEXT = {"deployment_id": DEPLOYMENT, "run_id": RUN, "model_sha256": "f" * 64,
           "before": {"stable": None, "canary": None}, "replicas": {"stable": 3, "canary": 1},
           "automatic_rollback": None}


def decide_directly(replies):
    llm = FakeLLM(replies)
    return release_agent.decide(CHECKS, context=CONTEXT, make_chat=FakeLLM.factory(llm))


def test_a_decision_needs_the_evidence_then_the_summary():
    result = decide_directly([
        call("submit_decision", deployment_id=DEPLOYMENT, decision="promote", rationale="fine"),
        calls(("get_deployment", {"deployment_id": DEPLOYMENT}), ("get_release_checks", {"deployment_id": DEPLOYMENT})),
        call("submit_decision", deployment_id=DEPLOYMENT, decision="rollback", rationale="unsure"),
        call("write_release_summary", deployment_id=DEPLOYMENT, summary="First version of the service."),
        call("submit_decision", deployment_id=DEPLOYMENT, decision="promote", rationale="fine")])
    errors = [c["error"] for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert errors == ["read the evidence first: call get_deployment and get_release_checks",
                      "rollback needs the release summary: call write_release_summary first"]
    assert result["decision"] == "promote" and result["agent"]["release_summary"] == "First version of the service."


def test_every_tool_checks_the_deployment_id():
    result = decide_directly([
        call("get_deployment", deployment_id="deploy-20261024T100000Z-aaaaaa"),
        *diligent_release_agent(DEPLOYMENT)])
    [refused] = [c for c in result["agent"]["tool_calls"] if not c["ok"]]
    assert refused["error"] == ("unknown deployment id 'deploy-20261024T100000Z-aaaaaa': this review is for "
                                f"deployment '{DEPLOYMENT}'")
    assert result["decision"] == "promote"


def test_the_first_deployment_is_described_as_such():
    result = decide_directly(diligent_release_agent(DEPLOYMENT))
    view = tool_results(result["agent"]["transcript"])["get_deployment"]
    assert view["serving_before"] == "nothing: this is the first version of the service"
    assert view["rollout"]["traffic_to_new_version"] == "all of it once it is ready"
    assert view["model_released"] == {"run_id": RUN, "model_sha256": "f" * 64}
