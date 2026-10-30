"""Unit tests (no network, no cluster) for the release tools (tools/release.py) and the
classic release rule: approval checks and refusals, canary checks, promotion, automatic
and manual rollback, the deployment manifest and the deployment report. The cluster is
an in-memory fake of the credit-serving namespace with the calls release makes. Also the
automatic rollback before the decision layer, the checks as a floor for any layer, a run
released only by its own pipeline's layer, the host side (pipeline_classic/release.py,
which picks that layer) and the HTTP client of the real cluster. The release agent's own
tests are in tests/test_release_agent.py."""
import argparse
import copy
import hashlib
import io
import json
import urllib.error

import pytest

from agents import definitions
from pipeline_classic import release as host_release
from pipeline_classic import rules, steps
from tests.fakes import COMMIT, FakeCluster, MemoryS3, candidate, credit_table, image
from tools import release
from tools.model_file import load_model, predict_scores
from tools.storage import get_json
from tools.training import dump_model, train

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"
DEPLOYMENT = "deploy-20261026T120000Z-0a0b0c"
REQUESTED = {"by": "tester", "via": "manual"}


@pytest.fixture(scope="module")
def models():
    return {seed: dump_model(train(credit_table(1200, seed=seed))[0]) for seed in (1, 2)}


def decide(checks, evidence):
    return {"decided_by": rules.DECIDED_BY} | rules.after_canary_checks(checks, evidence)


@pytest.fixture
def world(models):
    """Registry with RUN_A approved (production) and the cluster's images (tests/fakes.py
    FakeCluster): a, c: good images of RUN_A; d: wrong scores; e: crashes; f: wrong once promoted."""
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1])
    images = {image(ch): {"kind": kind, "model_bytes": models[1], "git_commit": COMMIT}
              for ch, kind in (("a", "good"), ("c", "good"), ("d", "wrong_scores"), ("e", "crash"),
                               ("f", "wrong_on_stable"))}
    return s3, FakeCluster(images)


def deploy(s3, cluster, ref, run_id=None, **kwargs):
    """A classic deploy (the fixed rule decides) unless kwargs name another `decide`."""
    return release.deploy(s3, cluster, deployment_id=DEPLOYMENT, run_id=run_id,
                          image={"ref": ref, "git_commit": COMMIT, "fault": None},
                          requested=REQUESTED | {"target": run_id or "production"},
                          sleep=lambda _: None, **({"decide": decide} | kwargs))


# --- deploy ----------------------------------------------------------------------------

def test_first_deployment_promotes_the_approved_production_model(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"))
    assert report["outcome"]["status"] == "promoted", report["outcome"]
    assert report["target"]["run_id"] == RUN_A and report["target"]["is_production"]
    assert report["target"]["approval"]["decision"] == "approve"
    assert [c["check"] for c in report["checks"]][:4] == ["ready", "health", "smoke", "traffic"]
    assert all(c["passed"] for c in report["checks"])
    after = report["after"]
    assert after["stable"]["image"] == image("a") and after["stable"]["replicas"] == release.STABLE_REPLICAS
    assert after["canary"]["replicas"] == 0
    assert [p["phase"] for p in report["phases"]] == ["resolve", "canary", "checks", "promote", "retire_canary"]
    json.dumps(report, allow_nan=False)


def test_canary_receives_part_of_the_traffic_next_to_stable(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    report = deploy(s3, cluster, image("c"))
    assert report["outcome"]["status"] == "promoted"
    traffic = next(c for c in report["checks"] if c["check"] == "traffic")
    # 3 stable pods and 1 canary pod behind one Service: a quarter of the requests.
    assert traffic["details"]["served"] == {"stable": 18, "canary": 6}
    assert report["before"]["stable"]["image"] == image("a")


@pytest.mark.parametrize("ref, failed_check", [(image("d"), "smoke"), (image("e"), "ready")])
def test_failing_canary_is_rolled_back_and_stable_keeps_serving(world, ref, failed_check):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    report = deploy(s3, cluster, ref)
    assert report["outcome"]["status"] == "rolled_back"
    assert report["decision"]["decision"] == "rollback" and report["decision"]["decided_by"] == "fixed_rules"
    failed = [c for c in report["checks"] if not c["passed"]]
    assert [c["check"] for c in failed] == [failed_check]
    assert "traffic" not in [c["check"] for c in report["checks"]]  # stopped at the first failure
    assert report["after"]["stable"]["image"] == image("a") and report["after"]["canary"]["replicas"] == 0
    assert all(c["passed"] for c in report["checks"] if c["check"].startswith("stable_"))
    assert ("apply", release.STABLE, 3, ref) not in cluster.calls  # never promoted


def test_crash_diagnosis_is_in_the_report(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("e"))
    ready = report["checks"][0]
    assert not ready["passed"] and "CrashLoopBackOff" in ready["summary"] and "Error loading ASGI app" in ready["summary"]


def test_promoted_version_that_fails_goes_back_to_the_previous_revision(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    report = deploy(s3, cluster, image("f"))
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert ("undo", release.STABLE, 1) in cluster.calls
    assert report["after"]["stable"]["image"] == image("a") and report["after"]["canary"]["replicas"] == 0


def test_same_version_is_left_unchanged(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    calls = len(cluster.calls)
    report = deploy(s3, cluster, image("a"))
    assert report["outcome"]["status"] == "unchanged" and len(cluster.calls) == calls


# --- refusals: only models with a recorded human approval ------------------------------------

@pytest.mark.parametrize("state, run_id, reason", [
    ("awaiting_approval", RUN_B, "is awaiting_approval"),
    ("rejected", RUN_B, "is rejected"),
    ("rejected_by_gate", RUN_B, "is rejected_by_gate"),
    ("unknown", RUN_B, "is unknown"),
    ("invalid id", "../production", "invalid run id"),
    ("no production", None, "no production model"),
])
def test_refuses_anything_without_a_recorded_approval(models, state, run_id, reason):
    s3 = MemoryS3()
    if state == "awaiting_approval":
        candidate(s3, RUN_B, models[2], decision=None)
    elif state == "rejected":
        candidate(s3, RUN_B, models[2], decision="reject")
    elif state == "rejected_by_gate":
        candidate(s3, RUN_B, models[2], gate_passed=False)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}})
    report = deploy(s3, cluster, image("a"), run_id=run_id)
    assert report["outcome"]["status"] == "refused" and reason in report["outcome"]["reason"]
    assert cluster.calls == []  # the cluster was never touched


def test_refuses_a_model_file_that_does_not_match_the_registry(world):
    s3, cluster = world
    stored = s3.versions[("models", f"candidates/{RUN_A}/model.skops")][-1]
    stored["Body"] = stored["Body"][:-1] + b"x"
    report = deploy(s3, cluster, image("a"))
    assert report["outcome"]["status"] == "refused" and "sha256" in report["outcome"]["reason"]
    assert cluster.calls == []


def test_deploys_only_images_by_registry_digest(world):
    s3, cluster = world
    report = deploy(s3, cluster, f"{release.REPOSITORY}:latest")
    assert report["outcome"]["status"] == "failed" and cluster.calls == []


def test_an_invalid_decision_fails_the_release_and_removes_the_canary(world):
    s3, cluster = world
    report = release.deploy(s3, cluster, deployment_id=DEPLOYMENT, run_id=None,
                            image={"ref": image("a"), "git_commit": COMMIT, "fault": None},
                            requested=REQUESTED | {"target": "production"},
                            decide=lambda checks, evidence: {"decision": "ship it", "reason": "looks fine"},
                            sleep=lambda _: None)
    assert report["outcome"]["status"] == "failed"
    assert cluster.calls[-1] == ("scale", release.CANARY, 0)


class Recorder:
    """A decision layer that records what it was given and when, then answers `answer`
    (default: the fixed rule)."""

    def __init__(self, cluster, answer=None):
        self.cluster, self.answer, self.calls = cluster, answer, []

    def __call__(self, checks, evidence):
        self.calls.append({"checks": checks, "evidence": evidence, "cluster_calls": list(self.cluster.calls)})
        return self.answer or decide(checks, evidence)


def test_a_failed_check_rolls_back_before_the_decision_layer_is_asked(world):
    # A wrong canary serves part of the traffic: it must not keep serving while an agent thinks.
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    layer = Recorder(cluster)
    report = deploy(s3, cluster, image("d"), decide=layer)
    [asked] = layer.calls
    assert asked["cluster_calls"][-1] == ("scale", release.CANARY, 0)
    assert [c["check"] for c in asked["checks"]] == ["ready", "health", "smoke"]  # the canary checks only
    rolled = asked["evidence"]["automatic_rollback"]
    assert rolled["canary"] == "scaled to 0" and rolled["stable_checks"] and all(c["passed"] for c in rolled["stable_checks"])
    assert report["outcome"]["status"] == "rolled_back"
    assert [p["phase"] for p in report["phases"]] == ["resolve", "canary", "checks", "rollback"]


def test_the_decision_layer_gets_the_release_evidence_but_never_the_approval(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    layer = Recorder(cluster)
    deploy(s3, cluster, image("c"), decide=layer)
    evidence = layer.calls[0]["evidence"]
    assert set(evidence) == {"deployment_id", "run_id", "model_sha256", "before", "replicas", "automatic_rollback"}
    assert evidence["run_id"] == RUN_A and evidence["automatic_rollback"] is None
    assert evidence["before"]["stable"]["image"] == image("a")
    assert evidence["replicas"] == {"stable": release.STABLE_REPLICAS, "canary": release.CANARY_REPLICAS}
    assert "Owner" not in json.dumps(evidence) and "checked" not in json.dumps(evidence)


def test_the_checks_are_a_floor_for_any_decision_layer(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    reckless = Recorder(cluster, {"decision": "promote", "reason": "ship it", "decided_by": "release_agent"})
    report = deploy(s3, cluster, image("d"), decide=reckless)
    assert report["outcome"]["status"] == "failed" and "promote after a failed check" in report["outcome"]["reason"]
    assert ("apply", release.STABLE, 3, image("d")) not in cluster.calls
    assert report["after"]["canary"]["replicas"] == 0 and report["after"]["stable"]["image"] == image("a")


def test_a_layer_may_roll_back_a_canary_that_passed_every_check(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    cautious = Recorder(cluster, {"decision": "rollback", "reason": "not convinced", "decided_by": "release_agent"})
    report = deploy(s3, cluster, image("c"), decide=cautious)
    assert cautious.calls[0]["evidence"]["automatic_rollback"] is None  # asked while the canary served
    assert report["outcome"] == {"status": "rolled_back", "reason": "not convinced"}
    assert all(c["passed"] for c in report["checks"]) and any(c["check"] == "stable_smoke" for c in report["checks"])
    assert report["after"]["stable"]["image"] == image("a") and report["after"]["canary"]["replicas"] == 0


def test_a_run_is_released_only_by_its_own_pipelines_layer(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"), pipeline="agentic")
    assert report["outcome"]["status"] == "refused" and "comes from the classic pipeline" in report["outcome"]["reason"]
    assert cluster.calls == [] and report["pipeline"] is None and report["target"] is None


def test_the_report_names_the_pipeline_of_the_model_released(world):
    s3, cluster = world
    assert deploy(s3, cluster, image("a"))["pipeline"] == "classic"
    deploy(s3, cluster, image("c"))
    assert rollback(s3, cluster)["pipeline"] == "classic"  # the model returned to
    refused = deploy(s3, cluster, image("a"), run_id=RUN_B)
    assert refused["outcome"]["status"] == "refused" and refused["pipeline"] is None
    broken = copy.deepcopy(refused)
    broken["pipeline"] = "scripted"
    with pytest.raises(ValueError, match="pipeline must be"):
        release.validate_report(broken)


# --- manual rollback ------------------------------------------------------------------------

def rollback(s3, cluster):
    return release.rollback(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED | {"reason": "demo"},
                            sleep=lambda _: None)


def test_manual_rollback_returns_to_the_previous_revision(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    deploy(s3, cluster, image("c"))
    report = rollback(s3, cluster)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert report["after"]["stable"]["image"] == image("a")
    assert report["decision"] == {"decision": "rollback", "reason": "demo", "decided_by": "operator:tester",
                                  "details": {}}
    assert all(c["passed"] for c in report["checks"])
    # Kubernetes renumbers the restored revision; the next undo toggles back.
    assert rollback(s3, cluster)["after"]["stable"]["image"] == image("c")


def test_manual_rollback_refuses_without_an_earlier_revision(world):
    s3, cluster = world
    assert "nothing is deployed" in rollback(s3, cluster)["outcome"]["reason"]
    deploy(s3, cluster, image("a"))
    report = rollback(s3, cluster)
    assert report["outcome"]["status"] == "refused" and "no revision before" in report["outcome"]["reason"]


def test_manual_rollback_needs_a_reason(world):
    s3, cluster = world
    with pytest.raises(ValueError, match="needs a reason"):
        release.rollback(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED, sleep=lambda _: None)


# --- manifest, report, rule --------------------------------------------------------------------

def test_deployment_manifest_runs_only_the_registry_model_locked_down(world):
    s3, _ = world
    target, _ = release.resolve_target(s3, RUN_A)
    m = release.deployment_manifest(track="canary", replicas=1, image=image("a"), target=target,
                                    deployment_id=DEPLOYMENT, git_commit=COMMIT)
    pod = m["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["MODEL_SHA256"] == target["model"]["sha256"] and env["MODEL_RUN_ID"] == RUN_A
    assert container["image"] == image("a") and m["metadata"]["namespace"] == release.NAMESPACE
    assert pod["automountServiceAccountToken"] is False and pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"] == {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                            "capabilities": {"drop": ["ALL"]}}
    assert "limits" in container["resources"] and "hostPath" not in json.dumps(m)
    assert m["spec"]["selector"]["matchLabels"] == {"app": "credit-api", "track": "canary"}
    with pytest.raises(ValueError, match="by digest|sha256"):
        release.deployment_manifest(track="canary", replicas=1, image="credit-api:latest", target=target,
                                    deployment_id=DEPLOYMENT, git_commit=COMMIT)


def test_report_is_written_once(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"))
    ref = release.write_report(s3, report)
    assert ref["key"] == f"deployments/{DEPLOYMENT}/report.json"
    assert get_json(s3, "reports", ref["key"])[0] == report
    with pytest.raises(ValueError, match="written once"):
        release.write_report(s3, report)


def test_report_validation_rejects_a_promotion_without_approval_or_checks(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"))
    broken = copy.deepcopy(report)
    broken["checks"][1]["passed"] = False
    with pytest.raises(ValueError, match="failed check"):
        release.validate_report(broken)
    broken = copy.deepcopy(report)
    broken["target"]["approval"]["decision"] = "reject"
    with pytest.raises(ValueError, match="recorded approval"):
        release.validate_report(broken)


CI_RUN = "https://github.com/LukeAmmor/MLOps-Project/actions/runs/42"


@pytest.mark.parametrize("kind, requested, message", [
    ("deploy", {"by": "tester", "via": "manual"}, "fields must be exactly"),  # no target
    ("deploy", {"by": "tester", "via": "ci", "target": "production"}, "fields must be exactly"),  # no CI link
    ("deploy", {"by": "tester", "via": "ci", "target": "production", "ci_run": "run 42"}, "link to the CI run"),
    ("deploy", {"by": "tester", "via": "manual", "target": " "}, "run id or production"),
    ("rollback", {"by": "tester", "via": "manual", "target": "production", "reason": "why"}, "fields must be"),
    ("rollback", {"by": "tester", "via": "manual", "reason": " "}, "needs a reason"),
])
def test_report_records_who_asked_how_and_for_what(kind, requested, message):
    report = release.closed_report(deployment_id=DEPLOYMENT, kind=kind, requested=REQUESTED | {"target": "production"}
                                   if kind == "deploy" else REQUESTED | {"reason": "why"}, status="refused",
                                   reason="test")
    assert report["schema_version"] == 2
    report["requested"] = requested
    with pytest.raises(ValueError, match=message):
        release.validate_report(report)
    report["requested"] = {"by": "tester", "via": "ci", "ci_run": CI_RUN} | (
        {"target": RUN_A} if kind == "deploy" else {"reason": "why"})
    assert release.validate_report(report)


def test_a_failed_image_build_keeps_the_request_as_asked(monkeypatch):
    # The failure reason is the outcome's, not the requester's (a rollback reason).
    monkeypatch.setattr(steps, "s3_client", MemoryS3)
    requested = {"by": "tester", "via": "manual", "target": "production"}
    out = steps.STAGES["release_failed"]({"deployment_id": DEPLOYMENT, "requested": requested,
                                          "reason": "image build or push failed: no space left"}, rules)["outputs"]
    assert out["report"]["requested"] == requested
    assert out["report"]["outcome"] == {"status": "failed", "reason": "image build or push failed: no space left"}


def test_smoke_scores_are_the_registry_model_scores(models):
    expected = release.expected_scores(models[1])
    assert expected == [float(s) for s in predict_scores(load_model(models[1]), release.smoke_frame())]
    assert all(0 < s < 1 for s in expected) and len(set(expected)) == len(expected)


def test_canary_rule_promotes_only_when_every_check_passed():
    ok = {"check": "smoke", "target": "pod", "passed": True, "summary": "fine"}
    bad = ok | {"passed": False, "summary": "scores differ"}
    assert rules.after_canary_checks([ok, ok])["decision"] == "promote"
    rolled = rules.after_canary_checks([ok, bad])
    assert rolled["decision"] == "rollback" and "scores differ" in rolled["reason"]
    assert rules.after_canary_checks([])["decision"] == "rollback"


# --- host side and the real cluster's HTTP client -----------------------------------------------

def test_host_side_mirrors_the_release_constants():
    assert host_release.REPOSITORY == release.REPOSITORY
    assert set(host_release.FAULTS) == release.FAULTS


def test_host_deploy_stops_at_a_refusal_without_building(monkeypatch, tmp_path):
    # Found live: the host looked for a key release_prepare never returns, and crashed
    # after the refusal had been stored.
    monkeypatch.setattr(steps, "s3_client", MemoryS3)  # empty registry: nothing approved
    stages = []

    def release_stage(stage, inputs, timeout=900, module="pipeline_classic.steps"):
        stages.append(stage)
        return steps.STAGES[stage](inputs, rules)["outputs"]

    def must_not_build(*args, **kwargs):
        raise AssertionError("a refused release must not build an image")

    monkeypatch.setattr(host_release, "git_state", lambda: (COMMIT, False))
    monkeypatch.setattr(host_release, "build_step_images", lambda commit: None)
    monkeypatch.setattr(host_release, "check_services", lambda: None)
    monkeypatch.setattr(host_release, "release_stage", release_stage)
    monkeypatch.setattr(host_release, "build_serving_image", must_not_build)
    args = argparse.Namespace(run=RUN_A, fault=None, allow_dirty=False, out=tmp_path, no_notify=True)
    assert host_release.deploy(args, {"by": "tester", "via": "manual"}) == 3
    assert stages == ["release_prepare"]
    [saved] = tmp_path.glob("deploy-*.json")
    report = json.loads(saved.read_text())
    assert report["outcome"]["status"] == "refused" and RUN_A in report["outcome"]["reason"]
    assert report["requested"] == {"by": "tester", "via": "manual", "target": RUN_A}


def test_each_run_is_released_by_its_own_pipelines_layer():
    assert host_release.release_layer("classic") == ("pipeline_classic.steps", rules.decision_layer())
    assert host_release.release_layer("agentic") == ("pipeline_agentic.steps", definitions.decision_layer())
    with pytest.raises(host_release.PipelineError, match="unknown pipeline"):
        host_release.release_layer("scripted")


AGENTIC_RUN = "agentic-20261030T120000Z-abc123"


def test_host_releases_an_agentic_run_with_the_agents_layer(monkeypatch, tmp_path, models):
    s3 = MemoryS3()
    candidate(s3, AGENTIC_RUN, models[1])
    monkeypatch.setattr(steps, "s3_client", lambda: s3)
    calls = []

    def release_stage(stage, inputs, timeout=900, module="pipeline_classic.steps"):
        calls.append((stage, module, inputs))
        if stage == "release_prepare":
            return steps.STAGES[stage](inputs, rules)["outputs"]
        report = release.closed_report(deployment_id=inputs["deployment_id"], kind="deploy",
                                       requested=inputs["requested"], status="failed", reason="stopped by the test")
        return {"report": report, "report_ref": {}}

    monkeypatch.setattr(host_release, "git_state", lambda: (COMMIT, False))
    monkeypatch.setattr(host_release, "build_step_images", lambda commit: None)
    monkeypatch.setattr(host_release, "check_services", lambda: None)
    monkeypatch.setattr(host_release, "release_stage", release_stage)
    monkeypatch.setattr(host_release, "build_serving_image", lambda *args: image("a"))
    args = argparse.Namespace(run=AGENTIC_RUN, fault=None, allow_dirty=False, out=tmp_path, no_notify=True)
    host_release.deploy(args, {"by": "tester", "via": "manual"})
    (prepare, prepare_module, _), (deploy_, deploy_module, inputs) = calls
    assert (prepare, prepare_module) == ("release_prepare", "pipeline_classic.steps")
    assert (deploy_, deploy_module) == ("release_deploy", "pipeline_agentic.steps")
    assert inputs["decision_layer"] == definitions.decision_layer()


def test_the_release_step_refuses_another_decision_layer_than_the_host_named(monkeypatch):
    s3 = MemoryS3()
    monkeypatch.setattr(steps, "s3_client", lambda: s3)

    def no_cluster():
        raise AssertionError("the cluster must not be reached")

    monkeypatch.setattr(release, "KubectlCluster", no_cluster)
    out = steps.STAGES["release_deploy"]({
        "deployment_id": DEPLOYMENT, "requested": REQUESTED | {"target": RUN_A}, "target_run_id": RUN_A,
        "image": {"ref": image("a"), "git_commit": COMMIT, "fault": None},
        "decision_layer": definitions.decision_layer()}, rules)["outputs"]
    assert out["report"]["outcome"]["status"] == "failed"
    assert "not the one the host named" in out["report"]["outcome"]["reason"]


@pytest.mark.parametrize("fault", [None, "crash"])
def test_serving_builds_are_repeatable(monkeypatch, fault):
    # Found in CI: the default provenance attestation carries build timestamps, so two builds
    # of the same model and commit got different digests and never compared "unchanged".
    model = b"model bytes"
    target = {"run_id": RUN_A, "model": {"sha256": hashlib.sha256(model).hexdigest()}}
    commands = []
    monkeypatch.setattr(host_release.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr(host_release, "pushed_digest", lambda tag: f"{release.REPOSITORY}@sha256:{'0' * 64}")
    host_release.build_serving_image(target, model, COMMIT, fault, [])
    builds = [cmd for cmd in commands if cmd[:2] == ["docker", "build"]]
    assert len(builds) == (2 if fault else 1)
    assert all("--provenance=false" in cmd for cmd in builds)


@pytest.fixture
def http_cluster(monkeypatch):
    cluster = release.KubectlCluster(env={"KUBE_API_SERVER": "https://cluster.invalid:6443",
                                          "KUBE_CA_DATA": "Y2E=", "KUBE_TOKEN": "token"})
    cluster._proxy = "http://127.0.0.1:1"  # as if kubectl proxy were running
    sent = []

    def urlopen(request, timeout):
        sent.append(request)
        if request.full_url.endswith("/forbidden"):
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"reason":"Forbidden"}'))
        return io.BytesIO(b'{"scores": [0.25]}')

    monkeypatch.setattr(release.urllib.request, "urlopen", urlopen)
    return cluster, sent


def test_cluster_posts_json_through_the_api_server_proxy(http_cluster):
    # Found live: kubectl create --raw posts without a Content-Type, and the API refuses it.
    cluster, sent = http_cluster
    assert cluster.service_post("/predict", {"rows": []}) == {"scores": [0.25]}
    cluster.pod_get("credit-api-canary-abc", "/ready")
    post, get = sent
    assert post.get_method() == "POST" and post.get_header("Content-type") == "application/json"
    assert json.loads(post.data) == {"rows": []}
    assert post.full_url == ("http://127.0.0.1:1/api/v1/namespaces/credit-serving/services/credit-api:http"
                             "/proxy/predict")
    assert get.get_method() == "GET" and get.data is None
    assert get.full_url.endswith("/namespaces/credit-serving/pods/credit-api-canary-abc:8080/proxy/ready")


def test_cluster_http_errors_are_release_errors(http_cluster):
    cluster, _ = http_cluster
    with pytest.raises(release.KubeError, match="HTTP 403"):
        cluster.pod_get("credit-api-abc", "/forbidden")
