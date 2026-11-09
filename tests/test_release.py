"""Unit tests (no network, no cluster) for the release tools (tools/release.py) and the
fixed canary rule: checks and refusals, canary checks, promotion by a person, automatic
and manual rollback, the deployment manifest and the deployment report. The cluster is
an in-memory fake of the model-serving namespace with the calls release makes. Also the
automatic rollback before anything is decided, the checks as a floor for any decision,
the same rule for a run of either pipeline, the host side (host/release.py) and the
HTTP client of the real cluster. The release agent's tests are kept at tag
agents-frozen-v1."""
import base64
import copy
import hashlib
import io
import json
import urllib.error

import pytest

from host import release as host_release
from host.containers import PipelineError
from pipeline import tasks
from tests.fakes import COMMIT, FakeCluster, MemoryS3, candidate, image, schema_of, small_model_bytes, smoke_of
from tools import release
from tools.storage import get_json

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"
DEPLOYMENT = "deploy-20261026T120000Z-0a0b0c"
REQUESTED = {"by": "tester", "via": "manual"}


@pytest.fixture(scope="module")
def models():
    return {seed: small_model_bytes(seed=seed) for seed in (1, 2)}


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


APPROVAL = {"decision": "approve", "approver": "Owner", "reason": "checked", "at": "2026-11-08T12:00:00Z"}
PROMOTE = {"decision": "promote", "reason": "every check passed", "decided_by": "person:Owner", "details": {}}
REFUSE = {"decision": "rollback", "reason": "not convinced", "decided_by": "person:Owner", "details": {}}


def canary(s3, cluster, ref, run_id=RUN_A, **kwargs):
    return release.canary(s3, cluster, deployment_id=DEPLOYMENT, run_id=run_id,
                          image={"ref": ref, "git_commit": COMMIT, "fault": None},
                          requested=REQUESTED | {"target": run_id or "production"}, sleep=lambda _: None, **kwargs)


def conclude(s3, cluster, report, decision=PROMOTE, approval=APPROVAL):
    return release.conclude(s3, cluster, report, decision, approval=approval, sleep=lambda _: None)


def deploy(s3, cluster, ref, run_id=RUN_A, decision=PROMOTE, **kwargs):
    """A whole release: the canary, then, if every check passed, the person's decision."""
    report = canary(s3, cluster, ref, run_id, **kwargs)
    return report if report["outcome"] else conclude(s3, cluster, report, decision)


# --- deploy ----------------------------------------------------------------------------

def test_a_canary_that_passes_every_check_waits_for_the_person(world):
    s3, cluster = world
    report = canary(s3, cluster, image("a"))
    assert report["outcome"] is None
    assert [c["check"] for c in report["checks"]] == ["ready", "health", "smoke", "traffic"]
    assert all(c["passed"] for c in report["checks"])
    assert [c for c in cluster.calls] == [("apply", release.CANARY, 1, image("a"))]   # only the canary
    assert release.STABLE not in cluster.deployments
    json.dumps(report, allow_nan=False)                                               # it waits in the checkpoint


def test_first_deployment_promotes_the_model_the_person_approved(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"))
    assert report["outcome"]["status"] == "promoted", report["outcome"]
    assert report["target"]["run_id"] == RUN_A and report["target"]["is_production"]
    assert report["decision"]["decided_by"] == "person:Owner"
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


# --- refusals: only models a person let through the gate ---------------------------------------

@pytest.mark.parametrize("state, run_id, reason", [
    ("rejected", RUN_B, "is rejected"),
    ("rejected_by_gate", RUN_B, "is rejected_by_gate"),
    ("unknown", RUN_B, "is unknown"),
    ("invalid id", "../production", "invalid run id"),
    ("no production", None, "no production model"),
])
def test_refuses_a_model_that_was_not_approved_at_the_gate(models, state, run_id, reason):
    s3 = MemoryS3()
    if state == "rejected":
        candidate(s3, RUN_B, models[2], decision="reject")
    elif state == "rejected_by_gate":
        candidate(s3, RUN_B, models[2], gate_passed=False)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}})
    report = canary(s3, cluster, image("a"), run_id=run_id)
    assert report["outcome"]["status"] == "refused" and reason in report["outcome"]["reason"]
    assert cluster.calls == []  # the cluster was never touched


def test_a_candidate_awaiting_promotion_may_run_as_a_canary_only(models):
    s3 = MemoryS3()
    candidate(s3, RUN_B, models[2], decision=None)
    target, _ = release.resolve_target(s3, RUN_B, awaiting=True)
    assert target["approval"]["approver"] == "Owner" and target["approval"]["decision"] == "approve_registration"
    with pytest.raises(release.ReleaseRefused, match="is awaiting_approval"):
        release.resolve_target(s3, RUN_B)


def test_refuses_a_model_registered_before_it_had_a_schema_and_a_smoke_sample(models):
    s3 = MemoryS3()
    candidate(s3, RUN_B, models[2], decision=None, generic=False)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}})
    report = canary(s3, cluster, image("a"), run_id=RUN_B)
    assert report["outcome"]["status"] == "refused" and "no input schema or smoke sample" in report["outcome"]["reason"]
    assert cluster.calls == []
    with pytest.raises(release.ReleaseRefused, match="registered before serving became generic"):
        release.prepared(s3, RUN_B)


def test_the_host_gets_the_verified_model_and_schema(world, models):
    s3, _ = world
    out = release.prepared(s3, RUN_A)
    assert base64.b64decode(out["model_b64"]) == models[1]
    schema_bytes = base64.b64decode(out["schema_b64"])
    assert json.loads(schema_bytes) == schema_of()
    assert hashlib.sha256(schema_bytes).hexdigest() == out["target"]["schema_sha256"]


def test_a_tampered_smoke_sample_is_refused(world):
    s3, cluster = world
    stored = s3.versions[("models", f"candidates/{RUN_A}/smoke.json")][-1]
    stored["Body"] = stored["Body"][:-1] + b" "
    report = canary(s3, cluster, image("a"))
    assert report["outcome"]["status"] == "failed" and "sha256" in report["outcome"]["reason"]
    assert cluster.calls == []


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
    report = deploy(s3, cluster, image("a"), decision={"decision": "ship it", "reason": "looks fine"})
    assert report["outcome"]["status"] == "failed"
    assert cluster.calls[-1] == ("scale", release.CANARY, 0)


class Recorder:
    """A `decide` that records what it was given and when, then answers `answer`
    (default: the fixed canary rule)."""

    def __init__(self, cluster, answer=None):
        self.cluster, self.answer, self.calls = cluster, answer, []

    def __call__(self, checks, evidence):
        self.calls.append({"checks": checks, "evidence": evidence, "cluster_calls": list(self.cluster.calls)})
        return self.answer or release.canary_rule(checks, evidence)


def test_a_failed_check_rolls_back_before_anything_is_decided(world):
    # A wrong canary serves part of the traffic: it must not keep serving while a decision is made.
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    recorder = Recorder(cluster)
    report = deploy(s3, cluster, image("d"), decide=recorder)
    [asked] = recorder.calls
    assert asked["cluster_calls"][-1] == ("scale", release.CANARY, 0)
    assert [c["check"] for c in asked["checks"]] == ["ready", "health", "smoke"]  # the canary checks only
    rolled = asked["evidence"]["automatic_rollback"]
    assert rolled["canary"] == "scaled to 0" and rolled["stable_checks"] and all(c["passed"] for c in rolled["stable_checks"])
    assert report["outcome"]["status"] == "rolled_back"
    assert [p["phase"] for p in report["phases"]] == ["resolve", "canary", "checks", "rollback"]


def test_decide_gets_the_release_evidence_but_never_the_approval(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    recorder = Recorder(cluster)
    deploy(s3, cluster, image("d"), decide=recorder)
    evidence = recorder.calls[0]["evidence"]
    assert set(evidence) == {"deployment_id", "run_id", "model_sha256", "before", "replicas", "automatic_rollback"}
    assert evidence["run_id"] == RUN_A and evidence["automatic_rollback"]["canary"] == "scaled to 0"
    assert evidence["before"]["stable"]["image"] == image("a")
    assert "Owner" not in json.dumps(evidence) and "checked" not in json.dumps(evidence)


def test_decide_is_not_asked_about_a_canary_that_passed(world):
    # A passing canary is the person's decision, never the rule's.
    s3, cluster = world
    recorder = Recorder(cluster)
    assert canary(s3, cluster, image("a"), decide=recorder)["outcome"] is None and recorder.calls == []


def test_the_checks_are_a_floor_for_any_decide(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    reckless = Recorder(cluster, {"decision": "promote", "reason": "ship it", "decided_by": "test"})
    report = deploy(s3, cluster, image("d"), decide=reckless)
    assert report["outcome"]["status"] == "failed" and "promote after a failed check" in report["outcome"]["reason"]
    assert ("apply", release.STABLE, 3, image("d")) not in cluster.calls
    assert report["after"]["canary"]["replicas"] == 0 and report["after"]["stable"]["image"] == image("a")


def test_the_checks_are_a_floor_for_the_persons_decision_too(world):
    s3, cluster = world
    report = canary(s3, cluster, image("a"))
    report["checks"][1]["passed"] = False                # however a failed check got into an open report
    finished = conclude(s3, cluster, report)
    assert finished["outcome"]["status"] == "failed" and "promote after a failed check" in finished["outcome"]["reason"]
    assert ("apply", release.STABLE, 3, image("a")) not in cluster.calls


def test_the_person_may_refuse_a_canary_that_passed_every_check(world):
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    refused = {"decision": "reject", "approver": "Owner", "reason": "not convinced", "at": "2026-11-08T12:00:00Z"}
    report = canary(s3, cluster, image("c"))
    report = conclude(s3, cluster, report, REFUSE, refused)
    assert report["outcome"] == {"status": "rolled_back", "reason": "not convinced"}
    assert report["target"]["approval"] == refused and report["decision"]["decided_by"] == "person:Owner"
    assert all(c["passed"] for c in report["checks"]) and any(c["check"] == "stable_smoke" for c in report["checks"])
    assert report["after"]["stable"]["image"] == image("a") and report["after"]["canary"]["replicas"] == 0


def test_conclude_records_the_persons_approval(world):
    s3, cluster = world
    report = canary(s3, cluster, image("a"))
    assert report["target"]["approval"]["decision"] == "approve"   # recorded earlier in this fixture
    assert conclude(s3, cluster, report)["target"]["approval"] == APPROVAL


def test_conclude_leaves_the_open_report_as_it_was(world):
    # The open report sits in the checkpoint: a conclude that crashes must be able to run again.
    s3, cluster = world
    report = canary(s3, cluster, image("a"))
    before = copy.deepcopy(report)
    conclude(s3, cluster, report)
    assert report == before


def test_a_canary_waiting_for_a_person_is_not_replaced_by_another_run(world, models):
    s3, cluster = world
    candidate(s3, RUN_B, models[2], decision=None)
    assert canary(s3, cluster, image("a"))["outcome"] is None                 # RUN_A's canary waits
    calls = list(cluster.calls)
    report = canary(s3, cluster, image("c"), run_id=RUN_B)
    assert report["outcome"]["status"] == "refused" and RUN_A in report["outcome"]["reason"]
    assert "waits for a decision" in report["outcome"]["reason"] and cluster.calls == calls


def test_the_same_run_may_deploy_its_canary_again_after_a_crash(world):
    s3, cluster = world
    assert canary(s3, cluster, image("a"))["outcome"] is None
    assert canary(s3, cluster, image("a"))["outcome"] is None


def test_a_canary_scaled_to_zero_does_not_block_the_next_run(world, models):
    s3, cluster = world
    candidate(s3, RUN_B, models[2], decision=None)
    cluster.images[image("b")] = {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}
    deploy(s3, cluster, image("e"))                                           # crashes: rolled back, scaled to 0
    assert canary(s3, cluster, image("b"), run_id=RUN_B)["outcome"] is None


# --- what the smoke and traffic checks compare ---------------------------------------------------

@pytest.mark.parametrize("got, want, difference", [
    ({"class": "yes", "probabilities": {"no": 0.25, "yes": 0.75}}, {"class": "yes", "probabilities": {"no": 0.25, "yes": 0.75}}, 0.0),
    ({"class": "yes", "probabilities": {"no": 0.2, "yes": 0.8}}, {"class": "yes", "probabilities": {"no": 0.25, "yes": 0.75}}, 0.05),
    ({"class": "no", "probabilities": {"no": 0.25, "yes": 0.75}}, {"class": "yes", "probabilities": {"no": 0.25, "yes": 0.75}}, None),
    ({"class": "yes", "probabilities": {"yes": 1.0}}, {"class": "yes", "probabilities": {"no": 0.0, "yes": 1.0}}, None),
    ({"value": 110.0}, {"value": 100.0}, 0.1),
    ({"value": 0.5}, {"value": 0.0}, 0.5),
    ({"class": "yes"}, {"value": 1.0}, None),
    ("text", {"value": 1.0}, None),
])
def test_how_far_an_answer_is_from_the_recorded_output(got, want, difference):
    answer = release._difference(got, want)
    assert answer == pytest.approx(difference) if difference is not None else answer is None


def test_output_diff_needs_one_answer_per_record():
    want = [{"value": 1.0}, {"value": 2.0}]
    assert release._output_diff([{"value": 1.0}], want) is None and release._output_diff("x", want) is None
    assert release._output_diff([{"value": 1.0}, {"value": 2.0}], want) == 0.0


def test_a_canary_beside_a_stable_of_another_dataset(world, models):
    # The Service holds one model: the stable pods refuse the canary's records (422), which is
    # expected here and is counted apart; a canary of the same fields gets no such allowance.
    s3, cluster = world
    other = schema_of() | {"features": ["a", "b"], "numeric": ["a", "b"], "categorical": [], "nullable": [],
                           "categories": {}}
    candidate(s3, RUN_B, models[2], schema=other)
    cluster.images[image("b")] = {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT, "schema": other}
    cluster.apply(release.deployment_manifest(track="stable", replicas=3, image=image("b"), target={
        "run_id": RUN_B, "model": {"sha256": release._metadata(s3, RUN_B)["model"]["sha256"]}, "schema_sha256": "0" * 64},
        deployment_id=DEPLOYMENT, git_commit=COMMIT))
    report = canary(s3, cluster, image("a"))
    traffic = next(c for c in report["checks"] if c["check"] == "traffic")
    assert report["outcome"] is None and traffic["passed"], traffic
    assert traffic["details"]["refused_by_stable_other_schema"] == 18 and traffic["details"]["served"]["canary"] == 6


def test_a_422_from_a_stable_of_the_same_fields_fails_the_traffic_check(world):
    s3, cluster = world
    smoke = smoke_of(cluster.images[image("a")]["model_bytes"])
    deploy(s3, cluster, image("a"))
    broken = copy.deepcopy(smoke) | {"records": [{"wrong": 1.0}] * 6}
    assert release.check_traffic(cluster, broken)["passed"] is False


AGENTIC_RUN = "agentic-20261030T120000Z-abc123"


def test_a_run_of_either_pipeline_is_released_by_the_fixed_rule(world, models):
    # Phase 6 Block 1 (owner's decision): the release agent is gone; one rule for every run.
    s3, cluster = world
    candidate(s3, AGENTIC_RUN, models[1])
    report = deploy(s3, cluster, image("e"), run_id=AGENTIC_RUN)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert report["pipeline"] == "agentic" and report["decision"]["decided_by"] == "fixed_rules"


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


def test_manual_rollback_may_return_to_a_test_model(models):
    # A test model never gets an approval (it stays awaiting_approval), yet it may have served.
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1], decision=None, is_test=True)
    candidate(s3, RUN_B, models[2], decision=None, is_test=True)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[1], "git_commit": COMMIT},
                           image("b"): {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}})
    deploy(s3, cluster, image("a"), run_id=RUN_A)
    deploy(s3, cluster, image("b"), run_id=RUN_B)
    report = rollback(s3, cluster)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert report["after"]["stable"]["image"] == image("a")


def test_manual_rollback_refuses_an_unapproved_model_that_is_not_a_test(models):
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1])
    candidate(s3, RUN_B, models[2], decision=None)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[1], "git_commit": COMMIT},
                           image("b"): {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}})
    deploy(s3, cluster, image("b"), run_id=RUN_B)
    deploy(s3, cluster, image("a"), run_id=RUN_A)
    report = rollback(s3, cluster)
    assert report["outcome"]["status"] == "refused" and "is awaiting_approval" in report["outcome"]["reason"]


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
    assert env["MODEL_SCHEMA_SHA256"] == target["schema_sha256"] and len(target["schema_sha256"]) == 64
    assert container["image"] == image("a") and m["metadata"]["namespace"] == release.NAMESPACE
    assert pod["automountServiceAccountToken"] is False and pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"] == {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                            "capabilities": {"drop": ["ALL"]}}
    assert "limits" in container["resources"] and "hostPath" not in json.dumps(m)
    assert m["spec"]["selector"]["matchLabels"] == {"app": "model-api-1", "track": "canary"}
    with pytest.raises(ValueError, match="by digest|sha256"):
        release.deployment_manifest(track="canary", replicas=1, image="model-api-1:latest", target=target,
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
    monkeypatch.setattr(tasks, "s3_client", MemoryS3)
    requested = {"by": "tester", "via": "manual", "target": "production"}
    out = tasks.TASKS["release_failed"]({"deployment_id": DEPLOYMENT, "requested": requested,
                                         "reason": "image build or push failed: no space left"})["outputs"]
    assert out["report"]["requested"] == requested
    assert out["report"]["outcome"] == {"status": "failed", "reason": "image build or push failed: no space left"}


def test_write_report_may_repeat_when_the_step_runs_twice(world):
    s3, cluster = world
    report = deploy(s3, cluster, image("a"))
    release.write_report(s3, report)
    assert release.write_report(s3, report, repeat_ok=True)["key"] == f"deployments/{DEPLOYMENT}/report.json"


def test_the_smoke_sample_is_read_back_and_older_models_have_none(world, models):
    s3, _ = world
    assert release.load_smoke(s3, RUN_A) == smoke_of(models[1])
    candidate(s3, RUN_B, models[2], generic=False)
    assert release.load_smoke(s3, RUN_B) is None


def test_canary_rule_promotes_only_when_every_check_passed():
    ok = {"check": "smoke", "target": "pod", "passed": True, "summary": "fine"}
    bad = ok | {"passed": False, "summary": "scores differ"}
    promoted = release.canary_rule([ok, ok])
    assert promoted["decision"] == "promote" and promoted["decided_by"] == "fixed_rules"
    rolled = release.canary_rule([ok, bad])
    assert rolled["decision"] == "rollback" and "scores differ" in rolled["reason"]
    assert release.canary_rule([])["decision"] == "rollback"


# --- host side and the real cluster's HTTP client -----------------------------------------------

def test_host_side_mirrors_the_release_constants():
    assert host_release.REPOSITORY == release.REPOSITORY
    assert set(host_release.FAULTS) == release.FAULTS


def host_with(monkeypatch, s3):
    monkeypatch.setattr(tasks, "s3_client", lambda: s3)
    calls = []

    def release_task(task, inputs, timeout=900):
        calls.append(task)
        return tasks.TASKS[task](inputs)["outputs"]

    monkeypatch.setattr(host_release, "git_state", lambda: (COMMIT, False))
    monkeypatch.setattr(host_release, "check_services", lambda: None)
    monkeypatch.setattr(host_release, "release_task", release_task)
    return calls


def test_host_stops_at_a_refusal_without_building(monkeypatch):
    # Found live: the host looked for a key release_prepare never returns, and crashed
    # after the refusal had been stored.
    s3 = MemoryS3()
    calls = host_with(monkeypatch, s3)

    def must_not_build(*args, **kwargs):
        raise AssertionError("a refused release must not build an image")

    monkeypatch.setattr(host_release, "build_serving_image", must_not_build)
    with pytest.raises(PipelineError, match=f"release refused: run {RUN_A} is unknown"):
        host_release.prepare_image(RUN_A, "tester")
    assert calls == ["release_prepare"]
    [key] = s3.keys("reports")
    report = get_json(s3, "reports", key)[0]
    assert report["outcome"]["status"] == "refused" and report["requested"] == {"by": "tester", "via": "manual", "target": RUN_A}


def test_host_builds_the_image_a_run_needs(monkeypatch, models):
    s3 = MemoryS3()
    candidate(s3, AGENTIC_RUN, models[1], decision=None)
    host_with(monkeypatch, s3)
    built = []

    def build(target, model, schema, commit, fault, phases):
        built.append((target["run_id"], model, json.loads(schema), commit, fault))
        return image("a")

    monkeypatch.setattr(host_release, "build_serving_image", build)
    out = host_release.prepare_image(AGENTIC_RUN, "tester", "crash")
    assert built == [(AGENTIC_RUN, models[1], schema_of(), COMMIT, "crash")]
    assert out["image"] == {"ref": image("a"), "git_commit": COMMIT, "fault": "crash"} and out["phases"] == []
    assert out["deployment_id"].startswith("deploy-")


def test_host_refuses_a_dirty_tree_before_building(monkeypatch):
    calls = host_with(monkeypatch, MemoryS3())
    monkeypatch.setattr(host_release, "git_state", lambda: (COMMIT, True))
    with pytest.raises(PipelineError, match="uncommitted changes"):
        host_release.prepare_image(RUN_A, "tester")
    assert calls == []


def test_a_failed_build_is_reported_and_stops_the_run(monkeypatch, models):
    s3 = MemoryS3()
    candidate(s3, AGENTIC_RUN, models[1], decision=None)
    calls = host_with(monkeypatch, s3)

    def build(*args):
        raise PipelineError("no space left")

    monkeypatch.setattr(host_release, "build_serving_image", build)
    with pytest.raises(PipelineError, match="no space left"):
        host_release.prepare_image(AGENTIC_RUN, "tester")
    assert calls == ["release_prepare", "release_failed"]
    [key] = s3.keys("reports")
    assert get_json(s3, "reports", key)[0]["outcome"]["status"] == "failed"


@pytest.mark.parametrize("fault", [None, "crash"])
def test_serving_builds_are_repeatable(monkeypatch, fault):
    # Found in CI: the default provenance attestation carries build timestamps, so two builds
    # of the same model and commit got different digests and never compared "unchanged".
    model, schema = b"model bytes", b"{}"
    target = {"run_id": RUN_A, "model": {"sha256": hashlib.sha256(model).hexdigest()},
              "schema_sha256": hashlib.sha256(schema).hexdigest()}
    commands = []
    monkeypatch.setattr(host_release.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr(host_release, "pushed_digest", lambda tag: f"{release.REPOSITORY}@sha256:{'0' * 64}")
    host_release.build_serving_image(target, model, schema, COMMIT, fault, [])
    builds = [cmd for cmd in commands if cmd[:2] == ["docker", "build"]]
    assert len(builds) == (2 if fault else 1)
    assert all("--provenance=false" in cmd for cmd in builds)


def test_a_schema_that_is_not_the_recorded_one_is_never_built(monkeypatch):
    model = b"model bytes"
    target = {"run_id": RUN_A, "model": {"sha256": hashlib.sha256(model).hexdigest()}, "schema_sha256": "0" * 64}
    with pytest.raises(PipelineError, match="schema received"):
        host_release.build_serving_image(target, model, b"{}", COMMIT, None, [])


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
        return io.BytesIO(b'{"predictions": [0.25]}')

    monkeypatch.setattr(release.urllib.request, "urlopen", urlopen)
    return cluster, sent


def test_cluster_posts_json_through_the_api_server_proxy(http_cluster):
    # Found live: kubectl create --raw posts without a Content-Type, and the API refuses it.
    cluster, sent = http_cluster
    assert cluster.service_post("/predict", {"records": []}) == {"predictions": [0.25]}
    cluster.pod_get("model-api-1-canary-abc", "/ready")
    post, get = sent
    assert post.get_method() == "POST" and post.get_header("Content-type") == "application/json"
    assert json.loads(post.data) == {"records": []}
    assert post.full_url == ("http://127.0.0.1:1/api/v1/namespaces/model-serving/services/model-api-1:http"
                             "/proxy/predict")
    assert get.get_method() == "GET" and get.data is None
    assert get.full_url.endswith("/namespaces/model-serving/pods/model-api-1-canary-abc:8080/proxy/ready")


def test_cluster_http_errors_are_release_errors(http_cluster):
    cluster, _ = http_cluster
    with pytest.raises(release.KubeError, match="HTTP 403"):
        cluster.pod_get("model-api-1-abc", "/forbidden")
