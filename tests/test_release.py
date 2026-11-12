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
import sys
import urllib.error

import pytest

from host import release as host_release
from host.containers import PipelineError
from pipeline import tasks
from tests.fakes import COMMIT, FAMILY, FakeCluster, MemoryS3, candidate, image, schema_of, small_model_bytes, smoke_of
from tools import release
from tools.storage import get_json

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"
RUN_C = "agentic-20261109T120000Z-cccccc"
RUN_D = "agentic-20261109T120001Z-dddddd"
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


def manifest(track, replicas, ref, run_id, endpoint=release.ENDPOINTS[0], family=FAMILY):
    return release.deployment_manifest(endpoint=endpoint, family=family, track=track, replicas=replicas, image=ref,
                                       target={"run_id": run_id, "model": {"sha256": "a" * 64}, "schema_sha256": "0" * 64},
                                       deployment_id=DEPLOYMENT, git_commit=COMMIT)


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
    assert [c for c in cluster.calls] == [("apply", release.ENDPOINTS[0].canary, 1, image("a"))]   # only the canary
    assert release.ENDPOINTS[0].stable not in cluster.deployments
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
    assert ("apply", release.ENDPOINTS[0].stable, 3, ref) not in cluster.calls  # never promoted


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
    assert ("undo", release.ENDPOINTS[0].stable, 1) in cluster.calls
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
    assert cluster.calls[-1] == ("scale", release.ENDPOINTS[0].canary, 0)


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
    assert asked["cluster_calls"][-1] == ("scale", release.ENDPOINTS[0].canary, 0)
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
    assert ("apply", release.ENDPOINTS[0].stable, 3, image("d")) not in cluster.calls
    assert report["after"]["canary"]["replicas"] == 0 and report["after"]["stable"]["image"] == image("a")


def test_the_checks_are_a_floor_for_the_persons_decision_too(world):
    s3, cluster = world
    report = canary(s3, cluster, image("a"))
    report["checks"][1]["passed"] = False                # however a failed check got into an open report
    finished = conclude(s3, cluster, report)
    assert finished["outcome"]["status"] == "failed" and "promote after a failed check" in finished["outcome"]["reason"]
    assert ("apply", release.ENDPOINTS[0].stable, 3, image("a")) not in cluster.calls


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


YES, NO = {"class": "yes", "probabilities": {"no": 0.25, "yes": 0.75}}, {"class": "no", "probabilities": {"no": 0.75, "yes": 0.25}}


@pytest.mark.parametrize("got, want, words", [
    ([NO, NO, NO, NO, YES, YES], [YES] * 6, "4 of 6 answers give another class"),
    ([{"class": "yes", "probabilities": {"no": 0.2, "yes": 0.8}}, YES], [YES, YES],
     "1 of 2 answers give the recorded class with probabilities off by up to 0.05"),
    ([NO, {"class": "yes"}], [YES, YES], "1 of 2 answers give another class; 1 of 2 answers are not in the recorded form"),
    ([{"value": 112.5}, {"value": 0.5}, {"value": 3.0}], [{"value": 100.0}, {"value": 0.0}, {"value": 3.0}],
     "2 of 3 values differ, the largest by 12.5 (recorded 100, answered 112.5)"),
    ([{"value": 1.0}], [{"value": 1.0}, {"value": 2.0}], "1 answers for 2 records"),
    (None, [YES], "the pod's answer holds no list of predictions"),
])
def test_a_failed_smoke_check_says_how_the_answers_differ(got, want, words):
    assert release.mismatch_words(got, want) == words


def test_the_wrong_scores_canary_is_reported_in_plain_words(world):
    # The live failing-canary run (2026-11-10) read "(max diff None)": a reversed probability gives another class.
    s3, cluster = world
    deploy(s3, cluster, image("a"))
    smoke = next(c for c in deploy(s3, cluster, image("d"))["checks"] if c["check"] == "smoke")
    rows = smoke["details"]["rows"]
    assert smoke["summary"] == f"answers differ from the recorded outputs: {rows} of {rows} answers give another class"
    assert "None" not in smoke["summary"]


def test_output_diff_needs_one_answer_per_record():
    want = [{"value": 1.0}, {"value": 2.0}]
    assert release._output_diff([{"value": 1.0}], want) is None and release._output_diff("x", want) is None
    assert release._output_diff([{"value": 1.0}, {"value": 2.0}], want) == 0.0


def test_a_stable_that_refuses_the_records_is_counted_apart(world, models):
    # A model of the same family may refuse an empty value the canary accepts (a 422 from the stable
    # pods): counted apart; a canary of the same fields gets no such allowance (next test).
    s3, cluster = world
    other = schema_of() | {"features": ["a", "b"], "numeric": ["a", "b"], "categorical": [], "nullable": [],
                           "categories": {}}
    cluster.images[image("b")] = {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT, "schema": other}
    for track, ref, replicas in (("stable", image("b"), 3), ("canary", image("a"), 1)):
        cluster.apply(manifest(track, replicas, ref, RUN_A))
    traffic = release.check_traffic(cluster, smoke_of(models[1]), other_schema=True)
    assert traffic["passed"], traffic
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

def rollback(s3, cluster, family=FAMILY):
    return release.rollback(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED | {"reason": "demo"},
                            family=family, sleep=lambda _: None)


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
    assert "no endpoint serves a family named" in rollback(s3, cluster)["outcome"]["reason"]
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
        release.rollback(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED, family=FAMILY, sleep=lambda _: None)


# --- manifest, report, rule --------------------------------------------------------------------

def test_deployment_manifest_runs_only_the_registry_model_locked_down(world):
    s3, _ = world
    target, _ = release.resolve_target(s3, RUN_A)
    m = release.deployment_manifest(endpoint=release.ENDPOINTS[1], family="churn", track="canary", replicas=1,
                                    image=image("a"), target=target, deployment_id=DEPLOYMENT, git_commit=COMMIT)
    pod = m["spec"]["template"]["spec"]
    container = pod["containers"][0]
    env = {e["name"]: e.get("value") for e in container["env"]}
    assert env["MODEL_SHA256"] == target["model"]["sha256"] and env["MODEL_RUN_ID"] == RUN_A
    assert env["MODEL_FAMILY"] == "churn" and m["metadata"]["name"] == "model-api-2-canary"
    assert m["spec"]["selector"]["matchLabels"] == {"app": "model-api-2", "track": "canary"}
    assert env["MODEL_SCHEMA_SHA256"] == target["schema_sha256"] and len(target["schema_sha256"]) == 64
    assert container["image"] == image("a") and m["metadata"]["namespace"] == release.NAMESPACE
    assert pod["automountServiceAccountToken"] is False and pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"] == {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                            "capabilities": {"drop": ["ALL"]}}
    assert "limits" in container["resources"] and "hostPath" not in json.dumps(m)
    with pytest.raises(ValueError, match="by digest|sha256"):
        release.deployment_manifest(endpoint=release.ENDPOINTS[0], family="churn", track="canary", replicas=1,
                                    image="model-api-1:latest", target=target, deployment_id=DEPLOYMENT, git_commit=COMMIT)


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
    assert report["schema_version"] == 3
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
    monkeypatch.setattr(release, "KubectlCluster", lambda: FakeCluster({}))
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
    cluster._proxy["url"] = "http://127.0.0.1:1"  # as if kubectl proxy were running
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


# --- one endpoint per family ------------------------------------------------------------------

OTHER_FIELDS = schema_of() | {"features": ["a", "b"], "numeric": ["a", "b"], "categorical": [], "nullable": [],
                              "categories": {}}
FIRST, SECOND, THIRD = release.ENDPOINTS


@pytest.fixture
def families(models):
    """RUN_A serving as family churn on the first endpoint; a candidate RUN_B to place."""
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1])
    images = {image(ch): {"kind": kind, "model_bytes": models[1], "git_commit": COMMIT}
              for ch, kind in (("a", "good"), ("c", "good"), ("e", "crash"))}
    images[image("b")] = {"kind": "good", "model_bytes": models[2], "git_commit": COMMIT}   # answers the smoke sample
    cluster = FakeCluster(images)
    deploy(s3, cluster, image("a"))
    return s3, cluster, models


def other_candidate(s3, models, run_id=RUN_B, schema=OTHER_FIELDS, dataset="credit"):
    candidate(s3, run_id, models[2], schema=schema, decision=None, dataset=dataset)


def test_the_three_endpoints_are_the_prepared_addresses():
    assert [(e.service, e.stable, e.canary, e.address) for e in release.ENDPOINTS] == [
        ("model-api-1", "model-api-1", "model-api-1-canary", "localhost:8080"),
        ("model-api-2", "model-api-2", "model-api-2-canary", "localhost:8081"),
        ("model-api-3", "model-api-3", "model-api-3-canary", "localhost:8082")]


def test_a_first_deployment_takes_the_first_endpoint_as_a_new_family(models):
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1], decision=None, dataset="breast.cancer")
    placed = release.place(s3, FakeCluster({}), RUN_A)
    assert placed["kind"] == "new" and placed["number"] == 1 and placed["family"] == "breast-cancer"
    assert release.placement_words(placed) == "New endpoint for family breast-cancer (localhost:8080)."


def test_a_retrain_of_the_same_contract_is_a_canary_beside_what_is_serving(families):
    s3, cluster, models = families
    candidate(s3, RUN_B, models[2], decision=None)
    placed = release.place(s3, cluster, RUN_B)
    assert (placed["kind"], placed["number"], placed["family"], placed["beside"]) == ("canary", 1, "churn", RUN_A)
    assert release.placement_words(placed) == f"Canary beside {RUN_A} (family churn, localhost:8080)."


def test_other_fields_go_to_a_new_endpoint_and_say_why(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    placed = release.place(s3, cluster, RUN_B)
    assert (placed["kind"], placed["number"], placed["family"], placed["beside"]) == ("new", 2, "credit", None)
    assert placed["others"] == [{"family": "churn", "address": "localhost:8080",
                                 "why": "its fields differ: without amount, city, visits, with a, b added"}]


def test_the_same_dataset_with_other_fields_is_a_new_family_numbered(families):
    s3, cluster, models = families
    other_candidate(s3, models, dataset="churn")
    placed = release.place(s3, cluster, RUN_B)
    assert (placed["kind"], placed["number"], placed["family"]) == ("new", 2, "churn-2")


def test_a_model_that_refuses_an_accepted_empty_value_is_a_new_family(families):
    s3, cluster, models = families
    other_candidate(s3, models, schema=schema_of() | {"nullable": ["visits"]}, dataset="churn")
    placed = release.place(s3, cluster, RUN_B)
    assert (placed["kind"], placed["family"]) == ("new", "churn-2")
    assert placed["others"][0]["why"] == "it refuses empty values the current model accepts: city"


def test_a_model_that_accepts_more_empty_values_stays_in_the_family(models):
    s3 = MemoryS3()
    strict = schema_of() | {"nullable": ["visits"]}
    candidate(s3, RUN_A, models[1], schema=strict)
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[1], "git_commit": COMMIT, "schema": strict}})
    deploy(s3, cluster, image("a"))
    candidate(s3, RUN_B, models[2], decision=None)
    assert release.place(s3, cluster, RUN_B)["kind"] == "canary"


def test_a_new_family_is_deployed_alone_on_its_endpoint_and_promoted_there(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    before = list(cluster.calls)
    report = canary(s3, cluster, image("b"), run_id=RUN_B)
    assert report["outcome"] is None and report["endpoint"]["kind"] == "new"
    assert cluster.calls[len(before):] == [("apply", SECOND.canary, 1, image("b"))]
    traffic = next(c for c in report["checks"] if c["check"] == "traffic")
    assert traffic["target"] == SECOND.service and traffic["details"]["served"]["canary"] == release.TRAFFIC_REQUESTS
    finished = conclude(s3, cluster, report)
    assert finished["outcome"]["status"] == "promoted" and finished["after"]["stable"]["family"] == "credit"
    assert cluster.calls[-2:] == [("apply", SECOND.stable, release.STABLE_REPLICAS, image("b")), ("scale", SECOND.canary, 0)]
    assert release.cluster_state(cluster.on(FIRST))["stable"]["model_run_id"] == RUN_A   # the old family stays live


def test_a_new_family_that_fails_a_check_leaves_its_endpoint_empty(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    report = canary(s3, cluster, image("e"), run_id=RUN_B)
    assert report["outcome"]["status"] == "rolled_back" and cluster.calls[-1] == ("scale", SECOND.canary, 0)
    assert release.cluster_state(cluster.on(FIRST))["stable"]["model_run_id"] == RUN_A


def test_a_person_can_refuse_a_new_family_and_its_endpoint_stays_free(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    report = conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_B), REFUSE)
    assert report["outcome"]["status"] == "rolled_back" and cluster.calls[-1] == ("scale", SECOND.canary, 0)
    assert release.place(s3, cluster, RUN_B)["number"] == 2   # still free


def test_a_waiting_canary_blocks_its_own_family_only(families):
    s3, cluster, models = families
    candidate(s3, RUN_C, models[2], decision=None)
    assert canary(s3, cluster, image("b"), run_id=RUN_C)["outcome"] is None   # waits beside family churn
    candidate(s3, RUN_B, models[2], decision=None)
    refused = canary(s3, cluster, image("a"), run_id=RUN_B)
    assert refused["outcome"]["status"] == "refused" and "waits for a decision" in refused["outcome"]["reason"]
    other_candidate(s3, models, run_id=RUN_D)
    assert canary(s3, cluster, image("b"), run_id=RUN_D)["outcome"] is None   # another family goes ahead


def test_the_person_is_told_what_will_happen_and_a_change_is_refused(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    told = release.place(s3, cluster, RUN_B)
    assert canary(s3, cluster, image("b"), run_id=RUN_B, placement=told | {"others": ["ignored"]})["outcome"] is None
    candidate(s3, RUN_C, models[2], schema=OTHER_FIELDS, decision=None, dataset="credit")
    told_new = told | {"number": 3}
    refused = canary(s3, cluster, image("b"), run_id=RUN_C, placement=told_new)
    assert refused["outcome"]["status"] == "refused" and "changed since" in refused["outcome"]["reason"]


def test_when_every_endpoint_serves_another_family_the_release_is_refused(families):
    s3, cluster, models = families
    for endpoint, name, run in ((SECOND, "b-family", "b"), (THIRD, "c-family", "c")):
        cluster.on(endpoint).apply(manifest("stable", 3, image(run), RUN_A, endpoint=endpoint, family=name))
    other_candidate(s3, models, schema=OTHER_FIELDS | {"target": "another"})
    with pytest.raises(release.ReleaseRefused, match="all 3 endpoints serve another family .* retire one"):
        release.place(s3, cluster, RUN_B)
    with pytest.raises(release.ReleaseRefused, match="retire one"):
        release.prepared(s3, RUN_B, cluster)


# --- operators, per family ----------------------------------------------------------------------

def retire(s3, cluster, family=FAMILY, reason="demo over"):
    return release.retire(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED | {"reason": reason}, family=family)


def two_families(families):
    s3, cluster, models = families
    other_candidate(s3, models)
    conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_B))
    return s3, cluster, models


def test_rollback_touches_only_the_family_it_names(families):
    s3, cluster, models = two_families(families)
    deploy(s3, cluster, image("c"))   # second version of churn
    report = rollback(s3, cluster)
    assert report["outcome"]["status"] == "rolled_back" and report["endpoint"]["number"] == 1
    assert release.cluster_state(cluster.on(SECOND))["stable"]["model_run_id"] == RUN_B


def test_rollback_of_a_family_nothing_serves_is_refused(families):
    s3, cluster, _ = families
    report = rollback(s3, cluster, family="unknown")
    assert report["outcome"]["status"] == "refused" and "no endpoint serves a family named" in report["outcome"]["reason"]
    assert report["endpoint"] is None


def test_status_lists_every_endpoint_or_one_family(families):
    s3, cluster, models = two_families(families)
    everything = release.status(cluster)
    assert [(e["endpoint"], e["address"], e["family"]) for e in everything["endpoints"]] == [
        (1, "localhost:8080", "churn"), (2, "localhost:8081", "credit"), (3, "localhost:8082", None)]
    assert everything["endpoints"][1]["stable"]["model_run_id"] == RUN_B
    assert len(everything["endpoints"][1]["pods"]) == release.STABLE_REPLICAS
    assert [e["endpoint"] for e in release.status(cluster, "credit")["endpoints"]] == [2]
    assert release.status(cluster, "nothing")["endpoints"] == []


def test_a_family_is_retired_by_scaling_its_endpoint_to_0(families):
    s3, cluster, models = two_families(families)
    report = retire(s3, cluster, "credit")
    assert report["outcome"]["status"] == "retired" and "localhost:8081 is free" in report["outcome"]["reason"]
    assert cluster.calls[-1] == ("scale", SECOND.stable, 0) and report["kind"] == "retire"
    assert report["after"]["stable"]["replicas"] == 0
    assert release.cluster_state(cluster.on(FIRST))["stable"]["replicas"] == release.STABLE_REPLICAS
    release.validate_report(report)


def test_retiring_needs_a_reason(families):
    s3, cluster, _ = families
    with pytest.raises(ValueError, match="needs a reason"):
        retire(s3, cluster, reason=" ")


def test_retiring_a_family_nothing_serves_is_refused(families):
    s3, cluster, _ = families
    assert retire(s3, cluster, "unknown")["outcome"]["status"] == "refused"


def test_a_family_with_a_waiting_canary_cannot_be_retired(families):
    s3, cluster, models = families
    candidate(s3, RUN_C, models[2], decision=None)
    assert canary(s3, cluster, image("b"), run_id=RUN_C)["outcome"] is None
    report = retire(s3, cluster)
    assert report["outcome"]["status"] == "refused" and "waits for a decision" in report["outcome"]["reason"]
    assert release.cluster_state(cluster)["stable"]["replicas"] == release.STABLE_REPLICAS


def test_a_retired_endpoint_is_free_and_counts_as_empty(families):
    s3, cluster, models = two_families(families)
    retire(s3, cluster, "credit")
    candidate(s3, RUN_C, models[2], schema=OTHER_FIELDS | {"target": "another"}, decision=None, dataset="third")
    placed = release.place(s3, cluster, RUN_C)
    assert (placed["kind"], placed["number"], placed["family"]) == ("new", 2, "third")
    # refused by a person: nothing to return to, and the checks do not look for pods that were retired
    report = conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_C), REFUSE)
    assert report["outcome"]["status"] == "rolled_back" and report["checks"][-1]["check"] == "traffic"


def test_a_retired_family_that_comes_back_keeps_its_name(models):
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1], family="churn-renamed")   # production pointer of the family
    cluster = FakeCluster({image("a"): {"kind": "good", "model_bytes": models[1], "git_commit": COMMIT}})
    assert release.place(s3, cluster, RUN_A)["family"] == "churn-renamed"


def test_rollback_will_not_return_to_another_familys_revision(families):
    s3, cluster, models = two_families(families)
    retire(s3, cluster, "credit")
    candidate(s3, RUN_C, models[2], schema=OTHER_FIELDS | {"target": "another"}, dataset="third")
    conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_C))
    report = rollback(s3, cluster, family="third")
    assert report["outcome"]["status"] == "refused" and "served another family (credit)" in report["outcome"]["reason"]


# --- restore (the demo reset) -------------------------------------------------------------------

def restore(s3, cluster, number, family, run_id, reason="demo reset"):
    return release.restore(s3, cluster, deployment_id=DEPLOYMENT, requested=REQUESTED | {"reason": reason},
                           endpoint_number=number, family=family, run_id=run_id, sleep=lambda _: None)


def test_restore_goes_back_several_revisions_to_the_model_it_names(families):
    s3, cluster, models = families
    candidate(s3, RUN_C, models[2])
    candidate(s3, RUN_D, models[1])
    deploy(s3, cluster, image("b"), run_id=RUN_C)
    deploy(s3, cluster, image("c"), run_id=RUN_D)
    report = restore(s3, cluster, 1, FAMILY, RUN_A)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert report["kind"] == "rollback" and report["decision"]["details"] == {"to_run": RUN_A}
    after = report["after"]["stable"]
    assert (after["model_run_id"], after["image"], after["replicas"]) == (RUN_A, image("a"), release.STABLE_REPLICAS)
    assert all(c["passed"] for c in report["checks"]) and report["checks"][-1]["check"] == "smoke"
    release.validate_report(report)
    # a second reset finds nothing to do
    again = restore(s3, cluster, 1, FAMILY, RUN_A)
    assert again["outcome"]["status"] == "unchanged" and again["phases"][-1]["phase"] == "resolve"


def credit_family(families):
    """churn on the first endpoint, an approved credit family on the second."""
    s3, cluster, models = families
    candidate(s3, RUN_B, models[2], schema=OTHER_FIELDS, dataset="credit", family="credit")
    conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_B))
    return s3, cluster, models


def test_restore_brings_a_retired_family_back_on_its_endpoint(families):
    s3, cluster, models = credit_family(families)
    retire(s3, cluster, "credit")
    calls = len(cluster.calls)
    report = restore(s3, cluster, 2, "credit", RUN_B)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert cluster.calls[calls:] == [("scale", SECOND.stable, release.STABLE_REPLICAS)]   # the template was kept
    assert report["after"]["stable"]["ready_replicas"] == release.STABLE_REPLICAS
    assert release.status(cluster, "credit")["endpoints"][0]["endpoint"] == 2


def test_restore_refuses_an_endpoint_that_serves_another_family(families):
    s3, cluster, models = credit_family(families)
    report = restore(s3, cluster, 1, "credit", RUN_B)
    assert report["outcome"]["status"] == "refused" and "serves family churn: retire it first" in report["outcome"]["reason"]


def test_after_retiring_the_family_that_took_its_place_a_family_comes_back(families):
    s3, cluster, models = credit_family(families)
    retire(s3, cluster, "credit")
    candidate(s3, RUN_C, models[2], schema=OTHER_FIELDS | {"target": "another"}, dataset="third", family="third")
    conclude(s3, cluster, canary(s3, cluster, image("b"), run_id=RUN_C))
    assert release.status(cluster, "third")["endpoints"][0]["endpoint"] == 2
    retire(s3, cluster, "third")
    wrong = restore(s3, cluster, 2, "third", RUN_B)
    assert wrong["outcome"]["status"] == "refused" and "served family credit, not third" in wrong["outcome"]["reason"]
    report = restore(s3, cluster, 2, "credit", RUN_B)
    assert report["outcome"]["status"] == "rolled_back", report["outcome"]
    assert release.cluster_state(cluster.on(SECOND))["stable"]["model_run_id"] == RUN_B


def test_restore_refuses_a_model_no_kept_revision_runs(families):
    s3, cluster, models = families
    candidate(s3, RUN_C, models[2])
    report = restore(s3, cluster, 1, FAMILY, RUN_C)
    assert report["outcome"]["status"] == "refused" and "start a run on its dataset again" in report["outcome"]["reason"]


def test_restore_waits_for_a_canary_that_waits_for_a_person(families):
    s3, cluster, models = families
    candidate(s3, RUN_C, models[2])
    candidate(s3, RUN_D, models[1], decision=None)
    deploy(s3, cluster, image("b"), run_id=RUN_C)
    assert canary(s3, cluster, image("c"), run_id=RUN_D)["outcome"] is None
    report = restore(s3, cluster, 1, FAMILY, RUN_A)
    assert report["outcome"]["status"] == "refused" and "waits for a decision" in report["outcome"]["reason"]
    assert release.cluster_state(cluster)["stable"]["model_run_id"] == RUN_C


def test_restore_needs_a_reason(families):
    s3, cluster, _ = families
    with pytest.raises(ValueError, match="needs a reason"):
        restore(s3, cluster, 1, FAMILY, RUN_A, reason=" ")


# --- the operators' commands (host/release.py) ----------------------------------------------------

@pytest.mark.parametrize("command, task, code", [("rollback", "release_rollback", 0), ("retire", "release_retire", 0)])
def test_the_operators_commands_name_a_family_and_a_reason(monkeypatch, command, task, code):
    sent = {}

    def release_task(name, inputs, timeout=900):
        sent.update(task=name, inputs=inputs)
        status = {"release_rollback": "rolled_back", "release_retire": "retired"}[name]
        return {"report": {"deployment_id": DEPLOYMENT, "kind": command, "outcome": {"status": status, "reason": "r"},
                           "endpoint": {"family": "churn", "address": "localhost:8080"}, "checks": [],
                           "requested": REQUESTED}, "report_ref": {}}

    monkeypatch.setattr(host_release, "release_task", release_task)
    monkeypatch.setattr(host_release, "check_services", lambda: None)
    monkeypatch.setattr(host_release, "announce", lambda *_: None)
    monkeypatch.setattr(host_release, "trigger", lambda by: {"by": "tester", "via": "manual"})
    monkeypatch.setattr(sys, "argv", ["host.release", command, "--family", "churn", "--reason", "because"])
    assert host_release.main() == code
    assert sent["task"] == task and sent["inputs"]["family"] == "churn" and sent["inputs"]["requested"]["reason"] == "because"


def test_the_restore_command_names_the_endpoint_and_the_run(monkeypatch):
    sent = {}

    def release_task(name, inputs, timeout=900):
        sent.update(task=name, inputs=inputs)
        return {"report": {"deployment_id": DEPLOYMENT, "kind": "rollback", "outcome": {"status": "unchanged", "reason": "r"},
                           "endpoint": {"family": "churn", "address": "localhost:8080"}, "checks": [],
                           "requested": REQUESTED}, "report_ref": {}}

    monkeypatch.setattr(host_release, "release_task", release_task)
    monkeypatch.setattr(host_release, "check_services", lambda: None)
    monkeypatch.setattr(host_release, "announce", lambda *_: None)
    monkeypatch.setattr(host_release, "trigger", lambda by: {"by": "tester", "via": "manual"})
    monkeypatch.setattr(sys, "argv", ["host.release", "restore", "--endpoint", "1", "--family", "churn", "--run", RUN_A,
                                      "--reason", "demo reset"])
    assert host_release.main() == 0
    assert sent["task"] == "release_restore"
    assert (sent["inputs"]["endpoint"], sent["inputs"]["run_id"], sent["inputs"]["family"]) == (1, RUN_A, "churn")


def test_status_can_name_one_family(monkeypatch, capsys):
    monkeypatch.setattr(host_release, "release_task", lambda name, inputs, timeout: {"asked": inputs})
    monkeypatch.setattr(sys, "argv", ["host.release", "status", "--family", "churn"])
    assert host_release.main() == 0 and json.loads(capsys.readouterr().out) == {"asked": {"family": "churn"}}


@pytest.mark.parametrize("command", ["rollback", "retire"])
def test_the_operators_commands_refuse_to_run_without_a_family(monkeypatch, command):
    monkeypatch.setattr(sys, "argv", ["host.release", command, "--reason", "because"])
    with pytest.raises(SystemExit):
        host_release.main()


def test_a_retired_family_is_announced():
    from host import notify

    report = {"deployment_id": DEPLOYMENT, "kind": "retire", "outcome": {"status": "retired", "reason": "demo over"},
              "requested": REQUESTED | {"reason": "demo over"}, "endpoint": {"family": "churn", "address": "localhost:8080"},
              "checks": [], "after": None}
    message = notify.release_message(report)
    assert "**Family retired**" in message and "Family churn on localhost:8080" in message
