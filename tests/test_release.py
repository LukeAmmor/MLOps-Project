"""Unit tests (no network, no cluster) for the release tools (tools/release.py) and the
classic release rule: approval checks and refusals, canary checks, promotion, automatic
and manual rollback, the deployment manifest and the deployment report. The cluster is
an in-memory fake of the credit-serving namespace with the calls release makes. Also the
host side (pipeline_classic/release.py) and the HTTP client of the real cluster."""
import argparse
import copy
import hashlib
import io
import json
import urllib.error

import pandas as pd
import pytest

from pipeline_classic import release as host_release
from pipeline_classic import rules, steps
from tests.fakes import MemoryS3, credit_table
from tools import registry, release
from tools.model_file import load_model, predict_scores
from tools.storage import get_json
from tools.training import dump_model, train

RUN_A = "classic-20261024T100000Z-aaaaaa"
RUN_B = "classic-20261024T110000Z-bbbbbb"
COMMIT = "c" * 40
DEPLOYMENT = "deploy-20261026T120000Z-0a0b0c"
REQUESTED = {"by": "tester", "via": "manual"}


def image(char: str) -> str:
    return f"{release.REPOSITORY}@sha256:{char * 64}"


@pytest.fixture(scope="module")
def models():
    return {seed: dump_model(train(credit_table(1200, seed=seed))[0]) for seed in (1, 2)}


def candidate(s3, run_id, model_bytes, *, gate_passed=True, decision="approve"):
    """A registered candidate; gate_passed=False stops it at the gate, decision=None leaves it awaiting."""
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes,
                                metadata={"pipeline": "classic", "author": "t", "git_commit": COMMIT,
                                          "dataset": {"id": "upload-01"}})
    registry.record_gate_decision(
        s3, run_id, gate_result={"stage": "qa", "passed": gate_passed, "gate_sha256": "g" * 64, "rules": []},
        decision={"decision": "request_approval" if gate_passed else "stop", "reason": "r", "details": {}},
        holdout={}, reports=[])
    if gate_passed and decision:
        registry.record_approval(s3, run_id, decision=decision, approver="Owner", reason="checked")


def decide(checks):
    return {"decided_by": rules.DECIDED_BY} | rules.after_canary_checks(checks)


class FakeCluster:
    """In-memory credit-serving namespace. Deployments keep revisions like Kubernetes
    (one ReplicaSet per template, renumbered when reused by an undo). Pods behave as
    their image says: images[ref] = {"kind", "model_bytes", "git_commit"}, kind one of
    good | wrong_scores (1 - p) | crash (never ready) | wrong_on_stable (good as canary)."""

    namespace = release.NAMESPACE

    def __init__(self, images: dict):
        self.images = images
        self.deployments: dict[str, dict] = {}
        self.calls: list[tuple] = []     # every change to the cluster, in order
        self._models, self._pods, self._turn = {}, {}, 0

    # -- state -----------------------------------------------------------------
    def _track(self, name):
        return next(t for t, n in release.TRACKS.items() if n == name)

    def _current(self, d):
        return next(rs for rs in d["replicasets"] if rs["template"] == d["spec"]["template"])

    def _image(self, d):
        return d["spec"]["template"]["spec"]["containers"][0]["image"]

    def _kind(self, d):
        kind = self.images[self._image(d)]["kind"]
        if kind == "wrong_on_stable":
            return "wrong_scores" if self._track(d["name"]) == "stable" else "good"
        return kind

    def _new_revision(self, d, template):
        d["replicasets"] = [rs for rs in d["replicasets"] if rs["template"] != template]
        number = max([rs["revision"] for rs in d["replicasets"]], default=0) + 1
        d["replicasets"].append({"revision": number, "template": copy.deepcopy(template),
                                 "change_cause": d["annotations"].get("kubernetes.io/change-cause")})

    # -- calls used by tools/release.py ----------------------------------------------
    def deployment(self, name):
        d = self.deployments.get(name)
        if d is None:
            return None
        want = d["spec"]["replicas"]
        ready = 0 if self._kind(d) == "crash" else want
        return {"metadata": {"name": name, "generation": d["generation"],
                             "annotations": {release.REVISION_ANNOTATION: str(self._current(d)["revision"])}},
                "spec": copy.deepcopy(d["spec"]),
                "status": {"observedGeneration": d["generation"], "replicas": want, "updatedReplicas": want,
                           "readyReplicas": ready, "availableReplicas": ready}}

    def apply(self, manifest):
        name = manifest["metadata"]["name"]
        d = self.deployments.setdefault(name, {"name": name, "generation": 0, "spec": None, "replicasets": []})
        d["annotations"] = manifest["metadata"]["annotations"]
        spec = copy.deepcopy(manifest["spec"])
        if d["spec"] is None or d["spec"]["template"] != spec["template"]:
            self._new_revision(d, spec["template"])
        d["spec"], d["generation"] = spec, d["generation"] + 1
        self.calls.append(("apply", name, spec["replicas"], self._image(d)))

    def scale(self, name, replicas):
        d = self.deployments[name]
        d["spec"]["replicas"], d["generation"] = replicas, d["generation"] + 1
        self.calls.append(("scale", name, replicas))

    def rollout_undo(self, name, revision):
        d = self.deployments[name]
        rs = next(rs for rs in d["replicasets"] if rs["revision"] == revision)
        d["spec"]["template"] = copy.deepcopy(rs["template"])
        self._new_revision(d, rs["template"])
        d["generation"] += 1
        self.calls.append(("undo", name, revision))

    def pods(self, track):
        d = self.deployments.get(release.TRACKS[track])
        if d is None:
            return []
        crash = self._kind(d) == "crash"
        revision = self._current(d)["revision"]
        pods = []
        for i in range(d["spec"]["replicas"]):
            name = f"{d['name']}-r{revision}-{i}"
            self._pods[name] = d
            status = {"conditions": [{"type": "Ready", "status": "False" if crash else "True"}],
                      "containerStatuses": [{"restartCount": 3 if crash else 0,
                                             "state": {"waiting": {"reason": "CrashLoopBackOff"}} if crash else {},
                                             "lastState": {"terminated": {"message": "deliberately broken"}}
                                             if crash else {}}]}
            pods.append({"metadata": {"name": name}, "spec": {"containers": [{"image": self._image(d)}]},
                         "status": status})
        return pods

    def replicasets(self, track):
        d = self.deployments.get(release.TRACKS[track])
        if d is None:
            return []
        current = self._current(d)
        return [{"metadata": {"annotations": {release.REVISION_ANNOTATION: str(rs["revision"]),
                                              "kubernetes.io/change-cause": rs["change_cause"]}},
                 "spec": {"template": rs["template"], "replicas": d["spec"]["replicas"] if rs is current else 0}}
                for rs in d["replicasets"]]

    def _answer(self, d, path, body, pod):
        if self._kind(d) == "crash":
            raise release.KubeError("Error from server (ServiceUnavailable)")
        ref = self._image(d)
        model_annotations = d["spec"]["template"]["metadata"]["annotations"]
        info = {"model": {"run_id": model_annotations[release.ANNOTATION_RUN],
                          "sha256": model_annotations[release.ANNOTATION_SHA]},
                "served_by": {"pod": pod, "track": self._track(d["name"])},
                "image": {"git_commit": self.images[ref]["git_commit"]}}
        if path == "/ready":
            return {"status": "ready"} | info
        model = self._models.setdefault(ref, load_model(self.images[ref]["model_bytes"]))
        scores = [float(s) for s in predict_scores(model, pd.DataFrame(body["rows"]).astype("int64"))]
        if self._kind(d) == "wrong_scores":
            scores = [1.0 - s for s in scores]
        return {"scores": scores} | info

    def pod_get(self, pod, path):
        return self._answer(self._pods[pod], path, None, pod)

    def pod_post(self, pod, path, body):
        return self._answer(self._pods[pod], path, body, pod)

    def service_post(self, path, body):
        ready = [(p["metadata"]["name"], self.deployments[release.TRACKS[t]]) for t in release.TRACKS
                 for p in self.pods(t) if p["status"]["conditions"][0]["status"] == "True"]
        name, d = ready[self._turn % len(ready)]
        self._turn += 1
        return self._answer(d, path, body, name)


@pytest.fixture
def world(models):
    """Registry with RUN_A approved (production) and the cluster's images:
    a, c: good images of RUN_A; w: wrong scores; x: crashes; s: wrong once promoted."""
    s3 = MemoryS3()
    candidate(s3, RUN_A, models[1])
    images = {image(ch): {"kind": kind, "model_bytes": models[1], "git_commit": COMMIT}
              for ch, kind in (("a", "good"), ("c", "good"), ("d", "wrong_scores"), ("e", "crash"),
                               ("f", "wrong_on_stable"))}
    return s3, FakeCluster(images)


def deploy(s3, cluster, ref, run_id=None, **kwargs):
    return release.deploy(s3, cluster, deployment_id=DEPLOYMENT, run_id=run_id,
                          image={"ref": ref, "git_commit": COMMIT, "fault": None},
                          requested=REQUESTED | {"target": run_id or "production"},
                          decide=decide, sleep=lambda _: None, **kwargs)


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
    assert not ready["passed"] and "CrashLoopBackOff" in ready["summary"] and "deliberately broken" in ready["summary"]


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
                            decide=lambda checks: {"decision": "ship it", "reason": "looks fine"},
                            sleep=lambda _: None)
    assert report["outcome"]["status"] == "failed"
    assert cluster.calls[-1] == ("scale", release.CANARY, 0)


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

    def release_stage(stage, inputs, timeout=900):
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
