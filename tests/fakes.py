"""Test doubles shared by the unit tests (no network): an in-memory S3, a synthetic table
shaped like the canonical UCI table, with a learnable signal, and an in-memory cluster with
registry helpers for the release tests (tests/test_release.py, tests/test_release_agent.py)."""
import copy
import io

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from experiments.prepare_datasets import CANONICAL_COLUMNS
from tools import registry, release
from tools.data import SENSITIVE, TARGET
from tools.model_file import load_model, predict_scores


class MemoryS3:
    """In-memory versioned bucket store with the calls the storage helpers use."""

    def __init__(self, readable: bool = True):
        self.versions: dict[tuple[str, str], list[dict]] = {}
        self.readable = readable  # False = write-only identity (HeadObject denied)

    def head_object(self, Bucket, Key):
        if not self.readable:
            raise ClientError({"Error": {"Code": "403"}}, "HeadObject")
        if (Bucket, Key) not in self.versions:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        latest = self.versions[(Bucket, Key)][-1]
        return {"VersionId": latest["VersionId"], "Metadata": dict(latest["Metadata"])}

    def put_object(self, Bucket, Key, Body, Metadata, ContentType=None, IfNoneMatch=None):
        if IfNoneMatch == "*" and (Bucket, Key) in self.versions:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        history = self.versions.setdefault((Bucket, Key), [])
        history.append({"VersionId": str(len(history) + 1), "Body": Body, "Metadata": dict(Metadata),
                        "ContentType": ContentType})
        return {"VersionId": history[-1]["VersionId"]}

    def get_object(self, Bucket, Key, VersionId=None):
        if (Bucket, Key) not in self.versions:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        history = self.versions[(Bucket, Key)]
        v = next(v for v in history if v["VersionId"] == VersionId) if VersionId else history[-1]
        return {"Body": io.BytesIO(v["Body"]), "Metadata": dict(v["Metadata"]), "VersionId": v["VersionId"]}

    def keys(self, bucket: str) -> list[str]:
        return sorted(k for b, k in self.versions if b == bucket)

    def get_paginator(self, operation):
        assert operation == "list_objects_v2", operation
        store = self

        class Paginator:  # one page: enough for tests
            def paginate(self, Bucket, Prefix=""):
                yield {"Contents": [{"Key": k} for k in store.keys(Bucket) if k.startswith(Prefix)]}

        return Paginator()


def credit_table(n: int = 3000, seed: int = 0, male_share: float = 0.4) -> pd.DataFrame:
    """Canonical schema and codes; default risk rises with the most recent repayment
    delay (pay_1) and falls with the credit limit, as in the real data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 100_000, n) for c in CANONICAL_COLUMNS})
    df["id"] = np.arange(1, n + 1)
    df["limit_bal"] = rng.integers(10_000, 800_000, n)
    df["age"] = rng.integers(21, 79, n)
    df["education"] = rng.integers(0, 7, n)
    df["marriage"] = rng.integers(0, 4, n)
    for i in range(1, 7):
        df[f"pay_{i}"] = rng.choice([-2, -1, 0, 1, 2, 3], n, p=[0.15, 0.2, 0.45, 0.1, 0.07, 0.03])
    df[SENSITIVE] = rng.choice([1, 2], n, p=[male_share, 1 - male_share])
    logit = -1.1 + 1.4 * df["pay_1"].clip(-1, 3) - 1.5e-6 * df["limit_bal"] + rng.normal(0, 0.5, n)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[CANONICAL_COLUMNS].astype("int64")


QA_RUN_ID = "agentic-20261030T120000Z-abc123"
PRODUCTION_RUN_ID = "classic-20261024T100000Z-aaaaaa"


def qa_evaluation(train_df: pd.DataFrame, gate: dict, run_id: str = QA_RUN_ID, production: bool = True):
    """(evaluation, QA gate result) for a candidate trained on `train_df`, computed by the QA
    stage's own code (pipeline_classic.steps.evaluate_candidate) in an in-memory store:
    synthetic holdout and reference tables and, if `production`, a production model
    trained on a clean table."""
    from pipeline_classic.steps import evaluate_candidate
    from tools import data, registry
    from tools.datasets import to_parquet_bytes
    from tools.storage import put_versioned
    from tools.training import dump_model, train

    s3 = MemoryS3()
    for name, df in (("canonical", credit_table(3000, seed=7)), ("holdout", credit_table(1200, seed=8))):
        put_versioned(s3, data.REFERENCE_BUCKET, data.REFERENCE_KEYS[name], to_parquet_bytes(df))
    processed = data.store_clean(s3, "upload-01", train_df.dropna().astype("int64"), "u" * 64)
    metadata = {"pipeline": "agentic", "author": "tester", "git_commit": "f" * 40,
                "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": processed}}
    if production:
        clean = credit_table(2000, seed=3)
        registry.register_candidate(s3, run_id=PRODUCTION_RUN_ID, model_bytes=dump_model(train(clean)[0]),
                                    metadata=metadata)
        registry.record_gate_decision(s3, PRODUCTION_RUN_ID, gate_result={"stage": "qa", "passed": True},
                                      decision={"decision": "request_approval"}, holdout={}, reports=[])
        registry.record_approval(s3, PRODUCTION_RUN_ID, decision="approve", approver="A. Person", reason="first")
    model_bytes = dump_model(train(train_df.dropna().astype("int64"))[0])
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes, metadata=metadata)
    metadata, model = registry.load_candidate(s3, run_id)
    evaluation, gate_result, _, _ = evaluate_candidate(s3, gate, run_id, metadata, model)
    return evaluation, gate_result


def as_agentic_run(record: dict, *, concerns: list[tuple[str, str]], summary: str | None,
                   run_id: str = "agentic-20261030T230000Z-def456") -> dict:
    """A recorded classic run record reshaped as an agentic one, for the interface and
    message tests: its id, each decision made by its stage's agent (outputs.agent: the agent,
    its decision and a rationale), the agents' concerns [(stage, text)] and the QA agent's
    approval summary (same schema, tools/run_record.py)."""
    out = copy.deepcopy(record) | {"run_id": run_id, "pipeline": "agentic"}
    out["started_at"] = "2026-10-30T23:00:00.000Z"
    out["concerns"] = [{"stage": stage, "concern": text, "raised_by": f"{stage}_agent", "at": out["started_at"]}
                       for stage, text in concerns]
    decisions = {d["stage"]: d for d in out["decisions"]}
    for stage in out["stages"]:
        decision = decisions.get(stage["stage"])
        if decision:
            decision["decided_by"] = f"{stage['stage']}_agent"
            stage["outputs"]["agent"] = {"agent": stage["stage"], "decision": decision["decision"],
                                         "rationale": f"The {stage['stage']} evidence looks sound."}
        if stage["stage"] == "qa":
            stage["outputs"]["agent"]["approval_summary"] = summary
    return out


# --- release: registry candidates and an in-memory cluster -------------------------------------

COMMIT = "c" * 40
# The last log line of the crash scenario's pod (serving/faults/Dockerfile, target crash).
CRASH_MESSAGE = 'ERROR:    Error loading ASGI app. Attribute "application" not found in module "serving.app".'


def image(char: str) -> str:
    return f"{release.REPOSITORY}@sha256:{char * 64}"


def candidate(s3, run_id, model_bytes, *, gate_passed=True, decision="approve", approver="Owner", reason="checked"):
    """A registered candidate; gate_passed=False stops it at the gate, decision=None leaves it awaiting."""
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes,
                                metadata={"pipeline": run_id.split("-")[0], "author": "t", "git_commit": COMMIT,
                                          "dataset": {"id": "upload-01"}})
    registry.record_gate_decision(
        s3, run_id, gate_result={"stage": "qa", "passed": gate_passed, "gate_sha256": "g" * 64, "rules": []},
        decision={"decision": "request_approval" if gate_passed else "stop", "reason": "r", "details": {}},
        holdout={}, reports=[])
    if gate_passed and decision:
        registry.record_approval(s3, run_id, decision=decision, approver=approver, reason=reason)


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
                                             "lastState": {"terminated": {"message": CRASH_MESSAGE}}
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


