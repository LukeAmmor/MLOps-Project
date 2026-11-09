"""Test doubles shared by the unit tests (no network): an in-memory S3, a synthetic table
shaped like the canonical UCI table, with a learnable signal (the profiler's tests), a small
fitted model with its input schema and smoke sample, and an in-memory cluster with registry
helpers for the release tests (tests/test_release.py)."""
import copy
import io
import json

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from pipeline import smoke
from tools import registry, release
from tools.model_file import TypeCaster, dump_model, load_model, predict_outputs, records_frame
from tools.storage import put_versioned

CANONICAL_COLUMNS = (
    ["id", "limit_bal", "sex", "education", "marriage", "age"]
    + [f"pay_{i}" for i in range(1, 7)]
    + [f"bill_amt{i}" for i in range(1, 7)]
    + [f"pay_amt{i}" for i in range(1, 7)]
    + ["default_next_month"]
)
TARGET = "default_next_month"
SENSITIVE = "sex"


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


# --- a small model of the kind the catalog builds -------------------------------------------------

def schema_of(task_type: str = "binary") -> dict:
    """The input schema pipeline/steps.py saves with a model."""
    return {"target": "y", "task_type": task_type, "features": ["amount", "visits", "city"],
            "numeric": ["amount", "visits"], "categorical": ["city"], "nullable": ["visits", "city"],
            "categories": {"city": ["Fes", "Rabat", "Tanger"]},
            "classes": {"binary": ["no", "yes"], "multiclass": ["a", "b", "c"], "regression": None}[task_type]}


def small_table(n: int = 400, seed: int = 0, task_type: str = "binary") -> tuple[pd.DataFrame, pd.Series]:
    """(features, target): a target that the amount and the city explain."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"amount": rng.normal(100, 30, n).round(2), "visits": rng.integers(0, 20, n).astype(float),
                      "city": rng.choice(["Rabat", "Fes", "Tanger"], n)})
    score = X["amount"] + 25 * (X["city"] == "Fes") + rng.normal(0, 5, n)
    if task_type == "regression":
        return X, score.rename("y")
    if task_type == "multiclass":
        return X, pd.Series(np.select([score < 85, score < 115], ["a", "b"], "c"), name="y")
    return X, pd.Series(np.where(score > score.median(), "yes", "no"), name="y")


def small_model(n: int = 400, seed: int = 0, task_type: str = "binary"):
    """A fitted Pipeline: TypeCaster, the preprocessing, a model, as build_pipeline assembles it."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    X, y = small_table(n, seed, task_type)
    schema = schema_of(task_type)
    prep = ColumnTransformer([("numbers", SimpleImputer(strategy="median"), schema["numeric"]),
                              ("city", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                     OneHotEncoder(handle_unknown="ignore")), ["city"])])
    estimator = Ridge() if task_type == "regression" else LogisticRegression(max_iter=5000)
    return Pipeline([("cast", TypeCaster(numeric=schema["numeric"], categorical=schema["categorical"])),
                     ("prep", prep), ("model", estimator)]).fit(X, y)


def small_model_bytes(n: int = 400, seed: int = 0, task_type: str = "binary") -> bytes:
    return dump_model(small_model(n, seed, task_type))


def smoke_of(model_bytes: bytes, task_type: str = "binary") -> dict:
    """The smoke sample pipeline/smoke.py computes at training, on rows the model has not seen."""
    X, y = small_table(60, seed=99, task_type=task_type)
    return smoke.build(load_model(model_bytes), X, y, schema_of(task_type))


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


def gate_result(passed: bool = True) -> dict:
    """A gate result as pipeline/gate.py returns it."""
    return {"passed": passed, "gate": {"path": "configs/quality_gate.yaml", "sha256": "g" * 64},
            "rules": [{"rule": "beats_baseline", "enabled": True, "passed": passed, "detail": "d"}]}


def gate_decision(option: str = "approve_registration", by: str = "Owner") -> dict:
    return {"decision_id": "d" * 32, "option": option, "by": by, "at": "2026-11-05T12:00:00Z", "note": None}


def gate_metrics(task_type: str = "binary") -> dict:
    primary = {"binary": "roc_auc", "multiclass": "roc_auc_macro", "regression": "rmse"}[task_type]
    return {"task_type": task_type, "primary_metric": primary, "model": {primary: 0.8},
            "baseline": {primary: 0.5}, "groups": None}


FAMILY = "churn"


def candidate(s3, run_id, model_bytes, *, gate_passed=True, decision="approve", approver="Owner", reason="checked",
              generic=True, is_test=False, schema=None, family=FAMILY, dataset=FAMILY):
    """A registered candidate; gate_passed=False stops it at the gate, decision=None leaves it awaiting;
    generic=False: registered before the input schema and the smoke sample existed."""
    metadata = {"pipeline": run_id.split("-")[0], "author": "t", "git_commit": COMMIT, "dataset": {"id": "upload-01", "name": f"{dataset}.csv"},
                "is_test": is_test}
    if generic:
        data = json.dumps(smoke_of(model_bytes)).encode()
        key = registry.candidate_key(run_id, "smoke.json")
        stored = put_versioned(s3, registry.BUCKET, key, data, {"run-id": run_id})
        metadata |= {"schema": schema or schema_of(), "smoke": {"bucket": registry.BUCKET, "key": key, "sha256": stored["sha256"],
                                                      "version_id": stored["version_id"]}}
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes, metadata=metadata)
    registry.record_gate_decision(s3, run_id, gate_result=gate_result(gate_passed),
                                  decision=gate_decision("approve_registration" if gate_passed else "stop"),
                                  metrics=gate_metrics())
    if gate_passed and decision:
        registry.record_approval(s3, run_id, decision=decision, approver=approver, reason=reason,
                                 family=family if generic else None)


def wrong_answer(answer: dict) -> dict:
    if "value" in answer:
        return {"value": answer["value"] + 1.0}
    flipped = dict(zip(answer["probabilities"], reversed(list(answer["probabilities"].values()))))
    return {"class": max(flipped, key=flipped.get), "probabilities": flipped}


class FakeCluster:
    """In-memory model-serving namespace. Deployments keep revisions like Kubernetes
    (one ReplicaSet per template, renumbered when reused by an undo). Pods behave as
    their image says: images[ref] = {"kind", "model_bytes", "git_commit", "schema" (optional)},
    kind one of good | wrong_scores (probabilities reversed, value moved) | crash (never ready)
    | wrong_on_stable (good as canary). A record without the image's fields gets an HTTP 422,
    as the served API answers."""

    namespace = release.NAMESPACE

    def __init__(self, images: dict, endpoint: release.Endpoint = release.ENDPOINTS[0]):
        self.images, self.endpoint = images, endpoint
        self.deployments: dict[str, dict] = {}
        self.calls: list[tuple] = []     # every change to the cluster, in order
        self._models, self._pods, self._turn = {}, {}, 0

    def on(self, endpoint):
        bound = copy.copy(self)   # the deployments, the calls and the images stay shared
        bound.endpoint = endpoint
        return bound

    # -- state -----------------------------------------------------------------
    def _track(self, name):
        return "canary" if name.endswith("-canary") else "stable"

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
        d = self.deployments.get(self.endpoint.tracks[track])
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
        d = self.deployments.get(self.endpoint.tracks[track])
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
        schema = self.images[ref].get("schema") or schema_of()
        if any(set(record) != set(schema["features"]) for record in body["records"]):
            raise release.KubeError("POST /predict: HTTP 422: not this model's fields")
        answers = predict_outputs(model, records_frame(body["records"], schema), schema)
        if self._kind(d) == "wrong_scores":
            answers = [wrong_answer(a) for a in answers]
        return {"predictions": answers} | info

    def pod_get(self, pod, path):
        return self._answer(self._pods[pod], path, None, pod)

    def pod_post(self, pod, path, body):
        return self._answer(self._pods[pod], path, body, pod)

    def service_post(self, path, body):
        tracks = self.endpoint.tracks
        ready = [(p["metadata"]["name"], self.deployments[tracks[t]]) for t in tracks
                 for p in self.pods(t) if p["status"]["conditions"][0]["status"] == "True"]
        name, d = ready[self._turn % len(ready)]
        self._turn += 1
        return self._answer(d, path, body, name)


