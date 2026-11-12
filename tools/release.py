"""Release tools: deploy a model to Kubernetes as a canary, check it, then promote it or roll
it back, and write a deployment report.

Only the release step runs this, in its own image (infra/pipeline/Dockerfile, target
release: the pipeline image plus a pinned kubectl) and with the only cluster credential,
a ServiceAccount token whose Role is limited to one namespace (infra/k8s/release-rbac.yaml).
Every cluster call goes through kubectl (KubectlCluster).

Cluster layout (namespace model-serving): three endpoints, prepared by the operator setup
(infra/k8s/), one model family on each (tools/family.py):
    Service    model-api-N         every ready pod labelled app=model-api-N, localhost:8079+N
    Deployment model-api-N         track=stable, STABLE_REPLICAS pods: what the family serves
    Deployment model-api-N-canary  track=canary, 1 pod during a release, 0 otherwise
The namespace, the Services and the release identity belong to the operator setup. Release only
applies and patches the Deployments and reads pods and ReplicaSets. It never deletes: a failed
canary is scaled to 0, a bad stable version is rolled back to an earlier revision, which Kubernetes
keeps, and a family is retired by scaling its endpoint to 0.

Which endpoint a candidate goes to (place): the one whose model it can replace, as a canary beside
that model; if there is none, a new family on a free endpoint, with no canary beside it. Both are
the same code below: a new family is a first deployment, with no stable version yet.

A run's release has two parts, each after a person's decision (pipeline/steps.py):
canary (the release step):
  1. refuse unless the run's candidate is registered and approved at the gate, its model file
     matches the registry's SHA-256, and it has its input schema and smoke sample (resolve_target);
  2. canary: one pod of the new image beside the stable pods; once ready, the Service
     sends it about 1 / (STABLE_REPLICAS + 1) of the traffic. With no stable version
     yet (first deployment), the canary alone gets the traffic;
  3. checks, stopping at the first failure: canary ready; on every canary pod, health
     (it serves the expected model and image) and smoke predictions (its answers on the
     smoke sample equal the outputs recorded with the candidate); then traffic through the Service;
  4. a failed check rolls back at once (automatic rollback: the canary is scaled to 0,
     stable untouched and checked again), recorded, no person needed. If every check passed,
     the report stays open (no outcome) and the person decides;
conclude (the promote step, with the person's decision):
  5. promote: the stable Deployment rolls to the new version (one pod at a time, none
     down), every stable pod is checked again, the canary is scaled to 0. If the
     promoted version fails its checks, the stable Deployment is rolled back to its
     previous revision. Rollback chosen by the person: as in 4;
  6. deployment report, written once to reports/deployments/<deployment_id>/report.json.
     `requested`: who asked ("by"), how ("via": manual | ci, with "ci_run", the link to
     the CI run), for a deploy which model ("target": a run id), for a manual rollback why
     ("reason"). "pipeline": the pipeline that produced the model released (or, for a manual
     rollback, returned to); None when the release ended before a model was resolved.
     "decision": the decision and who made it. "endpoint": where it happened, and for which
     family. Schema 3; the earlier schemas had no "endpoint" (2) or no "target" and "ci_run" (1).
Manual rollback (rollback): the stable Deployment goes back to its previous revision
(kubectl rollout undo), after re-checking that revision's model approval and file,
then every stable pod is checked. A revision of another family is refused.
Restore (restore, the demo reset): an endpoint's stable Deployment back to the kept revision of a named
model, with STABLE_REPLICAS pods, also on a retired endpoint; the same re-checks, a rollback's report.
Retire (retire): an operator's decision with a reason: the family's endpoint scaled to 0, free for
another family. Its registry pointer stays.

A model registered before serving became generic has no smoke sample: its pods are checked for
health only when they serve again after a rollback (its image still has the old API).
"""
import atexit
import base64
import copy
import hashlib
import json
import os
import re
import secrets
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from tools import family as families
from tools import registry
from tools.model_file import UntrustedModelError, load_model
from tools.run_record import RunRecordError, check_run_id, seconds_between, utc_now
from tools.storage import AlreadyExistsError, IntegrityError, get_json, get_verified, put_json

NAMESPACE = "model-serving"
SERVICE_PORT_NAME = "http"
CONTAINER_PORT = 8080
STABLE_REPLICAS = 3
CANARY_REPLICAS = 1

REGISTRY_HOST = "localhost:5001"          # local image registry (infra/docker-compose.yml)
REPOSITORY = f"{REGISTRY_HOST}/mlops-serving"
IMAGE_PATTERN = re.compile(rf"^{re.escape(REPOSITORY)}@sha256:[0-9a-f]{{64}}$")

REPORTS_BUCKET = "reports"
REPORTS_PREFIX = "deployments/"
REPORT_SCHEMA_VERSION = 3
DEPLOYMENT_ID_PATTERN = re.compile(r"^deploy-\d{8}T\d{6}Z-[0-9a-f]{6}$")
KINDS = {"deploy", "rollback", "retire"}
VIA = {"manual", "ci"}
OUTCOMES = {
    "promoted",      # the new version passed every check and serves all traffic
    "rolled_back",   # a check failed (or an operator asked): back to the previous version
    "unchanged",     # the requested version already serves as stable: nothing to do
    "refused",       # not approved, or a model file that does not match, or no schema or smoke sample
    "failed",        # an error stopped the release; the report says what the cluster runs
    "retired",       # an operator retired the family: its endpoint is free
}
RELEASE_DECISIONS = {"promote", "rollback"}
PIPELINES = {"classic", "agentic"}        # tools/run_record.py PIPELINES
FAULTS = {"crash", "wrong_scores"}          # failing-deployment scenarios (serving/faults/)

READY_TIMEOUT_S = 120
TRAFFIC_REQUESTS = 24
SCORE_TOLERANCE = 1e-9
# Container states that will not recover by waiting: fail the readiness check at once.
FATAL_WAITING = {"CrashLoopBackOff", "ImagePullBackOff", "ErrImagePull", "InvalidImageName",
                 "CreateContainerConfigError", "CreateContainerError", "RunContainerError"}

ANNOTATION_RUN = "mlops/model-run-id"
ANNOTATION_SHA = "mlops/model-sha256"
ANNOTATION_DEPLOYMENT = "mlops/deployment-id"
ANNOTATION_COMMIT = "mlops/git-commit"
ANNOTATION_FAMILY = "mlops/family"
REVISION_ANNOTATION = "deployment.kubernetes.io/revision"


@dataclass(frozen=True)
class Endpoint:
    """One of the addresses the operator setup prepared (infra/k8s/service.yaml): every name below
    comes from here, so a family's release touches only its own endpoint."""
    number: int
    port: int

    @property
    def app(self) -> str:
        return f"model-api-{self.number}"

    @property
    def service(self) -> str:
        return self.app

    @property
    def stable(self) -> str:
        return self.app

    @property
    def canary(self) -> str:
        return f"{self.app}-canary"

    @property
    def tracks(self) -> dict[str, str]:
        return {"stable": self.stable, "canary": self.canary}

    @property
    def address(self) -> str:
        return f"localhost:{self.port}"


ENDPOINTS = (Endpoint(1, 8080), Endpoint(2, 8081), Endpoint(3, 8082))


def endpoint_numbered(number: int) -> Endpoint:
    return next(e for e in ENDPOINTS if e.number == number)


class ReleaseRefused(Exception):
    """The release step refuses to deploy: not approved, unknown run, model file that does
    not match the registry, no schema or smoke sample, nothing to roll back to."""


class KubeError(RuntimeError):
    """A kubectl call failed (refused by the API server, or the request itself failed)."""


# --- identifiers and images ----------------------------------------------------------------

def new_deployment_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"deploy-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def check_deployment_id(deployment_id: str) -> str:
    """Used in object keys: refuse anything but the expected shape."""
    if not isinstance(deployment_id, str) or not DEPLOYMENT_ID_PATTERN.match(deployment_id):
        raise ValueError(f"invalid deployment id {deployment_id!r}")
    return deployment_id


def check_image(ref: str) -> str:
    """Release deploys serving images from the local registry, by digest only: a tag can
    be moved, a digest names exactly one image."""
    if not isinstance(ref, str) or not IMAGE_PATTERN.match(ref):
        raise ValueError(f"image must be {REPOSITORY}@sha256:<digest>, got {ref!r}")
    return ref


def report_key(deployment_id: str) -> str:
    return f"{REPORTS_PREFIX}{check_deployment_id(deployment_id)}/report.json"


# --- the model to release ------------------------------------------------------------------

def _metadata(s3, run_id: str) -> dict:
    return get_json(s3, registry.BUCKET, registry.candidate_key(run_id, "metadata.json"))[0]


def schema_bytes(schema: dict) -> bytes:
    """The input schema as baked into the image; its SHA-256 is what the pod checks."""
    return json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()


def _schema_sha(metadata: dict) -> str | None:
    schema = metadata.get("schema")
    return hashlib.sha256(schema_bytes(schema)).hexdigest() if schema else None


def _registration_approval(s3, run_id: str) -> dict:
    """Who approved registering the model at the gate: what a canary runs on, before the promotion decision."""
    gate = get_json(s3, registry.BUCKET, registry.candidate_key(run_id, "gate_decision.json"))[0]["decision"]
    return {"decision": gate["option"], "approver": gate["by"], "reason": "registration approved at the quality gate",
            "at": gate["at"]}


def resolve_target(s3, run_id: str, *, awaiting: bool = False) -> tuple[dict, bytes]:
    """(target, model file) of the run to deploy. Refused unless the run has a recorded human
    approval with decision approve, or, with awaiting (a canary, whose promotion is decided after
    its checks), its registration was approved at the gate. The model file must match the
    SHA-256 recorded at registration."""
    try:
        check_run_id(run_id)
    except RunRecordError as e:
        raise ReleaseRefused(str(e)) from None
    status = registry.status(s3, run_id)
    if status not in (("approved", "awaiting_approval") if awaiting else ("approved",)):
        raise ReleaseRefused(f"run {run_id} is {status}: release deploys only models with a recorded human approval")
    approval = registry.read_approval(s3, run_id)
    if approval is not None and approval["decision"] != "approve":  # status() already implies it; checked here too
        raise ReleaseRefused(f"run {run_id}: the recorded decision is {approval['decision']}")
    metadata = _metadata(s3, run_id)
    ref = metadata["model"]
    production = registry.production_pointer_of(s3, run_id)
    is_production = production is not None
    if is_production and production["model"] != ref:
        raise ReleaseRefused(f"production pointer names a different model file than run {run_id} registered")
    try:
        data, info = get_verified(s3, ref["bucket"], ref["key"], ref["version_id"])
        if info["sha256"] != ref["sha256"]:
            raise IntegrityError(f"model file sha256 {info['sha256']} != registered {ref['sha256']}")
        load_model(data)  # refuses a file with types outside the allow-list
    except (IntegrityError, UntrustedModelError) as e:
        raise ReleaseRefused(f"run {run_id}: {e}") from None
    if approval is None:
        approval_summary = _registration_approval(s3, run_id)
    else:
        approval_summary = {k: approval[k] for k in ("decision", "approver", "reason", "at")}
        if "recorded_approver" in approval:
            approval_summary["recorded_approver"] = approval["recorded_approver"]
    target = {"run_id": run_id, "model": ref, "approval": approval_summary, "is_production": is_production,
              "git_commit": metadata.get("git_commit"), "pipeline": metadata.get("pipeline"),
              "is_test": bool(metadata.get("is_test")), "schema_sha256": _schema_sha(metadata)}
    return target, data


def load_smoke(s3, run_id: str) -> dict | None:
    """The candidate's smoke sample {"records", "expected"}, checked against the hash recorded at
    registration; None for a model registered before the smoke sample existed. The only rows of
    a dataset the release identity ever reads."""
    ref = _metadata(s3, run_id).get("smoke")
    if ref is None:
        return None
    data, info = get_verified(s3, ref["bucket"], ref["key"], ref["version_id"])
    if info["sha256"] != ref["sha256"]:
        raise IntegrityError(f"smoke sample of {run_id}: sha256 {info['sha256']} != registered {ref['sha256']}")
    return json.loads(data)


def prepared(s3, run_id: str, cluster=None) -> dict:
    """What the host needs to build the serving image of a run's candidate: the checked model
    file and the schema. Refused (ReleaseRefused) when the candidate cannot be released, or, given
    the cluster, when no endpoint can take it: nothing is built for a release that cannot happen."""
    target, model_bytes = resolve_target(s3, run_id, awaiting=True)
    if target["schema_sha256"] is None or load_smoke(s3, run_id) is None:
        raise ReleaseRefused(f"run {run_id} has no input schema or smoke sample (registered before serving became "
                             "generic): it cannot be released")
    if cluster is not None:
        place(s3, cluster, run_id)
    return {"target": target, "model_b64": model_b64(model_bytes),
            "schema_b64": base64.b64encode(schema_bytes(_metadata(s3, run_id)["schema"])).decode()}


# --- manifests ------------------------------------------------------------------------------

def deployment_manifest(*, endpoint: Endpoint, family: str, track: str, replicas: int, image: str, target: dict,
                        deployment_id: str, git_commit: str) -> dict:
    """One Deployment of the serving image. The pod runs under restricted Pod Security
    (non-root, read-only root filesystem, no capabilities, no service account token) and
    receives MODEL_SHA256 and MODEL_SCHEMA_SHA256 from the registry: it refuses to start on any
    other model or schema file."""
    if track not in endpoint.tracks:
        raise ValueError(f"unknown track {track!r}")
    check_image(image)
    sha, run_id = target["model"]["sha256"], target["run_id"]
    selector = {"app": endpoint.app, "track": track}
    model_annotations = {ANNOTATION_RUN: run_id, ANNOTATION_SHA: sha, ANNOTATION_DEPLOYMENT: deployment_id,
                         ANNOTATION_COMMIT: git_commit, ANNOTATION_FAMILY: family}
    probe = {"httpGet": {"path": "/ready", "port": "http"}}
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": endpoint.tracks[track],
            "namespace": NAMESPACE,
            "labels": selector,
            # Shown by `kubectl rollout history`; copied to each revision.
            "annotations": {"kubernetes.io/change-cause":
                            f"{deployment_id}: model {run_id} ({sha[:12]}), image {image.split('@')[1][:19]}"},
        },
        "spec": {
            "replicas": replicas,
            "revisionHistoryLimit": 10,
            "progressDeadlineSeconds": READY_TIMEOUT_S,
            "selector": {"matchLabels": selector},
            "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0}},
            "template": {
                "metadata": {"labels": selector | {"model-run": run_id}, "annotations": model_annotations},
                "spec": {
                    "automountServiceAccountToken": False,
                    "enableServiceLinks": False,
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 10020, "runAsGroup": 10020,
                                        "seccompProfile": {"type": "RuntimeDefault"}},
                    "containers": [{
                        "name": "api",
                        "image": image,
                        "imagePullPolicy": "IfNotPresent",
                        "ports": [{"name": "http", "containerPort": CONTAINER_PORT}],
                        "env": [
                            {"name": "MODEL_SHA256", "value": sha},
                            {"name": "MODEL_SCHEMA_SHA256", "value": target["schema_sha256"]},
                            {"name": "MODEL_RUN_ID", "value": run_id},
                            {"name": "TRACK", "value": track},
                            {"name": "MODEL_FAMILY", "value": family},
                            {"name": "POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
                        ],
                        "startupProbe": probe | {"periodSeconds": 2, "failureThreshold": 30},
                        "readinessProbe": probe | {"periodSeconds": 5, "failureThreshold": 2},
                        "livenessProbe": {"httpGet": {"path": "/health", "port": "http"}, "periodSeconds": 10},
                        "resources": {"requests": {"cpu": "100m", "memory": "192Mi"},
                                      "limits": {"cpu": "1", "memory": "512Mi"}},
                        # A crashing container's last log lines end up in the pod status.
                        "terminationMessagePolicy": "FallbackToLogsOnError",
                        "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                            "capabilities": {"drop": ["ALL"]}},
                        "volumeMounts": [{"name": "tmp", "mountPath": "/tmp"}],
                    }],
                    "volumes": [{"name": "tmp", "emptyDir": {"sizeLimit": "64Mi"}}],
                },
            },
        },
    }


# --- the cluster, through kubectl -----------------------------------------------------------

class KubectlCluster:
    """The release identity's view of its namespace. Credentials come from the release
    container's environment (KUBE_API_SERVER, KUBE_CA_DATA, KUBE_TOKEN), written to a
    private kubeconfig that lives only as long as the process."""

    def __init__(self, namespace: str = NAMESPACE, env: dict | None = None, endpoint: Endpoint = ENDPOINTS[0]):
        self.namespace, self.endpoint = namespace, endpoint
        env = os.environ if env is None else env
        missing = [k for k in ("KUBE_API_SERVER", "KUBE_CA_DATA", "KUBE_TOKEN") if not env.get(k)]
        if missing:
            raise KubeError(f"no cluster credentials ({', '.join(missing)} unset): only the release step has them")
        config = {
            "apiVersion": "v1", "kind": "Config", "current-context": "release",
            "clusters": [{"name": "cluster", "cluster": {"server": env["KUBE_API_SERVER"],
                                                          "certificate-authority-data": env["KUBE_CA_DATA"]}}],
            "users": [{"name": "release", "user": {"token": env["KUBE_TOKEN"]}}],
            "contexts": [{"name": "release", "context": {"cluster": "cluster", "user": "release",
                                                          "namespace": namespace}}],
        }
        fd, self.kubeconfig = tempfile.mkstemp(prefix="kubeconfig-")  # mode 600
        with os.fdopen(fd, "w") as f:
            json.dump(config, f)
        atexit.register(lambda: os.path.exists(self.kubeconfig) and os.remove(self.kubeconfig))
        self._proxy = {"url": None}   # one local proxy, shared with the handles from on()

    def on(self, endpoint: Endpoint) -> "KubectlCluster":
        """The same cluster, looking at one endpoint: pods, ReplicaSets and the Service are that endpoint's."""
        bound = copy.copy(self)
        bound.endpoint = endpoint
        return bound

    def kubectl(self, *args: str, stdin: str | None = None, timeout: float = 60) -> str:
        cmd = ["kubectl", "--kubeconfig", self.kubeconfig, "--namespace", self.namespace, *args]
        try:
            res = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise KubeError(f"kubectl {' '.join(args[:3])} timed out after {timeout}s") from None
        if res.returncode != 0:
            raise KubeError(res.stderr.strip() or f"kubectl {' '.join(args[:3])} exited {res.returncode}")
        return res.stdout

    def _json(self, *args: str):
        return json.loads(self.kubectl(*args, "-o", "json"))

    def deployment(self, name: str) -> dict | None:
        out = self.kubectl("get", "deployment", name, "--ignore-not-found", "-o", "json")
        return json.loads(out) if out.strip() else None

    def apply(self, manifest: dict) -> None:
        self.kubectl("apply", "--server-side", "--force-conflicts", "--field-manager=release", "-f", "-",
                     stdin=json.dumps(manifest))

    def scale(self, name: str, replicas: int) -> None:
        self.kubectl("patch", "deployment", name, "--type=merge", "-p", json.dumps({"spec": {"replicas": replicas}}))

    def pods(self, track: str) -> list[dict]:
        return self._json("get", "pods", "-l", f"app={self.endpoint.app},track={track}")["items"]

    def replicasets(self, track: str) -> list[dict]:
        return self._json("get", "replicasets", "-l", f"app={self.endpoint.app},track={track}")["items"]

    def rollout_undo(self, name: str, revision: int) -> None:
        self.kubectl("rollout", "undo", f"deployment/{name}", f"--to-revision={revision}")

    # HTTP to the pods, through the API server's proxy: no other network path is needed,
    # and RBAC (pods/proxy, services/proxy) decides who may do it. The requests go through
    # a local `kubectl proxy` holding the release credentials, because `kubectl create --raw`
    # sends a body without a Content-Type, which the API (FastAPI) refuses as JSON.
    def pod_get(self, pod: str, path: str) -> dict:
        return self._http("GET", f"/pods/{pod}:{CONTAINER_PORT}/proxy{path}")

    def pod_post(self, pod: str, path: str, body: dict) -> dict:
        return self._http("POST", f"/pods/{pod}:{CONTAINER_PORT}/proxy{path}", body)

    def service_post(self, path: str, body: dict) -> dict:
        return self._http("POST", f"/services/{self.endpoint.service}:{SERVICE_PORT_NAME}/proxy{path}", body)

    def _proxy_url(self) -> str:
        """Start `kubectl proxy` once, on a free port of 127.0.0.1 inside this container."""
        if self._proxy["url"] is None:
            proc = subprocess.Popen(["kubectl", "--kubeconfig", self.kubeconfig, "proxy", "--address=127.0.0.1",
                                     "--port=0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            line = proc.stdout.readline()  # "Starting to serve on 127.0.0.1:<port>"
            port = re.search(r"127\.0\.0\.1:(\d+)", line)
            if not port:
                proc.kill()
                raise KubeError(f"kubectl proxy did not start: {line.strip() or proc.stderr.read().strip()}")
            atexit.register(proc.terminate)
            self._proxy["url"] = f"http://127.0.0.1:{port.group(1)}"
        return self._proxy["url"]

    def _http(self, method: str, path: str, body: dict | None = None, timeout: float = 30) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"{self._proxy_url()}/api/v1/namespaces/{self.namespace}{path}", data=data,
                                         method=method, headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise KubeError(f"{method} {path}: HTTP {e.code} {e.read()[:300].decode(errors='replace')}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise KubeError(f"{method} {path}: {e}") from None


# --- cluster state ----------------------------------------------------------------------------

def describe(deployment: dict | None) -> dict | None:
    """What a Deployment serves: model, image, revision, replicas. Read from the pod
    template (kubectl rollout undo restores the template, not the Deployment's metadata)."""
    if deployment is None:
        return None
    template = deployment["spec"]["template"]
    annotations = template["metadata"].get("annotations", {})
    status = deployment.get("status", {})
    return {
        "deployment": deployment["metadata"]["name"],
        "revision": int(deployment["metadata"].get("annotations", {}).get(REVISION_ANNOTATION, 0)),
        "replicas": deployment["spec"].get("replicas", 0),
        "ready_replicas": status.get("readyReplicas", 0),
        "image": template["spec"]["containers"][0]["image"],
        "model_run_id": annotations.get(ANNOTATION_RUN),
        "model_sha256": annotations.get(ANNOTATION_SHA),
        "deployment_id": annotations.get(ANNOTATION_DEPLOYMENT),
        "git_commit": annotations.get(ANNOTATION_COMMIT),
        "family": annotations.get(ANNOTATION_FAMILY),
    }


def cluster_state(cluster) -> dict:
    """What this endpoint's two Deployments run."""
    return {track: describe(cluster.deployment(name)) for track, name in cluster.endpoint.tracks.items()}


def _live(version: dict | None) -> dict | None:
    """A Deployment that has pods; a retired or never used one (scaled to 0) serves nothing."""
    return version if version and version["replicas"] else None


def _serving(state: dict) -> dict | None:
    """What an endpoint serves: its stable version, or a first deployment's canary still waiting."""
    return _live(state["stable"]) or _live(state["canary"])


def history(cluster) -> list[dict]:
    """Revisions of the stable Deployment that Kubernetes keeps, oldest first."""
    revisions = []
    for rs in cluster.replicasets("stable"):
        annotations = rs["metadata"].get("annotations", {})
        template = rs["spec"]["template"]
        model = template["metadata"].get("annotations", {})
        revisions.append({
            "revision": int(annotations.get(REVISION_ANNOTATION, 0)),
            "image": template["spec"]["containers"][0]["image"],
            "model_run_id": model.get(ANNOTATION_RUN),
            "model_sha256": model.get(ANNOTATION_SHA),
            "deployment_id": model.get(ANNOTATION_DEPLOYMENT),
            "git_commit": model.get(ANNOTATION_COMMIT),
            "family": model.get(ANNOTATION_FAMILY),
            "change_cause": annotations.get("kubernetes.io/change-cause"),
            "replicas": rs["spec"].get("replicas", 0),
        })
    return sorted(revisions, key=lambda r: r["revision"])


def status(cluster, family: str | None = None) -> dict:
    """Read-only: what every endpoint serves, or only the family's, with pods and the stable history."""
    endpoints = [_endpoint_status(cluster.on(e)) for e in ENDPOINTS]
    if family is not None:
        endpoints = [e for e in endpoints if e["family"] == family]
    return {"namespace": cluster.namespace, "endpoints": endpoints}


def _endpoint_status(cluster) -> dict:
    endpoint, state, pods = cluster.endpoint, cluster_state(cluster), []
    for track in endpoint.tracks:
        for pod in cluster.pods(track):
            pods.append({"pod": pod["metadata"]["name"], "track": track, **_pod_condition(pod)})
    serving = _serving(state)
    return {"endpoint": endpoint.number, "address": endpoint.address, "service": endpoint.service,
            "family": serving["family"] if serving else None, **state, "pods": pods, "history": history(cluster)}


def _pod_condition(pod: dict) -> dict:
    ready = any(c["type"] == "Ready" and c["status"] == "True" for c in pod.get("status", {}).get("conditions", []))
    containers = pod.get("status", {}).get("containerStatuses", [])
    restarts = sum(c.get("restartCount", 0) for c in containers)
    waiting = [c["state"]["waiting"].get("reason") for c in containers if "waiting" in c.get("state", {})]
    message = None
    for c in containers:
        last = c.get("lastState", {}).get("terminated") or c.get("state", {}).get("terminated")
        if last and last.get("message"):
            message = last["message"].strip().splitlines()[-1][:300]
    return {"ready": ready, "restarts": restarts, "waiting": waiting[0] if waiting else None,
            "image": pod["spec"]["containers"][0]["image"], "terminating": "deletionTimestamp" in pod["metadata"],
            "last_error": message}


def _rolled_out(deployment: dict) -> bool:
    """Same test as `kubectl rollout status`: the controller saw the latest spec, every
    replica runs it, no old replica is left, and all are available."""
    spec, st = deployment["spec"], deployment.get("status", {})
    want = spec.get("replicas", 0)
    return (st.get("observedGeneration", 0) >= deployment["metadata"].get("generation", 0)
            and st.get("updatedReplicas", 0) == want and st.get("replicas", 0) == want
            and st.get("availableReplicas", 0) == want and st.get("readyReplicas", 0) == want)


def wait_ready(cluster, track: str, image: str, *, timeout_s: float = READY_TIMEOUT_S,
               sleep=time.sleep, clock=time.monotonic) -> dict:
    """Check "ready": the Deployment of `track` rolled out `image` with every replica ready.
    Fails early on a state that waiting will not fix (crash loop, image pull error)."""
    name, deadline = cluster.endpoint.tracks[track], clock() + timeout_s
    started = clock()
    while True:
        deployment = cluster.deployment(name)
        if deployment is not None and _rolled_out(deployment) and describe(deployment)["image"] == image:
            return _check("ready", name, True, f"{deployment['spec']['replicas']} pod(s) ready in "
                          f"{clock() - started:.0f}s", {"pods": _live_pods(cluster, track)})
        pods = [_pod_condition(p) | {"pod": p["metadata"]["name"]} for p in cluster.pods(track)]
        broken = [p for p in pods if p["image"] == image and not p["terminating"]
                  and (p["waiting"] in FATAL_WAITING or p["restarts"] >= 2)]
        if broken:
            p = broken[0]
            return _check("ready", name, False, f"pod {p['pod']} {p['waiting'] or 'restarting'}"
                          f" ({p['restarts']} restarts): {p['last_error'] or 'no message'}", {"pods": pods})
        if deployment is not None and any(c.get("reason") == "ProgressDeadlineExceeded"
                                          for c in deployment.get("status", {}).get("conditions", [])):
            return _check("ready", name, False, "rollout exceeded its progress deadline", {"pods": pods})
        if clock() >= deadline:
            return _check("ready", name, False, f"not ready after {timeout_s:.0f}s", {"pods": pods})
        sleep(2)


def _live_pods(cluster, track: str) -> list[str]:
    return sorted(p["metadata"]["name"] for p in cluster.pods(track)
                  if "deletionTimestamp" not in p["metadata"] and _pod_condition(p)["ready"])


# --- checks -----------------------------------------------------------------------------------

def _check(check: str, target: str, passed: bool, summary: str, details: dict | None = None) -> dict:
    return {"check": check, "target": target, "passed": passed, "summary": summary, "details": details or {},
            "at": utc_now()}


def check_health(cluster, pod: str, *, track: str, target: dict, git_commit: str) -> dict:
    """The pod answers /ready and serves the expected model, image commit and track."""
    try:
        info = cluster.pod_get(pod, "/ready")
    except (KubeError, json.JSONDecodeError) as e:
        return _check("health", pod, False, f"/ready failed: {str(e)[:300]}")
    expected = {"run_id": target["run_id"], "sha256": target["model"]["sha256"], "track": track,
                "git_commit": git_commit}
    seen = {"run_id": info.get("model", {}).get("run_id"), "sha256": info.get("model", {}).get("sha256"),
            "track": info.get("served_by", {}).get("track"), "git_commit": info.get("image", {}).get("git_commit")}
    wrong = {k: seen[k] for k in expected if seen[k] != expected[k]}
    if wrong:
        return _check("health", pod, False, f"serves {wrong}, expected {({k: expected[k] for k in wrong})}", seen)
    return _check("health", pod, True, f"ready, serves {target['run_id']} ({expected['sha256'][:12]})", seen)


def _difference(got, want) -> float | None:
    """How far one answer is from the recorded output; None if it cannot be compared (another
    class, another shape). A regression's value is compared relative to its size."""
    if not isinstance(got, dict):
        return None
    if "value" in want:
        value = got.get("value")
        return abs(value - want["value"]) / max(1.0, abs(want["value"])) if isinstance(value, (int, float)) else None
    probabilities = got.get("probabilities")
    if got.get("class") != want["class"] or not isinstance(probabilities, dict) or \
            set(probabilities) != set(want["probabilities"]):
        return None
    return max(abs(probabilities[c] - p) for c, p in want["probabilities"].items())


def _output_diff(predictions, expected: list[dict]) -> float | None:
    if not isinstance(predictions, list) or len(predictions) != len(expected):
        return None
    differences = [_difference(got, want) for got, want in zip(predictions, expected)]
    return None if None in differences else max(differences)


def mismatch_words(predictions, expected: list[dict]) -> str:
    """How a pod's answers differ from the recorded outputs, in plain words: how many give another
    class, how many have another form, and among the others the largest difference (a probability,
    or for a regression the value itself, with what was recorded and what came back)."""
    if not isinstance(predictions, list):
        return "the pod's answer holds no list of predictions"
    if len(predictions) != len(expected):
        return f"{len(predictions)} answers for {len(expected)} records"
    n, other_class, other_form, off, worst = len(expected), 0, 0, 0, None
    for got, want in zip(predictions, expected):
        diff = _difference(got, want)
        if diff is None:
            if isinstance(got, dict) and "class" in want and "class" in got and got["class"] != want["class"]:
                other_class += 1
            else:
                other_form += 1
        elif diff > SCORE_TOLERANCE:
            off += 1
            size = abs(got["value"] - want["value"]) if "value" in want else diff   # the words name the plain difference
            worst = (size, got, want) if worst is None or size > worst[0] else worst
    parts = [f"{other_class} of {n} answers give another class" if other_class else "",
             f"{other_form} of {n} answers are not in the recorded form" if other_form else ""]
    if worst and "value" in worst[2]:
        size, got, want = worst
        parts.append(f"{off} of {n} values differ, the largest by {size:.6g} "
                     f"(recorded {want['value']:.6g}, answered {got['value']:.6g})")
    elif worst:
        parts.append(f"{off} of {n} answers give the recorded class with probabilities off by up to {worst[0]:.6g}")
    return "; ".join(p for p in parts if p) or "every answer equals the recorded output"


def check_smoke(cluster, pod: str, smoke: dict) -> dict:
    """The pod's answers on the smoke sample equal the outputs recorded with the candidate."""
    try:
        predictions = cluster.pod_post(pod, "/predict", {"records": smoke["records"]}).get("predictions")
    except (KubeError, json.JSONDecodeError) as e:
        return _check("smoke", pod, False, f"/predict failed: {str(e)[:300]}")
    diff, rows = _output_diff(predictions, smoke["expected"]), len(smoke["records"])
    details = {"rows": rows, "max_abs_diff": diff, "predictions": predictions, "expected": smoke["expected"]}
    if diff is None or diff > SCORE_TOLERANCE:
        return _check("smoke", pod, False, "answers differ from the recorded outputs: "
                      + mismatch_words(predictions, smoke["expected"]), details)
    return _check("smoke", pod, True, f"{rows} answers equal the recorded outputs", details)


def check_traffic(cluster, smoke: dict, requests: int = TRAFFIC_REQUESTS, other_schema: bool = False) -> dict:
    """Requests through the Service: every one answered, the canary answered some of them,
    and every canary answer equals the recorded output. other_schema: the stable pods serve a model
    with other fields (another dataset, or the old API), so they refuse the canary's records with a
    422; those are counted apart, not as errors (the canary itself was checked pod by pod)."""
    served, wrong, errors, refused_by_stable = {"stable": 0, "canary": 0}, 0, [], 0
    for i in range(requests):
        row = i % len(smoke["records"])
        try:
            answer = cluster.service_post("/predict", {"records": [smoke["records"][row]]})
        except (KubeError, json.JSONDecodeError) as e:
            if other_schema and "HTTP 422" in str(e):
                refused_by_stable += 1
            else:
                errors.append(str(e)[:200])
            continue
        track = answer.get("served_by", {}).get("track")
        served[track] = served.get(track, 0) + 1
        if track == "canary":
            diff = _output_diff(answer.get("predictions"), [smoke["expected"][row]])
            if diff is None or diff > SCORE_TOLERANCE:
                wrong += 1
    details = {"requests": requests, "served": served, "errors": errors[:5], "wrong_canary_answers": wrong,
               "refused_by_stable_other_schema": refused_by_stable}
    if errors or wrong or not served.get("canary"):
        return _check("traffic", cluster.endpoint.service, False, f"{len(errors)} errors, {wrong} wrong canary answers, canary served "
                      f"{served.get('canary', 0)}/{requests}", details)
    return _check("traffic", cluster.endpoint.service, True, f"canary served {served['canary']}/{requests} requests, "
                  "all answered correctly", details)


def check_pods(cluster, track: str, *, target: dict, git_commit: str, smoke: dict | None) -> list[dict]:
    """Health then smoke on every ready pod of `track`, stopping at the first failure. No smoke
    sample (a model registered before it existed): health only."""
    pods = _live_pods(cluster, track)
    if not pods:
        return [_check("health", cluster.endpoint.tracks[track], False, "no ready pod")]
    checks = []
    for pod in pods:
        checks.append(check_health(cluster, pod, track=track, target=target, git_commit=git_commit))
        if checks[-1]["passed"] and smoke is not None:
            checks.append(check_smoke(cluster, pod, smoke))
        if not checks[-1]["passed"]:
            break
    return checks


# --- which endpoint ---------------------------------------------------------------------------

def _placement(kind: str, endpoint: Endpoint, family: str, *, beside: str | None = None, others=()) -> dict:
    return {"kind": kind, "number": endpoint.number, "address": endpoint.address, "service": endpoint.service,
            "family": family, "beside": beside, "others": list(others)}


def place(s3, cluster, run_id: str) -> dict:
    """Where a candidate goes (read-only). As a canary beside the model of an endpoint when it can
    replace it (tools/family.py); otherwise it is a new family, on the first free endpoint. Decided
    against what the endpoints serve now, since that is what a canary stands beside. A retired family
    that comes back keeps its name. Refused when every endpoint serves another family."""
    metadata = _metadata(s3, run_id)
    identity = families.of_metadata(metadata)
    if identity is None:
        raise ReleaseRefused(f"run {run_id} has no input schema: it belongs to no family and cannot be released")
    live, others = [(e, v) for e in ENDPOINTS if (v := _serving(cluster_state(cluster.on(e))))], []
    for endpoint, version in live:
        theirs = families.of_metadata(_metadata(s3, version["model_run_id"]))
        why = families.why_not_same(identity, theirs) if theirs else "the model it serves has no input schema"
        if why is None:
            return _placement("canary", endpoint, version["family"], beside=version["model_run_id"])
        others.append({"family": version["family"], "address": endpoint.address, "why": why})
    free = next((e for e in ENDPOINTS if e.number not in {used.number for used, _ in live}), None)
    if free is None:
        names = ", ".join(str(v["family"]) for _, v in live)
        raise ReleaseRefused(f"all {len(ENDPOINTS)} endpoints serve another family ({names}): retire one first, "
                             "then start this run again")
    pointers, serving = registry.family_pointers(s3), {v["family"] for _, v in live}
    back = next((p["family"] for p in pointers if p["family"] not in serving
                 and families.why_not_same(identity, p["identity"]) is None), None)
    name = back or families.proposed_name(families.dataset_name(metadata), serving | {p["family"] for p in pointers})
    return _placement("new", free, name, others=others)


def placement_words(placement: dict) -> str:
    """What the person is told: the same sentence in the facts and in the interface."""
    if placement["kind"] == "canary":
        return f"Canary beside {placement['beside']} (family {placement['family']}, {placement['address']})."
    return f"New endpoint for family {placement['family']} ({placement['address']})."


def _endpoint_of(cluster, family: str) -> Endpoint:
    """The endpoint serving a family (an operator's rollback or retire names the family)."""
    for endpoint in ENDPOINTS:
        serving = _serving(cluster_state(cluster.on(endpoint)))
        if serving and serving["family"] == family:
            return endpoint
    raise ReleaseRefused(f"no endpoint serves a family named {family!r}")


# --- deployment report --------------------------------------------------------------------------

def new_report(*, deployment_id: str, kind: str, requested: dict, pipeline: str | None = None) -> dict:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "deployment_id": check_deployment_id(deployment_id),
        "kind": kind,
        "pipeline": pipeline,
        "requested": requested,
        "namespace": NAMESPACE,
        "endpoint": None,
        "target": None,
        "image": None,
        "before": None,
        "after": None,
        "started_at": utc_now(),
        "ended_at": None,
        "duration_s": None,
        "phases": [],
        "checks": [],
        "decision": None,
        "outcome": None,
    }


@contextmanager
def phase(report: dict, name: str):
    """Time one phase; the body may fill `detail`. An exception marks it failed."""
    entry = {"phase": name, "started_at": utc_now(), "ended_at": None, "duration_s": None, "status": "completed",
             "detail": {}}
    report["phases"].append(entry)
    try:
        yield entry["detail"]
    except Exception:
        entry["status"] = "failed"
        raise
    finally:
        entry["ended_at"] = utc_now()
        entry["duration_s"] = seconds_between(entry["started_at"], entry["ended_at"])


def finish(report: dict, status: str, reason: str) -> dict:
    report["ended_at"] = utc_now()
    report["duration_s"] = seconds_between(report["started_at"], report["ended_at"])
    report["outcome"] = {"status": status, "reason": reason}
    return validate_report(report)


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(f"deployment report: {message}")


def validate_report(report: dict) -> dict:
    keys = {"schema_version", "deployment_id", "kind", "pipeline", "requested", "namespace", "endpoint", "target", "image",
            "before", "after", "started_at", "ended_at", "duration_s", "phases", "checks", "decision", "outcome"}
    _require(isinstance(report, dict) and set(report) == keys, f"fields must be exactly {sorted(keys)}")
    _require(report["schema_version"] == REPORT_SCHEMA_VERSION, "wrong schema_version")
    check_deployment_id(report["deployment_id"])
    _require(report["kind"] in KINDS, f"kind must be one of {sorted(KINDS)}")
    _require(report["pipeline"] in PIPELINES | {None}, f"pipeline must be one of {sorted(PIPELINES)} or None")
    requested = report["requested"]
    _require(isinstance(requested, dict) and str(requested.get("by", "")).strip() != ""
             and requested.get("via") in VIA, "requested needs by and via (manual | ci)")
    expected = {"by", "via"} | ({"ci_run"} if requested["via"] == "ci" else set()) | (
        {"target"} if report["kind"] == "deploy" else {"reason"})
    _require(set(requested) == expected, f"requested: fields must be exactly {sorted(expected)}")
    if requested["via"] == "ci":
        _require(str(requested["ci_run"]).startswith("https://"), "requested.ci_run must link to the CI run")
    if report["kind"] == "deploy":  # what was asked, valid or not: a refusal records it as asked
        _require(isinstance(requested["target"], str) and requested["target"].strip() != "",
                 "requested.target must be a run id or production")
    else:
        _require(str(requested["reason"]).strip() != "", f"a manual {report['kind']} needs a reason")
    outcome = report["outcome"]
    _require(isinstance(outcome, dict) and outcome.get("status") in OUTCOMES, f"outcome must be one of {sorted(OUTCOMES)}")
    _require(str(outcome.get("reason", "")).strip() != "", "outcome needs a reason")
    for p in report["phases"]:
        _require(p["status"] in ("completed", "failed") and p["ended_at"] is not None, f"phase {p['phase']} unfinished")
    for c in report["checks"]:
        _require(isinstance(c.get("passed"), bool) and c.get("check"), "every check has a name and passed flag")
    if outcome["status"] in ("promoted", "rolled_back", "unchanged"):
        _require(report["target"] is not None, f"a {outcome['status']} release names its target")
    if outcome["status"] == "promoted":
        _require(report["checks"] and all(c["passed"] for c in report["checks"]), "promoted with a failed check")
        _require(report["decision"] is not None and report["decision"]["decision"] == "promote",
                 "promoted without a promote decision")
        _require(report["target"]["approval"]["decision"] == "approve", "promoted without a recorded approval")
    if report["decision"] is not None:
        _require(report["decision"].get("decision") in RELEASE_DECISIONS, "decision must be promote or rollback")
    json.dumps(report, allow_nan=False)
    return report


def write_report(s3, report: dict, repeat_ok: bool = False) -> dict:
    """Store the report once (the server refuses a second write to the same key). repeat_ok: the
    step may run twice after a crash, and the identity cannot read the report back."""
    key = report_key(report["deployment_id"])
    try:
        stored = put_json(s3, REPORTS_BUCKET, key, validate_report(report),
                          {"deployment-id": report["deployment_id"]}, new=True)
    except AlreadyExistsError:
        if repeat_ok:
            return {"bucket": REPORTS_BUCKET, "key": key, "sha256": None}
        raise ValueError(f"s3://{REPORTS_BUCKET}/{key} already exists: deployment reports are written once") from None
    return {"bucket": REPORTS_BUCKET, "key": key, "sha256": stored["sha256"]}


def closed_report(*, deployment_id: str, kind: str, requested: dict, status: str, reason: str,
                  target: dict | None = None, phases=(), pipeline: str | None = None) -> dict:
    """Report of a release that ended before reaching the cluster: refused by the release
    step, or failed on the host (image build or push)."""
    if status not in ("refused", "failed"):
        raise ValueError(f"a release that never reached the cluster is refused or failed, not {status!r}")
    report = new_report(deployment_id=deployment_id, kind=kind, requested=requested, pipeline=pipeline)
    report["target"] = target
    report["phases"] += list(phases)
    return finish(report, status, reason)


# --- deploy and roll back -------------------------------------------------------------------------

def canary_rule(checks: list[dict], evidence: dict | None = None) -> dict:
    """The fixed canary rule: promote only if every check ran and passed; otherwise roll back
    (a failed check has already rolled the canary back). Release only ever deploys a model a
    person approved. `evidence` is ignored."""
    failed = [c for c in checks if not c["passed"]]
    if not checks or failed:
        reasons = "; ".join(f"{c['check']} on {c['target']} ({c['summary']})" for c in failed) or "no check ran"
        return {"decided_by": "fixed_rules", "decision": "rollback", "reason": f"canary failed: {reasons}",
                "details": {"failed_checks": [c["check"] for c in failed], "checks": len(checks)}}
    return {"decided_by": "fixed_rules", "decision": "promote", "reason": f"all {len(checks)} canary checks passed",
            "details": {"failed_checks": [], "checks": len(checks)}}


def _validated_decision(decision: dict, checks: list[dict]) -> dict:
    """The decision, refused unless well formed, and refused as promote after a failed
    check: the checks are a floor whatever decides."""
    if (decision.get("decision") not in RELEASE_DECISIONS or not str(decision.get("reason", "")).strip()
            or not decision.get("decided_by")):
        raise ValueError(f"the decision returned was {decision!r}: promote or rollback, a reason and decided_by")
    if decision["decision"] == "promote" and not (checks and all(c["passed"] for c in checks)):
        raise ValueError(f"the decision ({decision['decided_by']}) chose promote after a failed check")
    return decision


def _scale_down_canary(cluster) -> dict:
    if cluster.deployment(cluster.endpoint.canary) is None:
        return {"canary": "none"}
    cluster.scale(cluster.endpoint.canary, 0)
    return {"canary": "scaled to 0"}


def _roll_back_canary(s3, cluster, report: dict, stable: dict | None) -> list[dict]:
    """Canary scaled to 0; the stable version, which keeps serving, checked again."""
    with phase(report, "rollback") as detail:
        detail |= _scale_down_canary(cluster)
        if not stable:
            return []
        after = check_pods(cluster, "stable", target=_target_of(stable), git_commit=stable["git_commit"],
                           smoke=_smoke_for(s3, stable))
        report["checks"] += [c | {"check": f"stable_{c['check']}"} for c in after]
        return after


def _decision_evidence(report: dict, stable_after: list[dict] | None) -> dict:
    """What the release hands `decide` besides the checks (the fixed rule ignores it). Never
    the human approval or the image's fault scenario. stable_after: the stable checks after
    an automatic rollback, or None."""
    target = report["target"]
    return {"deployment_id": report["deployment_id"], "run_id": target["run_id"],
            "model_sha256": target["model"]["sha256"], "before": report["before"],
            "replicas": {"stable": STABLE_REPLICAS, "canary": CANARY_REPLICAS},
            "automatic_rollback": None if stable_after is None else {"canary": "scaled to 0",
                                                                     "stable_checks": stable_after}}


def canary(s3, cluster, *, deployment_id: str, run_id: str, image: dict, requested: dict, decide=canary_rule,
           host_phases: list[dict] = (), ready_timeout_s: float = READY_TIMEOUT_S, sleep=time.sleep,
           placement: dict | None = None) -> dict:
    """Canary release of a run's candidate (the module docstring's steps 1 to 4). Returns the
    report: finished (refused, unchanged, rolled back, failed; the caller writes it), or open, with
    no outcome, when every check passed: the canary serves beside stable and `conclude` finishes
    it with a person's decision. `image` = {"ref": repo@digest, "git_commit", "fault"}; `decide`:
    records why a failed canary was rolled back (the fixed rule; tests pass others to exercise the floor);
    `placement`: what the person was told (place), refused if the endpoints have changed since."""
    report = new_report(deployment_id=deployment_id, kind="deploy", requested=requested)
    report["phases"] += list(host_phases)
    try:
        with phase(report, "resolve") as detail:
            ref = check_image(image["ref"])
            report["image"] = {"ref": ref, "git_commit": image["git_commit"], "fault": image.get("fault")}
            target, _ = resolve_target(s3, run_id, awaiting=True)
            report["target"], report["pipeline"] = target, target["pipeline"]
            smoke = load_smoke(s3, target["run_id"])
            if smoke is None or target["schema_sha256"] is None:
                raise ReleaseRefused(f"run {target['run_id']} has no input schema or smoke sample: it cannot be released")
            placed = place(s3, cluster, target["run_id"])
            told = ("kind", "number", "family", "beside")
            if placement is not None and [placed[k] for k in told] != [placement[k] for k in told]:
                raise ReleaseRefused(f"the endpoints changed since this was decided (now: {placement_words(placed)}): "
                                     "start this run again")
            report["endpoint"], cluster = placed, cluster.on(endpoint_numbered(placed["number"]))
            report["before"] = cluster_state(cluster)
            # A canary that passed waits for a person, for as long as that takes: another run of its
            # family must not replace it. The same run may (its step was interrupted and runs again).
            waiting = report["before"]["canary"]
            if waiting and waiting["replicas"] and waiting["model_run_id"] != target["run_id"]:
                raise ReleaseRefused(f"the canary of run {waiting['model_run_id']} is still running and waits for a "
                                     "decision: decide that run first, then start this one again")
            detail |= {"run_id": target["run_id"], "registration_approved_by": target["approval"]["approver"]}
    except ReleaseRefused as e:
        return finish(report, "refused", str(e))
    except Exception as e:
        return finish(report, "failed", f"resolve failed: {e}")

    stable = _live(report["before"]["stable"])
    if stable and stable["image"] == ref and stable["model_sha256"] == target["model"]["sha256"]:
        report["after"] = report["before"]
        return finish(report, "unchanged", f"stable already serves {target['run_id']} with image {ref}")

    git_commit = image["git_commit"]
    try:
        with phase(report, "canary") as detail:
            cluster.apply(deployment_manifest(endpoint=cluster.endpoint, family=placed["family"], track="canary",
                                              replicas=CANARY_REPLICAS, image=ref, target=target,
                                              deployment_id=deployment_id, git_commit=git_commit))
            detail["replicas"] = {"canary": CANARY_REPLICAS, "stable": stable["ready_replicas"] if stable else 0}
        with phase(report, "checks") as detail:
            checks = report["checks"]
            checks.append(wait_ready(cluster, "canary", ref, timeout_s=ready_timeout_s, sleep=sleep))
            if checks[-1]["passed"]:
                checks += check_pods(cluster, "canary", target=target, git_commit=git_commit, smoke=smoke)
            if all(c["passed"] for c in checks):
                other = bool(stable) and _schema_sha(_metadata(s3, stable["model_run_id"])) != target["schema_sha256"]
                checks.append(check_traffic(cluster, smoke, other_schema=other))
            detail["passed"] = passed = all(c["passed"] for c in checks)
        if passed:
            return report   # open: the canary serves beside stable until the person's decision (conclude)
        canary_checks = list(checks)
        # Automatic rollback: a failed check removes the canary before anything else is
        # decided, so a wrong canary never keeps serving.
        after = _roll_back_canary(s3, cluster, report, stable)
        report["decision"] = _validated_decision(decide(canary_checks, _decision_evidence(report, after)),
                                                 canary_checks)
        report["after"] = cluster_state(cluster)
        broken = [c for c in after if not c["passed"]]
        if broken:
            return finish(report, "failed", f"canary rolled back ({report['decision']['reason']}), but the stable "
                          f"version fails {broken[0]['check']} on {broken[0]['target']}: {broken[0]['summary']}")
        return finish(report, "rolled_back", report["decision"]["reason"])
    except Exception as e:
        return _failed(cluster, report, e)


def conclude(s3, cluster, report: dict, decision: dict, *, approval: dict, ready_timeout_s: float = READY_TIMEOUT_S,
             sleep=time.sleep) -> dict:
    """The person's decision on a canary that passed (the module docstring's step 5). `decision`:
    {"decision": promote | rollback, "reason", "decided_by"}; `approval`: who decided, for the
    report. Returns the finished report; the caller writes it."""
    report = copy.deepcopy(report)
    target, ref, git_commit = report["target"], report["image"]["ref"], report["image"]["git_commit"]
    stable, cluster = _live(report["before"]["stable"]), cluster.on(endpoint_numbered(report["endpoint"]["number"]))
    try:
        report["decision"] = _validated_decision(decision, report["checks"])
        report["target"]["approval"] = approval
        if decision["decision"] == "rollback":
            after = _roll_back_canary(s3, cluster, report, stable)
            report["after"] = cluster_state(cluster)
            broken = [c for c in after if not c["passed"]]
            if broken:
                return finish(report, "failed", f"canary rolled back ({decision['reason']}), but the stable "
                              f"version fails {broken[0]['check']} on {broken[0]['target']}: {broken[0]['summary']}")
            return finish(report, "rolled_back", decision["reason"])

        smoke = load_smoke(s3, target["run_id"])
        with phase(report, "promote") as detail:
            cluster.apply(deployment_manifest(endpoint=cluster.endpoint, family=report["endpoint"]["family"],
                                              track="stable", replicas=STABLE_REPLICAS, image=ref, target=target,
                                              deployment_id=report["deployment_id"], git_commit=git_commit))
            promoted = [wait_ready(cluster, "stable", ref, timeout_s=ready_timeout_s * 2, sleep=sleep)]
            if promoted[0]["passed"]:
                promoted += check_pods(cluster, "stable", target=target, git_commit=git_commit, smoke=smoke)
            report["checks"] += [c | {"check": f"stable_{c['check']}"} for c in promoted]
            detail["passed"] = all(c["passed"] for c in promoted)
        if not detail["passed"]:
            with phase(report, "rollback") as rb:
                rb |= _undo_stable(cluster, stable)
                rb |= _scale_down_canary(cluster)
            report["after"] = cluster_state(cluster)
            failed = next(c for c in promoted if not c["passed"])
            return finish(report, "rolled_back", f"promoted version failed {failed['check']} on {failed['target']}: "
                          f"{failed['summary']}")
        with phase(report, "retire_canary") as detail:
            detail |= _scale_down_canary(cluster)
        report["after"] = cluster_state(cluster)
        return finish(report, "promoted", f"{target['run_id']} serves all traffic: {decision['reason']}")
    except Exception as e:
        return _failed(cluster, report, e)


def _failed(cluster, report: dict, error: Exception) -> dict:
    """Leave no half-released canary in the traffic, then record what the cluster runs."""
    try:
        _scale_down_canary(cluster)
        report["after"] = cluster_state(cluster)
    except Exception as cleanup:
        report["after"] = {"error": f"could not read the cluster after the failure: {cleanup}"}
    return finish(report, "failed", f"{type(error).__name__}: {str(error)[:500]}")


def _target_of(state: dict) -> dict:
    return {"run_id": state["model_run_id"], "model": {"sha256": state["model_sha256"]}}


def _smoke_for(s3, state: dict) -> dict | None:
    """The smoke sample of the version a Deployment runs, from the registry (None: health only)."""
    target, _ = resolve_target(s3, state["model_run_id"], awaiting=True)
    if target["model"]["sha256"] != state["model_sha256"]:
        raise ReleaseRefused(f"the cluster runs {state['model_run_id']} with model {state['model_sha256'][:12]}, "
                             f"the registry recorded {target['model']['sha256'][:12]}")
    return load_smoke(s3, state["model_run_id"])


def _undo_stable(cluster, before: dict | None) -> dict:
    """Back to the stable revision that served before this release (none: scale to 0)."""
    if before is None:
        cluster.scale(cluster.endpoint.stable, 0)
        return {"stable": "no earlier version: scaled to 0"}
    cluster.rollout_undo(cluster.endpoint.stable, before["revision"])
    return {"stable": f"rolled back to revision {before['revision']}"}


def rollback(s3, cluster, *, deployment_id: str, requested: dict, family: str, ready_timeout_s: float = READY_TIMEOUT_S,
             sleep=time.sleep) -> dict:
    """Manual rollback of one family (an operator's decision, with a reason): its stable Deployment
    goes back to the revision before the current one. Refused if there is none, if that revision
    served another family (an endpoint can be reused after a retire), or if its model no longer has
    a recorded approval (a test model is released without one: it never enters production) or its
    file does not match the registry."""
    if not str(requested.get("reason", "")).strip():
        raise ValueError("a manual rollback needs a reason")
    report = new_report(deployment_id=deployment_id, kind="rollback", requested=requested)
    try:
        with phase(report, "resolve") as detail:
            endpoint = _endpoint_of(cluster, family)
            cluster, report["endpoint"] = cluster.on(endpoint), _placement("rollback", endpoint, family)
            report["before"] = cluster_state(cluster)
            current = _live(report["before"]["stable"])
            if current is None:
                raise ReleaseRefused(f"family {family} has no stable version to roll back")
            earlier = [r for r in history(cluster) if r["revision"] < current["revision"]]
            if not earlier:
                raise ReleaseRefused(f"the stable Deployment has no revision before {current['revision']}")
            previous = earlier[-1]
            if previous["family"] != family:
                raise ReleaseRefused(f"revision {previous['revision']} served another family ({previous['family']}): "
                                     f"family {family} has nothing to go back to")
            test_model = bool(_metadata(s3, previous["model_run_id"]).get("is_test"))
            target, _ = resolve_target(s3, previous["model_run_id"], awaiting=test_model)
            if target["model"]["sha256"] != previous["model_sha256"]:
                raise ReleaseRefused(f"revision {previous['revision']} runs model {previous['model_sha256']}, "
                                     f"the registry recorded {target['model']['sha256']} for {target['run_id']}")
            report["target"], report["pipeline"] = target, target["pipeline"]
            report["image"] = {"ref": previous["image"], "git_commit": previous["git_commit"], "fault": None}
            smoke = load_smoke(s3, target["run_id"])
            detail |= {"from_revision": current["revision"], "to_revision": previous["revision"]}
    except ReleaseRefused as e:
        return finish(report, "refused", str(e))
    except Exception as e:
        return finish(report, "failed", f"resolve failed: {e}")

    report["decision"] = {"decision": "rollback", "reason": requested["reason"],
                          "decided_by": f"operator:{requested['by']}", "details": {}}
    try:
        with phase(report, "rollback") as detail:
            cluster.rollout_undo(cluster.endpoint.stable, previous["revision"])
            detail |= _scale_down_canary(cluster)
        with phase(report, "checks") as detail:
            checks = report["checks"]
            checks.append(wait_ready(cluster, "stable", previous["image"], timeout_s=ready_timeout_s * 2, sleep=sleep))
            if checks[-1]["passed"]:
                checks += check_pods(cluster, "stable", target=target, git_commit=previous["git_commit"], smoke=smoke)
            detail["passed"] = all(c["passed"] for c in checks)
        report["after"] = cluster_state(cluster)
        if not detail["passed"]:
            failed = next(c for c in checks if not c["passed"])
            return finish(report, "failed", f"rolled back to revision {previous['revision']}, but {failed['check']} "
                          f"failed on {failed['target']}: {failed['summary']}")
        return finish(report, "rolled_back", f"stable back to revision {previous['revision']} "
                      f"({target['run_id']}): {requested['reason']}")
    except Exception as e:
        try:
            report["after"] = cluster_state(cluster)
        except Exception as cleanup:
            report["after"] = {"error": f"could not read the cluster after the failure: {cleanup}"}
        return finish(report, "failed", f"{type(e).__name__}: {str(e)[:500]}")


def restore(s3, cluster, *, deployment_id: str, requested: dict, endpoint_number: int, family: str, run_id: str,
            ready_timeout_s: float = READY_TIMEOUT_S, sleep=time.sleep) -> dict:
    """Bring an endpoint back to a model it served before (the demo reset, host/demo_reset.py): its
    stable Deployment returns to the revision Kubernetes keeps for `run_id`, with STABLE_REPLICAS pods,
    after the same re-checks as a manual rollback (approval, or a test model; file against the registry;
    same family), then every stable pod is checked. Unlike rollback it names the model, so it can go back
    several revisions, and it works on a retired endpoint (scaled to 0). Refused if the endpoint serves
    another family (retire it first), if a canary waits for a person, or if no kept revision runs that
    model (start a run on its dataset again). Nothing is deleted; the report is a rollback's."""
    if not str(requested.get("reason", "")).strip():
        raise ValueError("a manual rollback needs a reason")
    report = new_report(deployment_id=deployment_id, kind="rollback", requested=requested)
    try:
        with phase(report, "resolve") as detail:
            endpoint = endpoint_numbered(endpoint_number)
            cluster, report["endpoint"] = cluster.on(endpoint), _placement("rollback", endpoint, family)
            report["before"] = before = cluster_state(cluster)
            waiting = _live(before["canary"])
            if waiting:
                raise ReleaseRefused(f"the canary of run {waiting['model_run_id']} waits for a decision on "
                                     f"{endpoint.address}: decide that run first")
            current = _live(before["stable"])
            if current and current["family"] != family:
                raise ReleaseRefused(f"{endpoint.address} serves family {current['family']}: retire it first")
            kept = [r for r in history(cluster) if r["model_run_id"] == run_id]
            if not kept:
                raise ReleaseRefused(f"no revision kept on {endpoint.address} runs {run_id}: start a run on its "
                                     "dataset again")
            revision = kept[-1]
            if revision["family"] != family:
                raise ReleaseRefused(f"revision {revision['revision']} of {run_id} served family {revision['family']}, "
                                     f"not {family}")
            test_model = bool(_metadata(s3, run_id).get("is_test"))
            target, _ = resolve_target(s3, run_id, awaiting=test_model)
            if target["model"]["sha256"] != revision["model_sha256"]:
                raise ReleaseRefused(f"revision {revision['revision']} runs model {revision['model_sha256']}, "
                                     f"the registry recorded {target['model']['sha256']} for {run_id}")
            report["target"], report["pipeline"] = target, target["pipeline"]
            template = before["stable"]
            undo = template["model_run_id"] != run_id   # the template already runs it: only the pods are missing
            image = revision["image"] if undo else template["image"]
            git_commit = revision["git_commit"] if undo else template["git_commit"]
            report["image"] = {"ref": image, "git_commit": git_commit, "fault": None}
            smoke = load_smoke(s3, run_id)
            detail |= {"from_revision": current["revision"] if current else None,
                       "to_revision": revision["revision"] if undo else template["revision"], "to_run": run_id}
            unchanged = (not undo and current is not None and current["replicas"] == STABLE_REPLICAS
                         and current["ready_replicas"] == STABLE_REPLICAS)
    except ReleaseRefused as e:
        return finish(report, "refused", str(e))
    except Exception as e:
        return finish(report, "failed", f"resolve failed: {e}")
    if unchanged:
        report["after"] = before
        return finish(report, "unchanged", f"{endpoint.address} already serves {run_id} with {STABLE_REPLICAS} pods ready")

    report["decision"] = {"decision": "rollback", "reason": requested["reason"],
                          "decided_by": f"operator:{requested['by']}", "details": {"to_run": run_id}}
    try:
        with phase(report, "rollback") as detail:
            if undo:
                cluster.rollout_undo(endpoint.stable, revision["revision"])
                detail["stable"] = f"rolled back to revision {revision['revision']}"
            if template["replicas"] != STABLE_REPLICAS:
                cluster.scale(endpoint.stable, STABLE_REPLICAS)
                detail["replicas"] = f"{template['replicas']} -> {STABLE_REPLICAS}"
        with phase(report, "checks") as detail:
            checks = report["checks"]
            checks.append(wait_ready(cluster, "stable", image, timeout_s=ready_timeout_s * 2, sleep=sleep))
            if checks[-1]["passed"]:
                checks += check_pods(cluster, "stable", target=target, git_commit=git_commit, smoke=smoke)
            detail["passed"] = all(c["passed"] for c in checks)
        report["after"] = cluster_state(cluster)
        if not detail["passed"]:
            failed = next(c for c in checks if not c["passed"])
            return finish(report, "failed", f"back to {run_id}, but {failed['check']} failed on {failed['target']}: "
                          f"{failed['summary']}")
        return finish(report, "rolled_back", f"{endpoint.address} serves {run_id} again ({STABLE_REPLICAS} pods): "
                      f"{requested['reason']}")
    except Exception as e:
        try:
            report["after"] = cluster_state(cluster)
        except Exception as cleanup:
            report["after"] = {"error": f"could not read the cluster after the failure: {cleanup}"}
        return finish(report, "failed", f"{type(e).__name__}: {str(e)[:500]}")


def retire(s3, cluster, *, deployment_id: str, requested: dict, family: str) -> dict:
    """Retire a family (an operator's decision, with a reason): its endpoint scaled to 0, free for
    another family. Nothing is deleted, and the family's registry pointer stays. Refused while a canary of
    that family waits for a person: that run must be decided first."""
    if not str(requested.get("reason", "")).strip():
        raise ValueError("retiring a family needs a reason")
    report = new_report(deployment_id=deployment_id, kind="retire", requested=requested)
    try:
        with phase(report, "resolve") as detail:
            endpoint = _endpoint_of(cluster, family)
            cluster, report["endpoint"] = cluster.on(endpoint), _placement("retire", endpoint, family)
            report["before"] = cluster_state(cluster)
            waiting = _live(report["before"]["canary"])
            if waiting:
                raise ReleaseRefused(f"the canary of run {waiting['model_run_id']} waits for a decision: decide that "
                                     "run first")
            detail["address"] = endpoint.address
    except ReleaseRefused as e:
        return finish(report, "refused", str(e))
    except Exception as e:
        return finish(report, "failed", f"resolve failed: {e}")
    try:
        with phase(report, "retire") as detail:
            cluster.scale(endpoint.stable, 0)
            detail["stable"] = "scaled to 0"
        report["after"] = cluster_state(cluster)
        return finish(report, "retired", f"family {family} is retired, {endpoint.address} is free: {requested['reason']}")
    except Exception as e:
        return _failed(cluster, report, e)


def model_b64(model_bytes: bytes) -> str:
    """The model file for the host-side image build (host/release.py)."""
    return base64.b64encode(model_bytes).decode()
