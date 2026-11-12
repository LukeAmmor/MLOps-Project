"""The host's part of releasing a model (standard library only).

    python3 -m host.release status [--family NAME]
    python3 -m host.release rollback --family NAME --reason "..." [--out DIR]
    python3 -m host.release retire --family NAME --reason "..." [--out DIR]
    python3 -m host.release restore --endpoint N --family NAME --run RUN_ID --reason "..." [--out DIR]

Like everything in host/ it runs where Docker is and holds no credentials: it builds images
and starts the release step container, the only one with a cluster credential (a
ServiceAccount token limited by RBAC to the model-serving namespace).

A model reaches the cluster only inside its run, as steps of the graph (pipeline/steps.py Release
and Promote), each after a person's decision. The one thing a container cannot do is build the
serving image (Docker is on the host), so before the release step the watcher calls
prepare_image: release_prepare (release container) checks the candidate and hands over the
verified model file and schema; the serving image (serving/Dockerfile: serving code + those two
files) is built and pushed to the local registry; the release step deploys it by digest. A test
run may name a fault: a deliberately broken layer on top (serving/faults/), to see the
automatic rollback.
status: what every endpoint serves, or one family's. rollback: a family's stable Deployment back
to its previous revision. retire: a family's endpoint scaled to 0, free for another family. restore:
an endpoint back to a model it served before, several revisions back or after a retire (the demo
reset, host/demo_reset.py). Each is an operator's decision with a reason; they announce their outcome on Discord, and in the job
summary under CI (host/notify.py), unless --no-notify; also when they cannot finish.

Exit code: 0 rolled back, retired or unchanged; 3 refused; 1 failed.
"""
import argparse
import base64
import hashlib
import json
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from host import notify
from host.containers import COMPOSE, ROOT, PipelineError, _out, announce, git_state, run_task, trigger
from tools import run_record as rr

RELEASE_IMAGE = "mlops-release:local"
# tools/release.py (REPOSITORY), mirrored here: the host side imports no pipeline library.
REPOSITORY = "localhost:5001/mlops-serving"
FAULTS = ("crash", "wrong_scores")
EXIT_CODES = {"rolled_back": 0, "retired": 0, "unchanged": 0, "refused": 3, "failed": 1}


def release_task(task: str, inputs: dict, timeout: float = 900) -> dict:
    """One release task (pipeline/tasks.py) in the release container; its outputs."""
    res = run_task(task, "release", inputs, timeout=timeout)
    if res["status"] != "completed":
        raise PipelineError(f"{task} failed:\n{res['error']}")
    return res["result"]["outputs"]


def check_services() -> None:
    """RustFS and the image registry must be up and healthy (steps run with --no-deps)."""
    raw = _out(*COMPOSE, "ps", "--format", "json", "rustfs", "image-registry")
    rows = json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line]
    health = {row["Service"]: row.get("Health") for row in rows}
    unhealthy = {s: health.get(s) for s in ("rustfs", "image-registry") if health.get(s) != "healthy"}
    if unhealthy:
        raise PipelineError(f"services not healthy: {unhealthy}; start them with docker compose up -d --wait")


def pushed_digest(tag: str) -> str:
    """repo@sha256:... of an image pushed to the local registry."""
    digests = json.loads(_out("docker", "image", "inspect", "--format", "{{json .RepoDigests}}", tag))
    matching = [d for d in digests or [] if d.startswith(REPOSITORY + "@sha256:")]
    if len(matching) != 1:
        raise PipelineError(f"{tag}: expected one digest in {REPOSITORY}, found {digests}")
    return matching[0]


def _timed(phases: list[dict], name: str, fn):
    """Run one host phase and record it as the report's phases do (tools/release.py)."""
    entry = {"phase": name, "started_at": rr.utc_now(), "ended_at": None, "duration_s": None,
             "status": "completed", "detail": {}}
    phases.append(entry)
    try:
        entry["detail"] = fn()
        return entry["detail"]
    except (subprocess.CalledProcessError, PipelineError) as e:
        entry["status"] = "failed"
        entry["detail"] = {"error": str(e)[-500:]}
        raise
    finally:
        entry["ended_at"] = rr.utc_now()
        entry["duration_s"] = rr.seconds_between(entry["started_at"], entry["ended_at"])


def build_serving_image(target: dict, model: bytes, schema: bytes, commit: str, fault: str | None,
                        phases: list[dict]) -> str:
    """Build and push the serving image for `target` (and the broken variant for a fault);
    returns the image to deploy, by digest."""
    run_id, sha = target["run_id"], target["model"]["sha256"]
    if hashlib.sha256(model).hexdigest() != sha:
        raise PipelineError(f"model file received from release_prepare does not match {sha}")
    if hashlib.sha256(schema).hexdigest() != target["schema_sha256"]:
        raise PipelineError(f"schema received from release_prepare does not match {target['schema_sha256']}")
    tag = f"{REPOSITORY}:{run_id}-{commit[:12]}"
    # No provenance attestation: it carries build timestamps, so every build of the same
    # model and commit got a new digest and a repeat deploy was never "unchanged" (Block G).
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "model.skops").write_bytes(model)
        (Path(tmp) / "schema.json").write_bytes(schema)

        def build():
            subprocess.run(["docker", "build", "--quiet", "--provenance=false", "-f", str(ROOT / "serving" / "Dockerfile"),
                            "--build-context", f"model={tmp}", "--build-arg", f"GIT_COMMIT={commit}",
                            "--build-arg", f"MODEL_RUN_ID={run_id}", "--build-arg", f"MODEL_SHA256={sha}",
                            "-t", tag, str(ROOT)], check=True, stdout=subprocess.DEVNULL)
            return {"tag": tag}

        _timed(phases, "build_image", build)

    def push():
        subprocess.run(["docker", "push", "--quiet", tag], check=True, stdout=subprocess.DEVNULL)
        return {"image": pushed_digest(tag)}

    image = _timed(phases, "push_image", push)["image"]
    if fault is None:
        return image

    broken = f"{tag}-fault-{fault}"

    def build_broken():
        subprocess.run(["docker", "build", "--quiet", "--provenance=false", "-f", str(ROOT / "serving" / "faults" / "Dockerfile"),
                        "--target", fault, "--build-arg", f"BASE={image}", "-t", broken,
                        str(ROOT / "serving" / "faults")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["docker", "push", "--quiet", broken], check=True, stdout=subprocess.DEVNULL)
        return {"base": image, "fault": fault, "image": pushed_digest(broken)}

    return _timed(phases, "build_broken_image", build_broken)["image"]


def summarize(report: dict) -> str:
    target = report.get("target") or {}
    lines = [f"{report['deployment_id']} ({report['kind']}): {report['outcome']['status']}: {report['outcome']['reason']}"]
    endpoint = report.get("endpoint")
    if endpoint:
        lines.append(f"  family {endpoint['family']} on {endpoint['address']}")
    if target:
        lines.append(f"  model {target['run_id']} approved by {target['approval']['approver']}"
                     f" at {target['approval']['at']}")
    for c in report["checks"]:
        lines.append(f"  [{'pass' if c['passed'] else 'FAIL'}] {c['check']:<16} {c['target']:<34} {c['summary']}")
    decision = report.get("decision") or {}
    if decision:
        lines.append(f"  decided by {decision['decided_by']}: {decision['decision']}")
    lines += [f"  concern ({c['raised_by']}): {c['concern']}" for c in decision.get("concerns", [])]
    written = (decision.get("agent") or {}).get("release_summary")
    if written:
        lines.append(f"  release summary: {written}")
    after = (report.get("after") or {}).get("stable")
    if after:
        lines.append(f"  stable now: {after['model_run_id']} {after['image']} (revision {after['revision']}, "
                     f"{after['ready_replicas']}/{after['replicas']} ready)")
    return "\n".join(lines)


def finish(report: dict, stored: dict, args) -> int:
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{report['deployment_id']}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\n" + summarize(report), file=sys.stderr)
    print(json.dumps({"deployment_id": report["deployment_id"], "outcome": report["outcome"], "report": stored}))
    announce(notify.release_message(report), not args.no_notify)
    return EXIT_CODES[report["outcome"]["status"]]


def prepare_image(run_id: str, by: str, fault: str | None = None) -> dict:
    """Before a run's release step: check the candidate, build and push its serving image. What
    the release step needs comes back ({"deployment_id", "image", "phases"}); a refusal or a build
    failure is written as a deployment report and raises PipelineError, which stops the run."""
    commit, dirty = git_state()  # serving/ included: it goes into the serving image
    if dirty:
        raise PipelineError("uncommitted changes in files that go into the images: commit them, then retry the run")
    check_services()
    deployment_id = new_deployment_id()
    base = {"deployment_id": deployment_id, "target_run_id": run_id,
            "requested": {"by": by, "via": "manual", "target": run_id}}
    prepared = release_task("release_prepare", base, timeout=300)
    if "report" in prepared:   # refused: the release step wrote the report, nothing was built
        raise PipelineError(f"release refused: {prepared['report']['outcome']['reason']}")
    phases: list[dict] = []
    try:
        image = build_serving_image(prepared["target"], base64.b64decode(prepared["model_b64"]),
                                    base64.b64decode(prepared["schema_b64"]), commit, fault, phases)
    except (subprocess.CalledProcessError, PipelineError) as e:
        release_task("release_failed", base | {"reason": f"image build or push failed: {str(e)[-300:]}",
                                               "target": prepared["target"], "host_phases": phases}, timeout=300)
        raise PipelineError(f"image build or push failed: {str(e)[-300:]}") from None
    return {"deployment_id": deployment_id, "image": {"ref": image, "git_commit": commit, "fault": fault},
            "phases": phases}


def new_deployment_id() -> str:
    """deploy-<utc time>-<6 hex>, the shape tools/release.py checks."""
    return f"deploy-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, about in (("rollback", "a family's stable Deployment back to its previous revision"),
                           ("retire", "a family's endpoint scaled to 0, free for another family"),
                           ("restore", "an endpoint back to a model it served before (the demo reset)")):
        operator = sub.add_parser(command, help=about)
        operator.add_argument("--family", required=True, help="the model family (see status)")
        if command == "restore":
            operator.add_argument("--endpoint", required=True, type=int, choices=(1, 2, 3),
                                  help="the endpoint (1 to 3: localhost:8080 to 8082)")
            operator.add_argument("--run", required=True, help="the run whose model the endpoint serves again")
        operator.add_argument("--reason", required=True, help="why (kept in the deployment report)")
        operator.add_argument("--by", default=None, help="who asks (default: the GitHub user under CI, else git user.name)")
        operator.add_argument("--out", type=Path, help="also write the deployment report to this directory")
        operator.add_argument("--no-notify", action="store_true", help="no Discord message")
    status = sub.add_parser("status", help="what every endpoint serves")
    status.add_argument("--family", default=None, help="only this family's endpoint")
    args = parser.parse_args()

    if args.command == "status":
        print(json.dumps(release_task("release_status", {"family": args.family}, timeout=120), indent=2))
        return 0
    try:
        return operate(args)
    except Exception as e:
        announce(notify.error_message(f"Manual {args.command}", str(e)), not args.no_notify)
        raise


def operate(args) -> int:
    """A rollback, a retire or a restore: the same request, a different release task."""
    requested = trigger(args.by)
    if not args.reason.strip():
        raise PipelineError(f"a manual {args.command} needs a reason")
    check_services()
    inputs = {"deployment_id": new_deployment_id(), "family": args.family, "requested": requested | {"reason": args.reason}}
    if args.command == "rollback":
        result = release_task("release_rollback", inputs)
    elif args.command == "retire":
        result = release_task("release_retire", inputs)
    else:
        result = release_task("release_restore", inputs | {"endpoint": args.endpoint, "run_id": args.run})
    return finish(result["report"], result["report_ref"], args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (PipelineError, rr.RunRecordError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
