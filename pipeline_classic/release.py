"""Release an approved model to Kubernetes (host side, standard library only).

    python3 -m pipeline_classic.release deploy [--run RUN_ID] [--fault crash|wrong_scores] [--out DIR]
    python3 -m pipeline_classic.release rollback --reason "..." [--out DIR]
    python3 -m pipeline_classic.release status

Like pipeline_classic/run.py it runs where Docker is and holds no credentials: it
builds images and starts the release step container, the only one with a cluster
credential (a ServiceAccount token limited by RBAC to the credit-serving namespace).
deploy:
  1. builds the pipeline and release images from the current commit (a tree with
     uncommitted changes to image files is refused unless --allow-dirty);
  2. release_prepare (release container): refuses unless the run (default: the
     registry's production model) has a recorded human approval and its model file
     matches the registry; hands over the verified file;
  3. builds the serving image (serving/Dockerfile: serving code + that model file),
     pushes it to the local registry and deploys it by digest. --fault adds a
     deliberately broken layer on top (serving/faults/), for the failing-deployment
     scenarios;
  4. release_deploy (release container): canary, checks, promote or roll back, and the
     deployment report in reports/deployments/<id>/report.json (tools/release.py). It
     runs with the decision layer of the pipeline that produced the run (registry
     metadata, as release_prepare read it): the fixed rule for a classic run
     (python -m pipeline_classic.steps), the release agent for an agentic one
     (python -m pipeline_agentic.steps), so each run is decided by one layer end to end.
     This orchestrator is shared by both pipelines.
rollback: the stable Deployment back to its previous revision, an operator's decision
with a reason. status: what the cluster serves.
deploy and rollback announce their outcome on Discord, and in the job summary under CI
(pipeline_classic/notify.py), unless --no-notify; also when they cannot finish.

Exit code: 0 promoted, unchanged or (rollback) rolled back; 2 rolled back by the
checks; 3 refused; 1 failed.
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

from agents import definitions
from pipeline_classic import notify
from pipeline_classic.run import (
    COMPOSE,
    DECISION_LAYER,
    IMAGE,
    ROOT,
    PipelineError,
    _out,
    announce,
    git_state,
    run_container,
    trigger,
)
from tools import run_record as rr

RELEASE_IMAGE = "mlops-release:local"
# tools/release.py (REPOSITORY), mirrored here: the host side imports no pipeline library.
REPOSITORY = "localhost:5001/mlops-serving"
FAULTS = ("crash", "wrong_scores")
EXIT_CODES = {"promoted": 0, "unchanged": 0, "rolled_back": 2, "refused": 3, "failed": 1}


def release_stage(stage: str, inputs: dict, timeout: float = 900, module: str = "pipeline_classic.steps") -> dict:
    cmd = COMPOSE + ["run", "--rm", "--no-deps", "-T", "release", "python", "-m", module, stage]
    res = run_container(cmd, inputs, stage, timeout=timeout)
    if res["status"] != "completed":
        raise PipelineError(f"{stage} failed:\n{res['error']}")
    return res["result"]["outputs"]


def release_layer(pipeline: str) -> tuple[str, dict]:
    """(steps module, decision layer record) that decide the release of a run of `pipeline`."""
    if pipeline == "classic":
        return "pipeline_classic.steps", DECISION_LAYER
    if pipeline == "agentic":
        return "pipeline_agentic.steps", definitions.decision_layer()
    raise PipelineError(f"the run comes from an unknown pipeline {pipeline!r}")


def build_step_images(commit: str) -> None:
    """Pipeline image and release image (the pipeline image plus kubectl), stamped with `commit`."""
    subprocess.run(COMPOSE + ["--profile", "pipeline", "build", "--quiet", "--build-arg", f"GIT_COMMIT={commit}",
                              "data", "release"], check=True)
    for image in (IMAGE, RELEASE_IMAGE):
        env = dict(item.split("=", 1) for item in json.loads(_out("docker", "image", "inspect", image))[0]
                   ["Config"]["Env"])
        if env.get("PIPELINE_GIT_COMMIT") != commit:
            raise PipelineError(f"{image} carries commit {env.get('PIPELINE_GIT_COMMIT')!r}, expected {commit}")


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


def build_serving_image(target: dict, model: bytes, commit: str, fault: str | None, phases: list[dict]) -> str:
    """Build and push the serving image for `target` (and the broken variant for --fault);
    returns the image to deploy, by digest."""
    run_id, sha = target["run_id"], target["model"]["sha256"]
    if hashlib.sha256(model).hexdigest() != sha:
        raise PipelineError(f"model file received from release_prepare does not match {sha}")
    tag = f"{REPOSITORY}:{run_id}-{commit[:12]}"
    # No provenance attestation: it carries build timestamps, so every build of the same
    # model and commit got a new digest and a repeat deploy was never "unchanged" (Block G).
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "model.skops").write_bytes(model)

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


def deploy(args, requested: dict) -> int:
    """`requested`: who and how (run.trigger); the model asked for is added here."""
    commit, dirty = git_state()  # serving/ included: it goes into the serving image
    if dirty and not args.allow_dirty:
        raise PipelineError("uncommitted changes in files that go into the images: commit them or pass --allow-dirty")
    build_step_images(commit)
    check_services()
    deployment_id = new_deployment_id()
    base = {"deployment_id": deployment_id, "target_run_id": args.run,
            "requested": requested | {"target": args.run or "production"}}

    prepared = release_stage("release_prepare", base, timeout=300)
    if "report" in prepared:  # refused: the release step wrote the report, nothing was built
        return finish(prepared["report"], prepared["report_ref"], args)
    target = prepared["target"]
    module, decision_layer = release_layer(target["pipeline"])
    phases = []
    try:
        image = build_serving_image(target, base64.b64decode(prepared["model_b64"]), commit, args.fault, phases)
    except (subprocess.CalledProcessError, PipelineError) as e:
        failed = release_stage("release_failed", base | {"reason": f"image build or push failed: {str(e)[-300:]}",
                                                         "target": target, "host_phases": phases}, timeout=300)
        return finish(failed["report"], failed["report_ref"], args)

    deployed = release_stage("release_deploy", base | {
        "target_run_id": target["run_id"], "host_phases": phases, "decision_layer": decision_layer,
        "image": {"ref": image, "git_commit": commit, "fault": args.fault}}, module=module)
    return finish(deployed["report"], deployed["report_ref"], args)


def new_deployment_id() -> str:
    """deploy-<utc time>-<6 hex>, the shape tools/release.py checks."""
    return f"deploy-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    dep = sub.add_parser("deploy", help="canary release of an approved model")
    dep.add_argument("--run", help="run id of an approved candidate (default: the registry's production model)")
    dep.add_argument("--fault", choices=FAULTS, help="failing-deployment scenario: deploy a deliberately broken image")
    dep.add_argument("--allow-dirty", action="store_true", help="build images with uncommitted changes")
    back = sub.add_parser("rollback", help="stable Deployment back to its previous revision")
    back.add_argument("--reason", required=True, help="why (kept in the deployment report)")
    for p in (dep, back):
        p.add_argument("--by", default=None, help="who asks (default: the GitHub user under CI, else git user.name)")
        p.add_argument("--out", type=Path, help="also write the deployment report to this directory")
        p.add_argument("--no-notify", action="store_true", help="no Discord message")
    sub.add_parser("status", help="what the cluster serves")
    args = parser.parse_args()

    if args.command == "status":
        print(json.dumps(release_stage("release_status", {}, timeout=120), indent=2))
        return 0
    try:
        return release(args)
    except Exception as e:
        what = "Manual rollback" if args.command == "rollback" else f"Release of {args.run or 'production'}"
        announce(notify.error_message(what, str(e)), not args.no_notify)
        raise


def release(args) -> int:
    requested = trigger(args.by)
    if args.command == "deploy":
        if args.run is not None:
            try:
                rr.check_run_id(args.run)
            except rr.RunRecordError as e:
                raise PipelineError(str(e)) from None
        return deploy(args, requested)
    if not args.reason.strip():
        raise PipelineError("a manual rollback needs a reason")
    check_services()
    result = release_stage("release_rollback", {"deployment_id": new_deployment_id(),
                                                "requested": requested | {"reason": args.reason}})
    code = finish(result["report"], result["report_ref"], args)
    return 0 if result["report"]["outcome"]["status"] == "rolled_back" else code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (PipelineError, rr.RunRecordError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
