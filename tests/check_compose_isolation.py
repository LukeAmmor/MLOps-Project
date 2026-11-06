"""Static check of infra/docker-compose.yml: every pipeline step container (and the
recorder) gets only its own credentials and only the networks it needs, and none mounts
anything from the host. No service mounts experiments/ (it holds the Phase 5 upload ->
scenario mapping; setup and the unit tests mounted it until the Block L review). Only release gets the cluster credential and
the image with kubectl; the image registry listens on localhost only; no service gets
the Discord webhook URL, which stays on the host (host/notify.py). The five steps mount
one named volume, graph-state at /state (the paused runs' checkpoints), and nothing else;
the recorder and the relay mount nothing. The
interface has its own identity, the storage network only, its own image, no mount (no
Docker socket), and a port bound to localhost.

Runs on the host (standard library only), reading the fully interpolated
`docker compose config`. Secret values are compared in memory, never printed.

    python3 tests/check_compose_isolation.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.environ.get("MLOPS_ENV_FILE") or ROOT / ".env")  # as host/containers.py
STEPS = ["data", "training", "qa", "registry", "release"]
IDENTITIES = STEPS + ["recorder", "relay"]  # the recorder writes run records, the relay the interface's
                                            # mailbox (Block M); same isolation rules, no graph state
MLFLOW_STEPS = {"training", "registry", "recorder"}  # the recorder logs audit records
GRAPH_VOLUME = {"type": "volume", "source": "graph-state", "target": "/state"}
EXPERIMENTS_MOUNTS: set[str] = set()  # services allowed to see experiments/datasets.yaml: none
CLUSTER_STEPS = {"release"}  # the only service with a cluster credential and kubectl
KUBE_VARS = ("KUBE_API_SERVER", "KUBE_CA_DATA", "KUBE_TOKEN", "KUBECONFIG")
WEBHOOK_VARIABLE = "DISCORD_WEBHOOK_URL"
UI = "approval-ui"
UI_PORT = 8501


def env_file_value(key: str) -> str:
    for line in ENV_FILE.read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            return value.strip().strip("'\"")
    return ""


def main() -> int:
    config = json.loads(subprocess.run(
        ["docker", "compose", "--env-file", str(ENV_FILE), "-f", str(ROOT / "infra/docker-compose.yml"),
         "--profile", "pipeline", "--profile", "setup", "--profile", "test", "--profile", "ui",
         "config", "--format", "json"],
        check=True, capture_output=True, text=True,
    ).stdout)
    services = config["services"]
    root_secret = services["rustfs"]["environment"]["RUSTFS_SECRET_KEY"]
    mlflow_admin = services["mlflow"]["environment"]["MLFLOW_AUTH_ADMIN_PASSWORD"]
    mlflow_s3 = services["mlflow"]["environment"]["AWS_SECRET_ACCESS_KEY"]

    failures, secrets_seen = [], {}
    for step in IDENTITIES:
        env = services[step].get("environment", {})
        networks = set(services[step].get("networks", {}))

        def check(cond, msg):
            if not cond:
                failures.append(f"{step}: {msg}")

        check(env.get("S3_ACCESS_KEY") == f"pipeline-{step}", "S3_ACCESS_KEY is not its own user")
        secret = env.get("S3_SECRET_KEY", "")
        check(len(secret) >= 32, "S3_SECRET_KEY missing or short")
        secrets_seen.setdefault(secret, []).append(step)
        values = set(env.values())
        check(root_secret not in values, "holds the RustFS root secret")
        check(mlflow_s3 not in values, "holds the MLflow server's storage secret")
        check(mlflow_admin not in values, "holds the MLflow admin password")
        check(not any(k.startswith(("RUSTFS_", "AWS_ACCESS", "AWS_SECRET")) for k in env), "has root/AWS key variables")

        wants_mlflow = step in MLFLOW_STEPS
        check(("MLFLOW_TRACKING_PASSWORD" in env) == wants_mlflow, "MLflow credentials presence is wrong")
        check(("tracking" in networks) == wants_mlflow, f"tracking network membership is wrong ({sorted(networks)})")
        check(networks <= {"storage", "tracking"}, f"unexpected networks {sorted(networks)}")
        check("backend" not in networks, "attached to the backend network")
        volumes = [{k: v.get(k) for k in GRAPH_VOLUME} for v in services[step].get("volumes", [])]
        expected = [GRAPH_VOLUME] if step in STEPS else []
        check(volumes == expected, f"mounts {volumes}, expected {expected} (no host path: blinding, and only "
                                   "the steps share the graph state)")

        build = services[step].get("build", {})
        if step in CLUSTER_STEPS:
            check(len(env.get("KUBE_TOKEN", "")) >= 20, "KUBE_TOKEN empty: run python3 infra/k8s/setup_cluster.py")
            check(env.get("KUBE_CA_DATA", "") != "", "KUBE_CA_DATA empty: run python3 infra/k8s/setup_cluster.py")
            check(build.get("target") == "release" and services[step]["image"] == "mlops-release:local",
                  "must run the release image (pipeline image plus kubectl)")
        else:
            check(build.get("target") == "pipeline" and services[step]["image"] == "mlops-pipeline:local",
                  "must run the pipeline image (no kubectl)")

    ui, ui_env = services[UI], services[UI].get("environment", {})

    def ui_check(cond, msg):
        if not cond:
            failures.append(f"{UI}: {msg}")

    ui_check(ui_env.get("S3_ACCESS_KEY") == UI and len(ui_env.get("S3_SECRET_KEY", "")) >= 32,
             "must hold its own storage identity (approval-ui)")
    secrets_seen.setdefault(ui_env.get("S3_SECRET_KEY", ""), []).append(UI)
    ui_check(not {root_secret, mlflow_s3, mlflow_admin} & set(ui_env.values()), "holds a root or MLflow secret")
    ui_check(not any(k.startswith(("RUSTFS_", "AWS_ACCESS", "AWS_SECRET", "MLFLOW_TRACKING")) for k in ui_env),
             "has root, AWS or MLflow credential variables")
    ui_check("PIPELINE_STEP" not in ui_env, "poses as a pipeline step")
    ui_check(set(ui.get("networks", {})) == {"storage"}, f"networks {sorted(ui.get('networks', {}))}, expected storage")
    ui_check(not ui.get("volumes"), "mounts host paths")
    ui_check(ui.get("build", {}).get("target") == "ui" and ui["image"] == "mlops-approval-ui:local",
             "must run the ui image")
    ports = ui.get("ports", [])
    ui_check([(p.get("host_ip"), int(p.get("target"))) for p in ports] == [("127.0.0.1", UI_PORT)],
             "must publish only port 8501, on 127.0.0.1")

    kube_token = services["release"].get("environment", {}).get("KUBE_TOKEN")
    for name, service in services.items():
        env = service.get("environment", {})
        if name not in CLUSTER_STEPS:
            if any(k in env for k in KUBE_VARS):
                failures.append(f"{name}: has cluster variables (only {sorted(CLUSTER_STEPS)} may)")
            if kube_token and kube_token in set(env.values()):
                failures.append(f"{name}: holds the release cluster token")
            if service.get("build", {}).get("target") == "release":
                failures.append(f"{name}: runs the release image")

    webhook = env_file_value(WEBHOOK_VARIABLE)
    for name, service in services.items():
        env = service.get("environment", {})
        if WEBHOOK_VARIABLE in env or (webhook and any(webhook in str(v) for v in env.values())):
            failures.append(f"{name}: holds the Discord webhook URL (host only)")

    for port in services["image-registry"].get("ports", []):
        if port.get("host_ip") != "127.0.0.1":
            failures.append(f"image-registry: port {port.get('published')} is not bound to 127.0.0.1")

    for name, service in services.items():
        for volume in service.get("volumes", []):
            if not volume.get("source", "").rstrip("/").endswith("/experiments"):
                continue
            if name not in EXPERIMENTS_MOUNTS:
                failures.append(f"{name}: mounts experiments/ (no service may)")
            if not volume.get("read_only"):
                failures.append(f"{name}: experiments/ is mounted writable")

    graph = config.get("volumes", {}).get("graph-state", {})
    if graph.get("name") != "mlops-graph-state" or graph.get("external"):
        failures.append("volume graph-state: must be named mlops-graph-state (host/runs.py), managed by compose")

    for secret, steps in secrets_seen.items():
        if len(steps) > 1:
            failures.append(f"identities {steps} share the same S3 secret")

    for line in failures:
        print(f"FAIL  {line}")
    print(f"compose isolation: {'OK' if not failures else f'{len(failures)} problem(s)'} "
          f"for {len(STEPS)} steps, the recorder, the relay and the interface")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
