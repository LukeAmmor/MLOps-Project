"""Static check of infra/docker-compose.yml: every pipeline step container (and the
recorder) gets only its own credentials and only the networks it needs, and none mounts
anything from the host (experiments/ holds the upload -> scenario mapping, which
only setup and the unit tests may mount).

Runs on the host (standard library only), reading the fully interpolated
`docker compose config`. Secret values are compared in memory, never printed.

    python3 tests/check_compose_isolation.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ["data", "training", "qa", "registry", "release"]
IDENTITIES = STEPS + ["recorder"]  # the recorder writes run records; same isolation rules
MLFLOW_STEPS = {"training", "registry"}
EXPERIMENTS_MOUNTS = {"setup", "unit-tests"}  # services allowed to see experiments/datasets.yaml


def main() -> int:
    config = json.loads(subprocess.run(
        ["docker", "compose", "--env-file", str(ROOT / ".env"), "-f", str(ROOT / "infra/docker-compose.yml"),
         "--profile", "pipeline", "--profile", "setup", "--profile", "test", "config", "--format", "json"],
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
        check(not services[step].get("volumes"), "mounts host paths (blinding: steps must not see experiments/)")

    for name, service in services.items():
        for volume in service.get("volumes", []):
            if not volume.get("source", "").rstrip("/").endswith("/experiments"):
                continue
            if name not in EXPERIMENTS_MOUNTS:
                failures.append(f"{name}: mounts experiments/ (only {sorted(EXPERIMENTS_MOUNTS)} may)")
            if not volume.get("read_only"):
                failures.append(f"{name}: experiments/ is mounted writable")

    for secret, steps in secrets_seen.items():
        if len(steps) > 1:
            failures.append(f"steps {steps} share the same S3 secret")

    for line in failures:
        print(f"FAIL  {line}")
    print(f"compose isolation: {'OK' if not failures else f'{len(failures)} problem(s)'} "
          f"for {len(STEPS)} steps and the recorder")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
