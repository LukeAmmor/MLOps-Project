"""Operator setup of the serving namespace (host, standard library only):

    python3 infra/k8s/setup_cluster.py

The Kubernetes counterpart of the iam-init job: run once by the operator with the
admin context of Docker Desktop's cluster (docker-desktop), never by pipeline code.
1. applies namespace.yaml (restricted Pod Security, resource quota), release-rbac.yaml
   (the release identity: ServiceAccount, namespaced Role, token) and service.yaml;
2. waits for the token Kubernetes issues to the release ServiceAccount;
3. writes RELEASE_KUBE_TOKEN and RELEASE_KUBE_CA_DATA into .env, the only place the
   release container gets them from (infra/docker-compose.yml). Values are never printed.
Rerunnable: applying is idempotent and the token stays the same until its Secret is deleted.
"""
import base64
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ENV_FILE = ROOT / ".env"
CONTEXT = "docker-desktop"
NAMESPACE = "credit-serving"
MANIFESTS = ["namespace.yaml", "release-rbac.yaml", "service.yaml"]


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", "--context", CONTEXT, *args], check=True, capture_output=True,
                          text=True).stdout


def release_credentials(timeout_s: float = 30) -> dict[str, str]:
    deadline = time.monotonic() + timeout_s
    while True:
        token = kubectl("get", "secret", "release-token", "-n", NAMESPACE, "-o", "jsonpath={.data.token}")
        ca = kubectl("get", "secret", "release-token", "-n", NAMESPACE, "-o", "jsonpath={.data.ca\\.crt}")
        if token and ca:
            # The CA stays base64 (kubeconfig certificate-authority-data); the token is decoded.
            return {"RELEASE_KUBE_TOKEN": base64.b64decode(token).decode(), "RELEASE_KUBE_CA_DATA": ca}
        if time.monotonic() > deadline:
            raise SystemExit("the release token was not issued in time: kubectl -n credit-serving describe secret "
                             "release-token")
        time.sleep(1)


def update_env(values: dict[str, str]) -> list[str]:
    """Set each key in .env (replace its line or append it), keeping every other line."""
    if not ENV_FILE.exists():
        raise SystemExit(f"{ENV_FILE} missing: run python3 infra/init_env.py first")
    lines, changed = ENV_FILE.read_text().splitlines(), []
    for key, value in values.items():
        new = f"{key}={value}"
        index = next((i for i, line in enumerate(lines) if line.split("=", 1)[0].strip() == key), None)
        if index is None:
            lines.append(new)
            changed.append(key)
        elif lines[index] != new:
            lines[index] = new
            changed.append(key)
    ENV_FILE.write_text("\n".join(lines) + "\n")
    ENV_FILE.chmod(0o600)
    return changed


def main() -> int:
    print(kubectl("apply", *[a for m in MANIFESTS for a in ("-f", str(HERE / m))]).strip())
    changed = update_env(release_credentials())
    print(f"{ENV_FILE}: " + (f"set {', '.join(changed)}" if changed else "release credentials already current"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
