"""Preflight: is everything up before recording the demo? (standard library only)

    python3 -m host.preflight            one OK / WARN / FAIL line per check
    python3 -m host.preflight --warm     also load the agents' model in Ollama, so the first agent
                                         call in the video does not wait for it (about 80 s cold)

Checks, in order: Docker reachable; Kubernetes context docker-desktop with every node Ready; Ollama
reachable from a container (the way the step containers reach it, host.docker.internal:11434) with
qwen3.5:9b present, and whether it is loaded; RustFS, MLflow and the local image registry up; the
interface on localhost:8501; the host watcher running with --interface; the GitHub Actions runner
process running (and online, when the gh CLI can ask GitHub); each endpoint's /health, and /ready
compared with the demo state (host/demo_state.json: which family and model each endpoint serves).

Read-only: nothing is started, stopped or written (--warm only asks Ollama for one short reply). It
holds no credentials: the Ollama check runs in the pipeline image with no secret and no storage
network, and kubectl only reads the nodes. WARN does not fail the preflight (an endpoint with no
demo model yet, a runner whose online status could not be asked). Exit code: 0 no FAIL; 1 otherwise.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from host import demo_reset

PIPELINE_IMAGE = "mlops-pipeline:local"
OLLAMA_URL = "http://host.docker.internal:11434"     # infra/docker-compose.yml, x-step-env
OLLAMA_MODEL = "qwen3.5:9b"
K8S_CONTEXT = "docker-desktop"
SERVICES = (("RustFS", "http://localhost:9000/health/ready"),
            ("MLflow", "http://localhost:5000/health"),
            ("image registry", "http://localhost:5001/v2/"))
INTERFACE = "http://localhost:8501/_stcore/health"
ROOT = Path(__file__).resolve().parent.parent

# Runs in the pipeline image: the agents' own client (agents/llm.py), with their context size, so
# the model check and a warm-up load the model exactly as an agent call would.
OLLAMA_PROBE = r"""
import json, sys, urllib.request
from agents.llm import LLMError, OllamaChat
from agents.recommend import NUM_CTX
chat = OllamaChat.from_env(num_ctx=NUM_CTX, num_predict=1)
out = chat.runtime()
with urllib.request.urlopen(chat.url + "/api/ps", timeout=10) as r:
    out["loaded"] = any(m.get("name") == chat.model for m in json.load(r).get("models", []))
if sys.argv[1] == "warm":
    try:
        reply = chat([{"role": "user", "content": "Reply with OK."}], [], timeout=240)
    except LLMError as e:   # one token asked for: an answer cut after it still loaded the model
        if (e.reply or {}).get("done_reason") != "length":
            raise
        reply = e.reply
    out["warm_load_s"] = reply.get("load_s")
print(json.dumps(out))
"""


def run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def http_get(url: str, timeout: float = 5) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read(4096).decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(4096).decode(errors="replace")


def proc_cmdlines() -> list[tuple[int, list[str]]]:
    """(pid, argv) of every process this user can see (/proc, Linux)."""
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                argv = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            found.append((int(entry.name), [a.decode(errors="replace") for a in argv if a]))
    return found


def _result(status: str, name: str, detail: str) -> dict:
    return {"status": status, "check": name, "detail": detail}


def _error(e: Exception) -> str:
    if isinstance(e, subprocess.TimeoutExpired):
        return f"no answer after {e.timeout:.0f}s"
    return f"{type(e).__name__}: {e}"


# --- checks -------------------------------------------------------------------------------------

def check_docker() -> dict:
    try:
        res = run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        return _result("FAIL", "Docker", f"{_error(e)}; is Docker Desktop running with WSL integration on?")
    if res.returncode != 0 or not res.stdout.strip():
        return _result("FAIL", "Docker", (res.stderr.strip().splitlines() or ["no answer"])[-1]
                       + "; is Docker Desktop running with WSL integration on?")
    return _result("OK", "Docker", f"engine {res.stdout.strip()}")


def check_kubernetes() -> dict:
    name = f"Kubernetes ({K8S_CONTEXT})"
    if shutil.which("kubectl") is None:
        return _result("FAIL", name, "kubectl not found on the host")
    try:
        res = run(["kubectl", "--context", K8S_CONTEXT, "get", "nodes", "-o", "json"], timeout=20)
    except subprocess.TimeoutExpired as e:
        return _result("FAIL", name, f"{_error(e)}; is Kubernetes enabled in Docker Desktop?")
    if res.returncode != 0:
        return _result("FAIL", name, (res.stderr.strip().splitlines() or ["kubectl failed"])[-1])
    nodes = json.loads(res.stdout)["items"]
    ready = [n["metadata"]["name"] for n in nodes
             if any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"].get("conditions", []))]
    if not nodes or len(ready) != len(nodes):
        return _result("FAIL", name, f"{len(ready)} of {len(nodes)} node(s) Ready")
    version = nodes[0]["status"].get("nodeInfo", {}).get("kubeletVersion", "?")
    return _result("OK", name, f"{len(nodes)} node(s) Ready, {version}")


def check_ollama(warm: bool = False) -> dict:
    name = f"Ollama ({OLLAMA_MODEL}, from a container)"
    cmd = ["docker", "run", "--rm", "--network", "bridge", "-e", f"OLLAMA_URL={OLLAMA_URL}",
           "-e", f"OLLAMA_MODEL={OLLAMA_MODEL}", PIPELINE_IMAGE, "python", "-c", OLLAMA_PROBE, "warm" if warm else "check"]
    try:
        res = run(cmd, timeout=300 if warm else 90)
    except (OSError, subprocess.TimeoutExpired) as e:
        return _result("FAIL", name, _error(e))
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["the probe failed"])[-1]
        hint = "; build the images first (python3 -m host.runs start builds them)" if "Unable to find image" in res.stderr \
            else "; is Ollama running on Windows?"
        return _result("FAIL", name, last[-300:] + hint)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    detail = f"Ollama {out['ollama_version']}, model digest {str(out['model_digest'])[:12]}"
    if warm:
        return _result("OK", name, detail + f", loaded now (load {out.get('warm_load_s')} s)")
    if out["loaded"]:
        return _result("OK", name, detail + ", loaded in memory")
    return _result("OK", name, detail + ", not loaded yet: the first agent call waits ~80 s (use --warm)")


def check_http(name: str, url: str, expect: str | None = None) -> dict:
    try:
        code, body = http_get(url)
    except (OSError, ValueError) as e:
        return _result("FAIL", name, f"{url}: {_error(e)}")
    if code != 200 or (expect is not None and body.strip().lower() != expect):
        return _result("FAIL", name, f"{url}: HTTP {code} {body.strip()[:80]}")
    return _result("OK", name, url)


def check_interface() -> dict:
    res = check_http("interface", INTERFACE, expect="ok")
    if res["status"] == "FAIL":
        res["detail"] += ("; start it: docker compose --env-file .env -f infra/docker-compose.yml --profile ui "
                          "up -d approval-ui")
    return res


def _processes(word: str, processes=None) -> list[tuple[int, list[str]]]:
    return [(pid, argv) for pid, argv in (processes if processes is not None else proc_cmdlines())
            if any(word in a for a in argv) and pid != os.getpid()]


def check_watcher(processes=None) -> dict:
    found = [(pid, argv) for pid, argv in _processes("host.watcher", processes) if "-m" in argv]
    if not found:
        return _result("FAIL", "watcher", "not running; start it: python3 -m host.watcher --interface")
    with_interface = [pid for pid, argv in found if "--interface" in argv]
    if not with_interface:
        return _result("FAIL", "watcher", f"pid {found[0][0]} runs without --interface: the interface's decisions are "
                       "not picked up; restart it with python3 -m host.watcher --interface")
    if len(found) > 1:
        return _result("WARN", "watcher", f"{len(found)} watchers running (pids {', '.join(str(p) for p, _ in found)}): "
                       "keep one")
    return _result("OK", "watcher", f"pid {with_interface[0]}, with --interface")


def _github_repo() -> str | None:
    try:
        url = run(["git", "-C", str(ROOT), "remote", "get-url", "origin"], timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    tail = url.split("github.com", 1)[-1].lstrip(":/").removesuffix(".git")
    return tail if tail.count("/") == 1 else None


def check_runner(processes=None) -> dict:
    name = "GitHub Actions runner"
    found = _processes("Runner.Listener", processes)
    if not found:
        return _result("FAIL", name, "Runner.Listener not running; start it: cd ~/actions-runner && ./run.sh")
    detail = f"pid {found[0][0]}"
    repo = _github_repo()
    if shutil.which("gh") is None or repo is None:
        return _result("WARN", name, detail + "; online status not checked (gh CLI or GitHub remote missing)")
    try:
        res = run(["gh", "api", f"repos/{repo}/actions/runners", "--jq", ".runners[] | [.name, .status, .busy] | @tsv"],
                  timeout=20)
    except subprocess.TimeoutExpired as e:
        return _result("WARN", name, f"{detail}; online status not checked: {_error(e)}")
    if res.returncode != 0:
        return _result("WARN", name, f"{detail}; online status not checked: "
                       f"{(res.stderr.strip().splitlines() or ['gh failed'])[-1][:120]}")
    runners = [line.split("\t") for line in res.stdout.strip().splitlines() if line]
    online = [r for r in runners if len(r) == 3 and r[1] == "online"]
    if not online:
        return _result("FAIL", name, f"{detail}, but GitHub sees no runner online "
                       f"({', '.join(f'{r[0]} {r[1]}' for r in runners) or 'none registered'}): restart ./run.sh")
    return _result("OK", name, f"{detail}, online on GitHub as {', '.join(r[0] for r in online)}")


def check_endpoints(state: dict) -> list[dict]:
    """/health on each endpoint, then /ready (family and model) against the demo state."""
    results = []
    for want in state["endpoints"]:
        name = f"endpoint {want['address']}" + (f" ({want['family']})" if want["family"] else "")
        base = f"http://{want['address']}"
        try:
            code, body = http_get(base + "/health")
        except (OSError, ValueError) as e:
            if want["run_id"] is None:
                results.append(_result("WARN", name, "free (no demo model for it yet)"))
            else:
                results.append(_result("FAIL", name, f"/health: {_error(e)}; python3 -m host.demo_reset"))
            continue
        if code != 200 or json.loads(body or "{}").get("status") != "ok":
            results.append(_result("FAIL", name, f"/health: HTTP {code} {body.strip()[:80]}"))
            continue
        try:
            code, body = http_get(base + "/ready")
            ready = json.loads(body) if code == 200 else {}
        except (OSError, ValueError) as e:
            code, ready = None, {"error": _error(e)}
        if code != 200:
            results.append(_result("FAIL", name, f"/health ok but /ready answers {code}: {str(ready)[:80]}"))
            continue
        family, model = ready.get("family"), ready.get("model", {})
        serves = f"serves {family} {model.get('run_id')} (model {str(model.get('sha256'))[:12]})"
        if want["run_id"] is None:
            results.append(_result("WARN", name, f"/health ok, {serves}; not in the demo state "
                                                 "(python3 -m host.demo_reset --snapshot)"))
        elif (family, model.get("run_id"), model.get("sha256")) != (want["family"], want["run_id"], want["model_sha256"]):
            results.append(_result("FAIL", name, f"/health ok, but {serves}; the demo state says {want['run_id']}: "
                                                 "python3 -m host.demo_reset"))
        else:
            results.append(_result("OK", name, f"/health ok, {serves}, as in the demo state"))
    return results


def checks(warm: bool = False) -> list[dict]:
    results = [check_docker(), check_kubernetes(), check_ollama(warm)]
    results += [check_http(name, url) for name, url in SERVICES]
    results += [check_interface(), check_watcher(), check_runner()]
    try:
        state = demo_reset.load_state()
    except (OSError, ValueError, KeyError) as e:
        return results + [_result("FAIL", "demo state", f"{demo_reset.STATE_FILE.name}: {e}")]
    return results + check_endpoints(state)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--warm", action="store_true", help="also load the agents' model in Ollama (one short reply)")
    args = parser.parse_args(argv)
    results = checks(args.warm)
    for r in results:
        print(f"{r['status']:<5} {r['check']}: {r['detail']}")
    failed = [r for r in results if r["status"] == "FAIL"]
    warned = [r for r in results if r["status"] == "WARN"]
    print(f"\n{len(results) - len(failed) - len(warned)} OK, {len(warned)} WARN, {len(failed)} FAIL"
          + ("" if failed else ": ready to record"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
