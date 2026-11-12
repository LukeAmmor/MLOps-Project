"""Unit tests (no network, no Docker, no cluster) for the preflight (host/preflight.py): each check's
OK, WARN and FAIL lines from canned answers, the endpoints against the demo state, and the exit code."""
import json
import subprocess
import urllib.error

import pytest

from host import preflight

RUN_1, SHA_1 = "agentic-20261110T191219Z-70d268", "b" * 64
STATE = {"endpoints": [
    {"endpoint": 1, "address": "localhost:8080", "family": "breastcancer", "run_id": RUN_1, "model_sha256": SHA_1},
    {"endpoint": 3, "address": "localhost:8082", "family": None, "run_id": None, "model_sha256": None}]}


def done(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def node(ready="True"):
    return {"metadata": {"name": "docker-desktop"},
            "status": {"conditions": [{"type": "Ready", "status": ready}], "nodeInfo": {"kubeletVersion": "v1.36.1"}}}


def test_docker_answers_or_says_what_to_check(monkeypatch):
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("29.8.1\n"))
    assert preflight.check_docker() == {"status": "OK", "check": "Docker", "detail": "engine 29.8.1"}
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("", 1, "Cannot connect to the Docker daemon"))
    failed = preflight.check_docker()
    assert failed["status"] == "FAIL" and "WSL integration" in failed["detail"]


@pytest.mark.parametrize("nodes, status", [([node()], "OK"), ([node("False")], "FAIL"), ([], "FAIL")])
def test_kubernetes_needs_every_node_ready(monkeypatch, nodes, status):
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/local/bin/kubectl")
    calls = []
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: calls.append(cmd) or done(json.dumps({"items": nodes})))
    assert preflight.check_kubernetes()["status"] == status
    assert calls == [["kubectl", "--context", "docker-desktop", "get", "nodes", "-o", "json"]]   # read-only


def test_ollama_is_asked_from_a_container_without_credentials(monkeypatch):
    calls = []
    out = {"ollama_version": "0.40.16", "model_digest": "56671c2ab938ff", "loaded": False}
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: calls.append(cmd) or done(json.dumps(out) + "\n"))
    result = preflight.check_ollama()
    assert result["status"] == "OK" and "not loaded yet" in result["detail"] and "--warm" in result["detail"]
    [cmd] = calls
    assert cmd[:5] == ["docker", "run", "--rm", "--network", "bridge"] and preflight.PIPELINE_IMAGE in cmd
    assert not any("SECRET" in part or "S3_" in part for part in cmd) and cmd[-1] == "check"


def test_a_missing_model_fails_the_ollama_check(monkeypatch):
    error = "agents.llm.LLMError: model qwen3.5:9b is not available in Ollama at http://host.docker.internal:11434"
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("", 1, f"Traceback ...\n{error}\n"))
    result = preflight.check_ollama()
    assert result["status"] == "FAIL" and "not available" in result["detail"]


def test_warm_loads_the_model(monkeypatch):
    out = {"ollama_version": "0.40.16", "model_digest": "56671c2ab938", "loaded": False, "warm_load_s": 81.2}
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done(json.dumps(out)) if cmd[-1] == "warm" else None)
    assert "loaded now (load 81.2 s)" in preflight.check_ollama(warm=True)["detail"]


@pytest.mark.parametrize("cut", [False, True])
def test_the_warm_probe_accepts_an_answer_cut_after_its_one_token(monkeypatch, capsys, cut):
    """Live, 2026-11-12: qwen answered "Reply with OK." in more than the one token asked for, the
    client raised "reply cut at num_predict", and the preflight said FAIL although the model loaded."""
    import io
    import sys
    import urllib.request

    from agents import llm

    reply = {"done_reason": "length" if cut else "stop", "load_s": 26.4}

    class FakeChat:
        url, model = "http://ollama:11434", "qwen3.5:9b"

        @classmethod
        def from_env(cls, **options):
            assert options["num_predict"] == 1
            return cls()

        def runtime(self):
            return {"ollama_version": "0.40.16", "model_digest": "56671c2ab938"}

        def __call__(self, messages, tools, timeout):
            if cut:
                raise llm.LLMError("reply cut at num_predict (1 tokens)", reply)
            return reply

    monkeypatch.setattr(llm, "OllamaChat", FakeChat)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b'{"models": []}'))
    monkeypatch.setattr(sys, "argv", ["-c", "warm"])
    exec(preflight.OLLAMA_PROBE, {})
    assert json.loads(capsys.readouterr().out)["warm_load_s"] == 26.4


def test_a_service_that_does_not_answer_fails(monkeypatch):
    def refused(url, timeout=5):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(preflight, "http_get", refused)
    assert preflight.check_http("MLflow", "http://localhost:5000/health")["status"] == "FAIL"
    interface = preflight.check_interface()
    assert interface["status"] == "FAIL" and "--profile ui up -d approval-ui" in interface["detail"]
    monkeypatch.setattr(preflight, "http_get", lambda url, timeout=5: (200, "ok"))
    assert preflight.check_interface()["status"] == "OK"


@pytest.mark.parametrize("processes, status, words", [
    ([(10, ["python3", "-m", "host.watcher", "--interface"])], "OK", "pid 10, with --interface"),
    ([(10, ["python3", "-m", "host.watcher"])], "FAIL", "without --interface"),
    ([], "FAIL", "not running"),
    ([(10, ["python3", "-m", "host.watcher", "--interface"]), (11, ["python3", "-m", "host.watcher", "--interface"])],
     "WARN", "2 watchers"),
    ([(12, ["vim", "host/watcher.py"])], "FAIL", "not running"),
])
def test_the_watcher_must_run_with_the_interface(processes, status, words):
    result = preflight.check_watcher(processes)
    assert result["status"] == status and words in result["detail"]


def test_the_runner_process_and_its_online_status(monkeypatch):
    processes = [(20, ["/home/u/actions-runner/bin/Runner.Listener", "run"])]
    monkeypatch.setattr(preflight.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(preflight, "_github_repo", lambda: "owner/repo")
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("mlops-wsl\tonline\tfalse\n"))
    assert preflight.check_runner(processes)["detail"] == "pid 20, online on GitHub as mlops-wsl"
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("mlops-wsl\toffline\tfalse\n"))
    assert preflight.check_runner(processes)["status"] == "FAIL"
    monkeypatch.setattr(preflight, "run", lambda cmd, timeout: done("", 1, "HTTP 403: Must have admin rights"))
    assert preflight.check_runner(processes)["status"] == "WARN"
    assert preflight.check_runner([])["status"] == "FAIL"


def answers(table):
    def http_get(url, timeout=5):
        answer = table.get(url)
        if answer is None:
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        return answer
    return http_get


def ready(family=b"breastcancer", run=RUN_1, sha=SHA_1):
    return 200, json.dumps({"status": "ready", "family": family.decode(), "model": {"run_id": run, "sha256": sha}})


def test_endpoints_are_checked_against_the_demo_state(monkeypatch):
    monkeypatch.setattr(preflight, "http_get", answers({"http://localhost:8080/health": (200, '{"status":"ok"}'),
                                                         "http://localhost:8080/ready": ready()}))
    first, third = preflight.check_endpoints(STATE)
    assert first["status"] == "OK" and "as in the demo state" in first["detail"]
    assert third == {"status": "WARN", "check": "endpoint localhost:8082", "detail": "free (no demo model for it yet)"}


def test_an_endpoint_serving_another_model_fails_and_names_the_reset(monkeypatch):
    other = "agentic-20261110T140701Z-aaf8ff"
    monkeypatch.setattr(preflight, "http_get", answers({"http://localhost:8080/health": (200, '{"status":"ok"}'),
                                                         "http://localhost:8080/ready": ready(run=other, sha="c" * 64)}))
    first, _ = preflight.check_endpoints(STATE)
    assert first["status"] == "FAIL" and other in first["detail"] and "host.demo_reset" in first["detail"]


def test_a_demo_endpoint_that_does_not_answer_fails(monkeypatch):
    monkeypatch.setattr(preflight, "http_get", answers({}))
    first, third = preflight.check_endpoints(STATE)
    assert first["status"] == "FAIL" and third["status"] == "WARN"


def test_a_model_on_an_endpoint_outside_the_demo_state_is_a_warning(monkeypatch):
    monkeypatch.setattr(preflight, "http_get", answers({"http://localhost:8082/health": (200, '{"status":"ok"}'),
                                                         "http://localhost:8082/ready": ready(b"bike")}))
    third = preflight.check_endpoints(STATE)[1]
    assert third["status"] == "WARN" and "--snapshot" in third["detail"]


def test_the_exit_code_counts_only_failures(monkeypatch, capsys):
    line = {"status": "OK", "check": "x", "detail": "d"}
    monkeypatch.setattr(preflight, "checks", lambda warm: [line, line | {"status": "WARN"}])
    assert preflight.main([]) == 0 and "1 OK, 1 WARN, 0 FAIL: ready to record" in capsys.readouterr().out
    monkeypatch.setattr(preflight, "checks", lambda warm: [line, line | {"status": "FAIL"}])
    assert preflight.main([]) == 1
