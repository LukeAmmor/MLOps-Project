"""Unit tests (no network, no Docker) for the host side (host/): it needs only the
standard library, names only tasks that exist in their own step, starts them through
pipeline/tasks.py, checks every path the pipeline image contains, and records who
started it (manual or CI)."""
import ast
import re
import sys
from pathlib import Path

import pytest

from host import containers
from pipeline import tasks

ROOT = Path(__file__).resolve().parent.parent
HOST_DIR = ROOT / "host"
# The host runs where Docker is (WSL, the CI runner), with only the standard library.
HOST_MODULES = sorted(p.relative_to(ROOT).as_posix() for p in HOST_DIR.glob("*.py")) + [
    "tools/__init__.py", "tools/run_record.py", "tools/approval.py"]
PROJECT_STDLIB_ONLY = {"host", "tools", "tools.run_record", "tools.approval"}


def module_level_imports(path: str) -> list[str]:
    names = []
    for node in ast.parse((ROOT / path).read_text()).body:  # function-level imports run in containers
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [node.module] + [f"{node.module}.{a.name}" for a in node.names]
    return names


@pytest.mark.parametrize("path", HOST_MODULES)
def test_host_side_modules_import_only_the_standard_library(path):
    for name in module_level_imports(path):
        parent = name.rsplit(".", 1)[0]
        assert (name.split(".")[0] in sys.stdlib_module_names or name in PROJECT_STDLIB_ONLY
                or parent in PROJECT_STDLIB_ONLY or name.startswith("host.")), f"{path} imports {name} at module level"


def task_calls() -> list[tuple[str, str, str]]:
    """(module, task, step) for every run_task("task", "step", ...) and release_task("task", ...)
    call with literal names in host/."""
    found = []
    for path in HOST_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                args = [a.value if isinstance(a, ast.Constant) else None for a in node.args[:2]]
                if node.func.id == "run_task" and args[0]:
                    found.append((path.name, args[0], args[1]))
                elif node.func.id == "release_task" and args[0]:
                    found.append((path.name, args[0], "release"))
    return found


def test_the_host_names_only_tasks_that_exist_in_their_own_step():
    calls = task_calls()
    assert {task for _, task, _ in calls} >= {"approve", "release_prepare", "release_deploy", "release_failed",
                                              "release_rollback", "release_status"}
    for module, task, step in calls:
        assert task in tasks.TASKS, f"host/{module} starts an unknown task {task}"
        assert tasks.STEP_OF[task] == step, f"host/{module} starts {task} in {step}, not {tasks.STEP_OF[task]}"


def test_run_task_starts_the_tasks_module_in_the_steps_own_container(monkeypatch):
    started = []
    monkeypatch.setattr(containers, "run_container", lambda cmd, doc, label, timeout: started.append(cmd) or {})
    containers.run_task("release_status", "release", {})
    [cmd] = started
    assert cmd[:2] == ["docker", "compose"] and cmd[cmd.index("run"):] == [
        "run", "--rm", "--no-deps", "-T", "release", "python", "-m", "pipeline.tasks", "release_status"]


def test_the_dirty_tree_check_covers_everything_the_pipeline_image_copies():
    dockerfile = (ROOT / "infra" / "pipeline" / "Dockerfile").read_text()
    stage = dockerfile.split(" AS pipeline\n", 1)[1].split("\nFROM ", 1)[0]  # the step images' code (release adds kubectl)
    copied = re.findall(r"^COPY (?!--)(\S+?)/? ", stage, re.M)
    assert {"tools", "pipeline", "agents", "serving", "configs", "experiments", "tests"} <= set(copied)
    for path in copied:
        if not path.startswith("infra/"):
            assert path in containers.IMAGE_PATHS, f"{path} is in the image but not in the dirty-tree check"
    assert "host" not in copied  # host code runs on the host, never in a step container


CI_ENV = {"CI": "true", "GITHUB_ACTOR": "LukeAmmor", "GITHUB_SERVER_URL": "https://github.com",
          "GITHUB_REPOSITORY": "LukeAmmor/MLOps-Project", "GITHUB_RUN_ID": "42"}


def test_trigger_names_the_github_user_and_links_the_ci_run(monkeypatch):
    for key, value in CI_ENV.items():
        monkeypatch.setenv(key, value)
    assert containers.trigger() == {"by": "LukeAmmor", "via": "ci",
                                    "ci_run": "https://github.com/LukeAmmor/MLOps-Project/actions/runs/42"}
    assert containers.trigger("Amine Ammor")["by"] == "Amine Ammor"
    monkeypatch.delenv("GITHUB_RUN_ID")  # CI without a run to link: refuse rather than invent one
    with pytest.raises(containers.PipelineError, match="no GitHub Actions run"):
        containers.trigger()
    monkeypatch.setenv("CI", "false")
    assert containers.trigger("tester") == {"by": "tester", "via": "manual"}


def test_gate_ref_names_a_hashed_file_under_configs():
    ref = containers.gate_ref("configs/phase5/quality_gate.yaml")
    assert tasks.load_gate_ref(ref)["sha256"] == ref["sha256"]  # what the task checks in the image
    for bad in ("../README.md", "configs", "configs/missing.yaml"):
        with pytest.raises(containers.PipelineError, match="under configs/"):
            containers.gate_ref(bad)
