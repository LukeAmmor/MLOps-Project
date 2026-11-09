"""Static checks of the GitHub Actions workflows (.github/workflows/): what CI may do on
the self-hosted runner. Human approval never runs in CI; actions are pinned by commit;
the job token is read-only; workflow inputs never become script text; every job
notifies when it fails before an orchestrator could; nothing waits without a limit;
every job runs only for the owner (the runner is on the owner's PC)."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
TRIGGERS = {"tests.yml": {"push", "workflow_dispatch"}, "release.yml": {"workflow_dispatch"},
            "pipeline.yml": {"workflow_dispatch"}}
MAX_JOB_MINUTES = 60
OWNER_ONLY = "github.actor == 'LukeAmmor'"  # Phase 6 Block 1, owner's rule: every job, every workflow


def load(path: Path) -> dict:
    workflow = yaml.safe_load(path.read_text())
    workflow["on"] = workflow.pop(True, workflow.get("on"))  # YAML 1.1 reads the key `on` as true
    return workflow


def steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_the_expected_workflows_exist():
    assert sorted(p.name for p in WORKFLOWS) == sorted(TRIGGERS)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_triggers_runner_token_and_cluster_access(path):
    workflow = load(path)
    assert set(workflow["on"]) == TRIGGERS[path.name]
    if "push" in workflow["on"]:
        assert workflow["on"]["push"] == {"branches": ["main"]}
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["env"]["KUBECONFIG"] == "/dev/null"  # never the runner user's admin context
    for job in workflow["jobs"].values():
        assert job["runs-on"] == ["self-hosted", "linux", "x64", "mlops-wsl"]
        assert 0 < job["timeout-minutes"] <= MAX_JOB_MINUTES


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_runs_only_for_the_owner(path):
    # A collaborator with write access could otherwise run code on the owner's machine,
    # by pushing (Tests) or by starting a workflow by hand.
    for name, job in load(path)["jobs"].items():
        assert job.get("if") == OWNER_ONLY, f"{path.name} job {name}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_actions_are_pinned_by_commit_and_keep_no_credentials(path):
    for step in steps(load(path)):
        if "uses" in step:
            assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", step["uses"]), step["uses"]
            if step["uses"].startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_inputs_never_become_script_text(path):
    for step in steps(load(path)):
        assert "${{" not in step.get("run", ""), f"expression in a script: {step.get('name')}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_secrets_stay_in_the_project_env_file(path):
    workflow = load(path)
    first = steps(workflow)[0]
    assert first["run"].strip() == 'echo "MLOPS_ENV_FILE=$HOME/MLOps-Project/.env" >> "$GITHUB_ENV"'
    assert "secrets." not in path.read_text()  # no GitHub secrets: the webhook and keys stay on the host


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_human_approval_never_runs_in_ci(path):
    for step in steps(load(path)):
        script = step.get("run", "")
        assert "approve" not in script, step.get("name")  # the owner approves, on the host
        assert "setup_cluster" not in script and "kubectl" not in script, step.get("name")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_notifies_a_failure_the_orchestrator_could_not_report(path):
    for job in load(path)["jobs"].values():
        last = job["steps"][-1]
        assert last["run"].strip() == "python3 -m host.notify job-failed"
        assert last["env"] == {"JOB_STATUS": "${{ job.status }}"}
        assert "failure()" in last["if"] and "cancelled()" in last["if"]
        orchestrator = [s["id"] for s in job["steps"] if s.get("id")]
        for step_id in orchestrator:  # it notifies by itself: no second message
            assert f"steps.{step_id}.outcome != 'failure'" in last["if"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_and_step_has_a_time_limit(path):
    for job in load(path)["jobs"].values():
        assert 0 < job["timeout-minutes"] <= MAX_JOB_MINUTES
        for step in job["steps"]:
            if step.get("id"):  # an orchestrator: its own stage limits, then the job's (a step
                # timeout would end as a failed step, which Notify takes as already reported)
                assert "timeout-minutes" not in step, step["id"]
            else:
                assert 0 < step["timeout-minutes"] < job["timeout-minutes"], step.get("name", step.get("uses"))

