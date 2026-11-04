"""Static checks of the GitHub Actions workflows (.github/workflows/): what CI may do on
the self-hosted runner. Human approval never runs in CI; actions are pinned by commit;
the job token is read-only; workflow inputs never become script text; every job
notifies when it fails before an orchestrator could; nothing waits without a limit."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
TRIGGERS = {"tests.yml": {"push", "workflow_dispatch"}, "pipeline.yml": {"workflow_dispatch"},
            "release.yml": {"workflow_dispatch"}, "experiment.yml": {"workflow_dispatch"}}
# A Phase 5 session takes about 1.5 h (experiments/phase5_protocol.md, choice 16); every other job 60 min at most.
MAX_JOB_MINUTES = {"experiment.yml": 180}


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
        assert 0 < job["timeout-minutes"] <= MAX_JOB_MINUTES.get(path.name, 60)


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
        assert last["run"].strip() == "python3 -m pipeline_classic.notify job-failed"
        assert last["env"] == {"JOB_STATUS": "${{ job.status }}"}
        assert "failure()" in last["if"] and "cancelled()" in last["if"]
        orchestrator = [s["id"] for s in job["steps"] if s.get("id")]
        for step_id in orchestrator:  # it notifies by itself: no second message
            assert f"steps.{step_id}.outcome != 'failure'" in last["if"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_and_step_has_a_time_limit(path):
    for job in load(path)["jobs"].values():
        assert 0 < job["timeout-minutes"] <= MAX_JOB_MINUTES.get(path.name, 60)
        for step in job["steps"]:
            if step.get("id"):  # an orchestrator: its own stage limits, then the job's (a step
                # timeout would end as a failed step, which Notify takes as already reported)
                assert "timeout-minutes" not in step, step["id"]
            else:
                assert 0 < step["timeout-minutes"] < job["timeout-minutes"], step.get("name", step.get("uses"))


def test_the_pipeline_workflow_runs_either_pipeline():
    workflow = load(ROOT / ".github" / "workflows" / "pipeline.yml")
    choice = workflow["on"]["workflow_dispatch"]["inputs"]["pipeline"]
    assert choice["type"] == "choice" and choice["options"] == ["classic", "agentic"] and choice["default"] == "classic"
    [run] = [step for step in steps(workflow) if step.get("id") == "pipeline"]
    assert run["env"]["PIPELINE"] == "${{ inputs.pipeline }}"
    for orchestrator in ("pipeline_classic.run", "pipeline_agentic.run"):
        assert f"orchestrator={orchestrator}" in run["run"]
    assert 'python3 -m "$orchestrator"' in run["run"]


def test_the_experiment_workflow_runs_the_pre_registered_commit_through_the_batch_driver():
    from experiments import phase5_batch

    workflow = load(ROOT / ".github" / "workflows" / "experiment.yml")
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["dry_run"]["type"] == "boolean" and inputs["dry_run"]["default"] is True  # a session is opted into
    [checkout] = [step for step in steps(workflow) if step.get("uses", "").startswith("actions/checkout@")]
    assert checkout["with"]["ref"] == phase5_batch.PREREGISTRATION_TAG  # whatever branch it is started from
    assert checkout["with"]["fetch-depth"] == 0  # tags and history: the driver checks them
    [run] = [step for step in steps(workflow) if step.get("id") == "experiment"]
    assert run["env"] == {"PIPELINE_REPEATS": "${{ inputs.pipeline_repeats }}",
                          "RELEASE_REPEATS": "${{ inputs.release_repeats }}", "DRY_RUN": "${{ inputs.dry_run }}"}
    assert 'python3 -m experiments.phase5_batch "${args[@]}"' in run["run"] and "--dry-run" in run["run"]
