"""Unit tests (no network) for the Discord notifications and CI job summaries
(pipeline_classic/notify.py): what each pipeline and release outcome says, and that the
webhook URL stays secret. Release messages are built from the recorded Block F reports."""
import json
import urllib.error
from pathlib import Path

import pytest

from pipeline_classic import notify

ROOT = Path(__file__).resolve().parent.parent
BLOCK_F = ROOT / "experiments" / "results" / "block_f"
URL = "https://discord.com/api/webhooks/123/secret-token"
CI_RUN = "https://github.com/LukeAmmor/MLOps-Project/actions/runs/42"
RUN = "classic-20261026T120000Z-abcdef"


def block_f_report(deployment_id: str) -> dict:
    return json.loads((BLOCK_F / f"{deployment_id}.json").read_text())


def record(status: str, stage: str = "qa", **trigger) -> dict:
    """The fields of a run record the messages read."""
    rules = {
        "data": [{"rule": "max_missing_ratio", "status": "fail", "value": 0.15, "threshold": 0.05, "detail": ""},
                 {"rule": "group_distribution", "status": "skipped", "value": None, "threshold": None,
                  "detail": "disabled in the gate config"},
                 {"rule": "required_schema", "status": "pass", "value": [], "threshold": None, "detail": ""}],
        "qa": [{"rule": "min_roc_auc", "status": "pass", "value": 0.7874, "threshold": 0.7, "detail": ""},
               {"rule": "max_fairness_gap", "status": "pass", "value": 0.0195, "threshold": 0.1, "detail": ""}],
    }
    return {"run_id": RUN, "dataset": {"id": "upload-02"}, "code": {"git_commit": "f" * 40}, "duration_s": 31.4,
            "gate": {"path": "configs/quality_gate.yaml",
                     "results": {s: {"stage": s, "rules": r} for s, r in rules.items()}},
            "trigger": {"by": "LukeAmmor", "via": "manual"} | trigger,
            "outcome": {"status": status, "stage": stage, "reason": f"{status} because"}}


# --- pipeline messages ----------------------------------------------------------------------

def test_awaiting_approval_shows_the_qa_evidence_and_how_to_decide():
    message = notify.pipeline_message(record("awaiting_approval"))
    assert message.startswith("⏳ **Pipeline run awaiting approval**: `" + RUN)
    assert "Upload `upload-02`, gate `configs/quality_gate.yaml`, commit `fffffff`" in message
    assert "- min_roc_auc: 0.7874 (threshold 0.7), pass" in message
    assert f"python3 -m pipeline_classic.approve {RUN} --decision approve" in message
    assert "Decide in the approval interface: http://localhost:8501" in message
    assert "CI run" not in message
    ci = notify.pipeline_message(record("awaiting_approval", via="ci", ci_run=CI_RUN))
    assert f"by LukeAmmor (ci)" in ci and ci.endswith(f"CI run: {CI_RUN}")


def test_a_stop_names_the_failed_rule_and_no_rule_that_did_not_run():
    message = notify.pipeline_message(record("stopped", stage="data"))
    assert "🛑 **Pipeline run stopped at data**" in message
    assert "- max_missing_ratio: 0.15 (threshold 0.05), fail" in message
    assert "group_distribution" not in message and "required_schema" not in message
    assert "approve" not in message


def test_the_agents_concerns_are_in_the_runs_one_message():
    concerns = [{"stage": "data", "concern": "Default rates differ by group.", "raised_by": "data_agent", "at": "t"},
                {"stage": "qa", "concern": "x" * 400, "raised_by": "qa_agent", "at": "t"}]
    message = notify.pipeline_message(record("awaiting_approval") | {"concerns": concerns})
    assert "⚠️ 2 concerns raised by the agents, for the approver:" in message
    assert "- data agent: Default rates differ by group." in message
    assert "- qa agent: " + "x" * 219 + "…" in message  # long concerns are shortened
    assert message.index("concerns raised") < message.index("Decide in the approval interface")
    assert "concern" not in notify.pipeline_message(record("awaiting_approval") | {"concerns": []})
    assert "concern" not in notify.pipeline_message(record("awaiting_approval"))  # classic records before Phase 4


def test_a_failure_names_the_stage():
    message = notify.pipeline_message(record("failed", stage="training"))
    assert "❌ **Pipeline run failed at training**" in message and "Reason: failed because" in message


# --- release messages (recorded Block F reports) --------------------------------------------

@pytest.mark.parametrize("deployment_id, expected", [
    ("deploy-20261026T205840Z-bc32d8", ["✅ **Release promoted**", "Model `classic-20261024T162052Z-f2f41d`, "
                                        "approved by Amine Ammor", "revision 1, 3/3 pods ready"]),
    ("deploy-20261026T210042Z-cd53d5", ["↩️ **Release rolled back automatically**",
                                        "deliberately broken: wrong_scores", "- failed check smoke on credit-api-canary",
                                        "Serving now: `classic-20261024T162052Z-f2f41d`, revision 1"]),
    ("deploy-20261026T210020Z-d756e5", ["↩️ **Release rolled back automatically**", "- failed check ready",
                                        "deliberately broken: crash"]),
    ("deploy-20261026T210150Z-efcac5", ["↩️ **Manual rollback done**", "Block F demo: return to the first v1 image",
                                        "revision 3"]),
    ("deploy-20261026T210003Z-40448f", ["⛔ **Release refused**", "is awaiting_approval"]),
])
def test_release_messages_say_what_happened_and_what_serves_now(deployment_id, expected):
    message = notify.release_message(block_f_report(deployment_id))
    assert message.startswith(expected[0])
    for text in expected[1:]:
        assert text in message, text
    assert "requested production" not in message  # schema 1 reports did not record the request


def test_a_release_message_says_who_decided():
    assert "Decided by fixed rules: promote" in notify.release_message(block_f_report("deploy-20261026T205840Z-bc32d8"))
    assert "Decided by operator LukeAmmor: rollback" in notify.release_message(
        block_f_report("deploy-20261026T210150Z-efcac5"))
    assert "Decided by" not in notify.release_message(block_f_report("deploy-20261026T210003Z-40448f"))  # refused


def test_a_release_message_names_the_requested_model_and_the_ci_run():
    report = block_f_report("deploy-20261026T210003Z-40448f")
    report["requested"] = {"by": "LukeAmmor", "via": "ci", "target": "classic-20261024T174003Z-2742c1",
                           "ci_run": CI_RUN}
    message = notify.release_message(report)
    assert "Requested classic-20261024T174003Z-2742c1 by LukeAmmor (ci)" in message
    assert message.endswith(f"CI run: {CI_RUN}")


def test_ci_fallback_message_says_failed_or_cancelled():
    env = {"GITHUB_WORKFLOW": "Pipeline", "GITHUB_SHA": "a" * 40, "GITHUB_EVENT_NAME": "workflow_dispatch",
           "GITHUB_ACTOR": "LukeAmmor", "GITHUB_SERVER_URL": "https://github.com",
           "GITHUB_REPOSITORY": "LukeAmmor/MLOps-Project", "GITHUB_RUN_ID": "42"}
    assert notify.job_failed_message(env | {"JOB_STATUS": "failure"}).startswith(
        "❌ **Workflow Pipeline failed** on commit `aaaaaaa` (workflow_dispatch by LukeAmmor)")
    cancelled = notify.job_failed_message(env | {"JOB_STATUS": "cancelled"})
    assert "was cancelled" in cancelled and cancelled.endswith(f"CI run: {CI_RUN}")
    assert notify.ci_run_url({}) is None


# --- delivery ---------------------------------------------------------------------------------

class Response:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def capture():
    sent = []

    def opener(request, timeout):
        sent.append(request)
        return Response()

    return sent, opener


def test_post_sends_json_that_can_mention_no_one():
    sent, opener = capture()
    assert notify.post(URL, "hello @everyone", opener)
    [request] = sent
    assert request.full_url == URL and request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("User-agent") == notify.USER_AGENT
    assert json.loads(request.data) == {"content": "hello @everyone", "allowed_mentions": {"parse": []}}


def test_long_messages_are_cut_to_discords_limit():
    sent, opener = capture()
    notify.post(URL, "x" * 3000, opener)
    assert len(json.loads(sent[0].data)["content"]) == notify.MAX_CONTENT


@pytest.mark.parametrize("error", [
    urllib.error.HTTPError(URL, 404, "Not Found", {}, None),
    urllib.error.URLError("Name or service not known"),
    TimeoutError("timed out"),
])
def test_a_failed_post_only_warns_and_never_shows_the_url(error, capsys):
    def opener(request, timeout):
        raise error

    assert notify.post(URL, "hello", opener) is False
    err = capsys.readouterr().err
    assert "notification:" in err and "secret-token" not in err and "webhooks" not in err


def test_webhook_url_comes_from_the_environment_or_the_env_file(tmp_path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text(f"OTHER=1\nDISCORD_WEBHOOK_URL='{URL}'\n")
    assert notify.webhook_url(env_file, {}) == URL
    assert notify.webhook_url(env_file, {"DISCORD_WEBHOOK_URL": URL + "-env"}) == URL + "-env"
    assert notify.webhook_url(tmp_path / "missing", {}) is None
    env_file.write_text("DISCORD_WEBHOOK_URL=\n")
    assert notify.webhook_url(env_file, {}) is None
    env_file.write_text("DISCORD_WEBHOOK_URL=https://example.com/hook-secret\n")
    assert notify.webhook_url(env_file, {}) is None  # only Discord webhooks
    assert "hook-secret" not in capsys.readouterr().err


def test_announce_writes_the_job_summary_and_posts_only_when_configured(tmp_path):
    summary = tmp_path / "summary.md"
    sent, opener = capture()
    env = {"GITHUB_STEP_SUMMARY": str(summary)}
    assert notify.announce("⏳ **title**\nline", env_file=tmp_path / "missing", environ=env, opener=opener) is False
    assert sent == [] and summary.read_text() == "⏳ **title**\n\nline\n\n"
    assert notify.announce("again", env_file=tmp_path / "missing", environ=env | {"DISCORD_WEBHOOK_URL": URL},
                           opener=opener) is True
    assert len(sent) == 1 and "again" in summary.read_text()
