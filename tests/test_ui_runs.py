"""Interface page 1, Runs (approval_ui/pages.py runs_page): the list of runs with their status
and progress, and the form that uploads a CSV and starts a run. AppTest against the in-process
world (tests/ui_pages.py); runs in the ui image (tests/run_unit_tests.sh)."""
import pytest

pytest.importorskip("streamlit")
from tests.mailbox_world import APPROVER  # noqa: E402
from tests.test_flow import churn_csv, mlflow_client  # noqa: E402,F401 - fixture
from tests.ui_pages import check, click, html_blocks, page, text, world  # noqa: E402,F401 - fixture
from tools import mailbox  # noqa: E402
from tools.storage import get_json, put_json, put_new  # noqa: E402


def test_empty_list_and_no_watcher_yet(world):
    at = page("runs")
    assert at.title[0].value == "Runs"
    assert "No run yet: upload a CSV above." in text(at)
    assert "No news from the watcher yet" in at.sidebar.warning[0].value


def test_the_form_needs_a_file_and_a_name(world):
    at = page("runs")
    at.form_submit_button[0].click().run()
    check(at)
    assert "Choose a CSV file and enter the approver's name." in at.error[0].value
    assert not world.s3.keys("interface")


def test_upload_starts_a_run_that_appears_paused_with_its_progress(world):
    at = page("runs")
    at.file_uploader[0].upload("churn.csv", churn_csv(), "text/csv")
    at.text_input[0].input(f"  {APPROVER} ")
    at.checkbox[0].check()
    at.form_submit_button[0].click().run()
    check(at)
    assert "Uploaded churn.csv" in at.success[0].value
    (upload_id,) = at.session_state["uploads"]
    request = get_json(world.s3, "interface", mailbox.upload_keys(upload_id)[1])[0]
    assert request["by"] == APPROVER and request["is_test"] is True and request["name"] == "churn.csv"
    at.run()
    assert f"{upload_id}: uploaded, waiting for the watcher." in text(at)

    world.settle()                                   # the watcher starts the run; the data step ingests
    at.run()
    check(at)
    words = text(at)
    assert "Runs (1)" in words and "paused at step ingest: waiting for a decision" in words
    assert ":orange-badge[:material/play_circle: 1 Ingest · now]" in words
    assert ":gray-badge[:material/radio_button_unchecked: 9 Promotion]" in words
    assert f"started by {APPROVER} · test run" in words
    click(at, f"decide-{world.run().run_id}")
    assert "Step 1 of 9 · Ingest" in text(at)
    assert at.sidebar.radio[0].value == "pause"


def test_the_approver_name_is_filled_in_from_the_latest_real_run(world):
    assert page("runs").text_input[0].value == ""                  # no run yet
    world.upload(by="Amine Ammor", is_test=False)
    assert page("runs").text_input[0].value == "Amine Ammor"


def test_a_refused_file_reads_in_plain_words_and_marks_the_ingest_step(world):
    at = page("runs")
    at.file_uploader[0].upload("dup.csv", b"a,a \n1,2\n", "text/csv")
    at.text_input[0].input(APPROVER)
    at.form_submit_button[0].click().run()
    check(at)
    world.settle()
    at.run()
    check(at)
    words = text(at)
    assert "The file was not accepted: duplicate column names" in words and "Correct it and upload it again." in words
    assert "IngestError" not in words and ":red-badge[:material/cancel: 1 Ingest]" in words


def test_a_refused_upload_is_shown_to_its_sender(world):
    upload_id = mailbox.new_upload_id()
    data_key, request_key = mailbox.upload_keys(upload_id)
    put_new(world.s3, "interface", data_key, b"a\n1\n")
    put_json(world.s3, "interface", request_key, {"upload_id": upload_id, "name": "x.csv"}, new=True)
    world.settle()
    at = page("runs", uploads=[upload_id])
    assert f"{upload_id} (x.csv): not started" in at.error[0].value
    assert "No run yet" in text(at)


def test_finished_and_stopped_runs_are_told_apart(world):
    world.upload()
    world.advance_to("split")
    world.send("decision", option="stop_run", params={"reason": "enough for today"})
    at = page("runs")
    assert "⏹️ stopped at step split" in text(at)
    assert not [b for b in at.button if b.key and b.key.startswith("decide-")]   # nothing to decide
    assert "Watcher: last news" in at.sidebar.caption[0].value
