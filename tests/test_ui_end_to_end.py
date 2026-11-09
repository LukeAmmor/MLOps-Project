"""Block M end to end: one run driven only through the interface's code paths, with a fake LLM
(tests/test_flow.py ScriptedLLM) and the real host side (watcher, mailbox, the step containers
run in-process). The person uploads a CSV in the form, then at every pause clicks what the page
offers: an agent's option, an edited plan refused by the step's container then a valid one, a
custom request, a chat whose option is chosen, Confirm at the explaining steps. Every decision
must carry the form's approver, and the audit records must tell the same story as the pages."""
import json

import pytest

pytest.importorskip("streamlit")
from tests.mailbox_world import APPROVER  # noqa: E402
from tests.test_flow import AGENT_PLAN, churn_csv, mlflow_client  # noqa: E402,F401 - fixture
from tests.ui_pages import check, click, page, text, world  # noqa: E402,F401 - fixture
from tools import audit  # noqa: E402


def pending(world) -> str:
    return world.view()["pending"]["decision_id"]


def follow(at, world) -> str:
    """The watcher's turn, then the page reloads (what the page's timer does in the browser)."""
    world.settle()
    at.run()
    check(at)
    return text(at)


def test_a_whole_run_through_the_interface(world):
    at = page("runs")
    at.file_uploader[0].upload("customers.csv", churn_csv(), "text/csv")
    at.text_input[0].input(APPROVER)
    at.checkbox[0].check()
    at.form_submit_button[0].click().run()
    check(at)
    words = follow(at, world)
    assert "paused at step ingest" in words
    click(at, f"decide-{world.run().run_id}")

    # 1 ingest: the agent's first option
    assert "Step 1 of 9 · Ingest" in text(at)
    click(at, f"{pending(world)}-choose-1")
    words = follow(at, world)

    # 2 cleaning: an edited plan the step's container refuses (a column the data does not have),
    # then the agent's first plan
    assert "Step 2 of 9 · Cleaning plan" in words
    did = pending(world)
    click(at, f"{did}-edit-1")
    bad = AGENT_PLAN["transforms"] + [{"tool": "scale", "params": {"columns": ["revenue"], "method": "standard"}}]
    at.text_area(key=f"{did}-cleaning_plan-v1-transforms").input(json.dumps(bad)).run()
    click(at, f"{did}-send")
    words = follow(at, world)
    assert "Decision refused" in at.error[0].value and "revenue" in at.error[0].value
    assert "Step 2 of 9 · Cleaning plan" in words
    click(at, f"{did}-choose-1")
    words = follow(at, world)

    # 3 split: a custom request (logged only), then the agent's second option
    assert "Step 3 of 9 · Split" in words
    did = pending(world)
    at.text_area(key=f"{did}-custom").input("Keep the 2025 customers for testing").run()
    click(at, f"{did}-custom-send")
    follow(at, world)
    assert "Logged, not executed" in at.info[0].value
    click(at, f"{did}-choose-2")
    words = follow(at, world)

    # 4 model: a chat, and the chat's option chosen through the editor
    assert "Step 4 of 9 · Model choice" in words
    did = pending(world)
    at.chat_input(key=f"{did}-ask").set_value("Is there a non-linear option?").run()
    check(at)
    follow(at, world)
    click(at, f"{did}-chat-0-1")
    click(at, f"{did}-send")
    words = follow(at, world)

    # 5 to 9: the explaining steps, confirmed one by one
    for number, step, option in ((5, "Train and evaluate", "train_and_evaluate"),
                                 (6, "Quality gate", "approve_registration"),
                                 (7, "Registry", "register_candidate"),
                                 (8, "Release (canary)", "deploy_canary"),
                                 (9, "Promotion", "promote_model")):
        assert f"Step {number} of 9 · {step}" in words, step
        click(at, f"{pending(world)}-confirm-{option}")
        words = follow(at, world)
    assert "This run waits for no decision" in words and "finished at step promote" in words

    # the audit records: the form's approver on every decision, and the story the pages told
    records = world.view()["audit"]
    assert all(r["decision"]["by"] == APPROVER for r in records)
    assert all(r["is_test"] for r in records)
    assert [(r["step"], r["followed_agent"], r["ranking_source"]) for r in records] == [
        ("ingest", "yes", "recommendation"), ("cleaning", "yes", "recommendation"),
        ("split", "no", "recommendation"), ("model", "yes", "chat"),
        ("train", "no_recommendation", None), ("gate", "no_recommendation", None),
        ("registry", "no_recommendation", None), ("release", "no_recommendation", None),
        ("promote", "no_recommendation", None)]
    by_step = {r["step"]: r for r in records}
    assert "revenue" in by_step["cleaning"]["rejected"][0]["errors"][0]
    assert by_step["split"]["rejected"][0] | {"at": None} == by_step["split"]["rejected"][0] | {
        "followed_agent": "custom", "request": "Keep the 2025 customers for testing", "at": None}
    assert by_step["model"]["chat"][0]["by"] == APPROVER and by_step["model"]["decision"]["option"] == "random_forest"
    start = world.run().read("start.json")
    assert start["trigger"] | {"code": None} == start["trigger"] | {"by": APPROVER, "via": "interface",
                                                                     "is_test": True, "code": None}
    for record in records:
        audit.validate(record)

    # and the history page tells it
    click(at, at.button[0].key) if at.button[0].key else at.button[0].click().run()
    check(at)
    words = text(at)
    assert len(at.subheader) == 9 and "Keep the 2025 customers for testing" in words
    assert f"{APPROVER} chose “random forest”: followed the agent (its option 1)" in words
