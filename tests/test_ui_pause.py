"""Interface page 2, Decision (approval_ui/pages.py pause_page): one pause of a run, with the
facts, the agent's options and number flags, the parameter editor, the full catalog, the chat,
and every way to decide. Each action must become a mailbox item that the step's container
checks, exactly as host.decide does. AppTest against the in-process world (tests/ui_pages.py);
runs in the ui image (tests/run_unit_tests.sh)."""
import json

import pytest

pytest.importorskip("streamlit")
from tests.mailbox_world import APPROVER  # noqa: E402
from tests.test_flow import SCRIPT, mlflow_client  # noqa: E402,F401 - fixture
from tests.ui_pages import at_step, check, click, frames, html_blocks, items, page, text, world  # noqa: E402,F401 - fixture

FOLLOW_TOP_INGEST = [("ingest", "choose_target", {"target": "churn", "kinds": {"plan_code": "categorical"},
                                                  "drop": ["signup", "source"], "sensitive": "group"})] + SCRIPT[1:]


def test_ingest_pause_shows_the_facts_the_options_and_who_decides(world):
    at, did = at_step(world, "ingest")
    words = text(at)
    assert "Step 1 of 9 · Ingest" in words and "Which column is the target" in words
    assert f"Deciding as **{APPROVER}**" in words
    columns = next(f for f in frames(at) if "code-like" in f.columns)
    assert columns.set_index("column").loc["plan_code", "code-like"] == "yes"
    assert columns.set_index("column").loc["age", "missing"] == "7.1%"
    candidates = next(f for f in frames(at) if "signals" in f.columns)
    assert candidates.iloc[0]["column"] == "churn"
    assert "churn is the outcome" in words                                # the agent's analysis, as a chat bubble
    titles = [m.value for m in at.markdown if m.value.startswith("**Target: churn")]
    assert titles == ["**Target: churn (binary) · retype 1 column · drop signup, source · sensitive group**",
                      "**Target: churn (binary) · drop signup, source**"]                  # two options read apart
    assert ":green-badge[:material/thumb_up: Recommended by the agent]" in words
    assert ":gray-badge[Agent's rank 2]" in words and "Option 3" not in words
    assert ":blue-badge[missing values] age, city" in words and ":violet-badge[code-like] plan_code" in words
    assert "Missing values per column" in words and len(at.get("vega_lite_chart")) == 1   # the bar chart
    assert "kinds: plan_code → categorical" in words and "task_type: none" not in words   # defaults left out
    assert "**choose_target**: no column named 'nope'" in words          # refused by the catalog, shown apart
    assert "plan_code: code-like, whole numbers with 4 distinct values" in words
    assert [e.label for e in at.expander] == [
        "All key facts as a table (7)", "All columns (9): kind, missing values, distinct values, flags",
        "The facts exactly as the agent read them", "Options the agent proposed that the catalog refused (1)",
        "Edit an option yourself, or pick any other catalog option", "Full catalog: every option of this step",
        "Custom request (logged, never executed)", "Stop the run here"]                    # detail stays folded
    assert any(c.value.startswith("- choose_target:") for c in at.code)   # the full catalog


def test_choosing_an_option_sends_it_and_the_step_container_files_it(world):
    at, did = at_step(world, "ingest")
    ranked = world.view()["pending"]["payload"]["recommendation"]["ranked"]
    click(at, f"{did}-choose-1")
    assert "Sent: choose target. The step's container is checking it" in text(at)   # the working screen, at once
    assert "Applying your choice of target and column kinds" in text(at)            # what happens now, then next
    assert "Then the agent analyses the 9 columns and proposes cleaning plans." in text(at)
    assert at.toast[0].value.startswith("Decision sent:")
    assert at.status[0].state == "running"                                # a spinner while the step works
    at.run()
    assert "applying your decision at step ingest" in text(at) and "paused at step" not in text(at)
    (item,) = items(world)
    assert item["kind"] == "decision" and item["decision_id"] == did and item["by"] == APPROVER
    assert item["option"] == "choose_target" and item["params"] == ranked[0]["params"]
    at.run()
    assert not [b for b in at.button if b.key == f"{did}-choose-2"]        # one decision at a time: no forms now

    world.settle()
    at.run()
    check(at)
    assert "Step 2 of 9 · Cleaning plan" in text(at)
    record = world.view()["audit"][0]
    assert record["followed_agent"] == "yes" and record["decision"]["by"] == APPROVER


def test_edit_loads_an_option_into_the_editor_and_sends_the_edited_version(world):
    at, did = at_step(world, "ingest")
    assert not [i for i in at.info if i.value.startswith("**Editing")]       # closed until an Edit button
    click(at, f"{did}-edit-2")
    banner = next(i.value for i in at.info if i.value.startswith("**Editing"))
    assert banner.startswith("**Editing option 2 (agent's rank 2).**")
    assert ":blue-badge[:material/edit: In the editor]" in text(at)
    assert "No change yet: sent as it is, this is the agent's option exactly." in text(at)
    assert "Edit an option yourself, or pick any other catalog option" not in [e.label for e in at.expander]
    assert at.selectbox(key=f"{did}-option").value == "choose_target"
    assert at.selectbox(key=f"{did}-choose_target-v1-target").value == "churn"
    assert at.multiselect(key=f"{did}-choose_target-v1-drop").value == ["signup", "source"]
    at.selectbox(key=f"{did}-choose_target-v1-sensitive").select("group")
    at.text_input(key=f"{did}-note").input("group is the fairness attribute")
    at.run()
    assert "**What you changed versus the agent's option**" in text(at)
    assert "- sensitive: none → group" in text(at)
    click(at, f"{did}-send")
    assert at.toast[0].value.startswith("Decision sent: Target: churn (binary)")
    item = items(world)[-1]
    assert item["params"]["sensitive"] == "group" and item["params"]["drop"] == ["signup", "source"]
    assert item["note"] == "group is the fairness attribute"
    world.settle()
    record = world.view()["audit"][0]
    assert record["decision"]["params"]["sensitive"] == "group" and record["followed_agent"] == "edited"
    assert record["decision"]["note"] == "group is the fairness attribute"


def test_a_decision_refused_by_the_step_container_is_shown_and_the_run_stays_paused(world):
    at, did = at_step(world, "ingest")
    world.send("decision", option="choose_target", params={"target": "nope"})
    at.run()
    check(at)
    refused = at.error[0].value
    assert "Decision refused" in refused and "no column named 'nope'" in refused and "decide again" in refused
    assert "paused at step ingest" in text(at)
    assert not at.button(key=f"{did}-choose-1").disabled


def test_no_recommendation_bad_json_and_catalog_refusals_never_leave_the_page(world):
    at, did = at_step(world, "cleaning")              # the agent's plans miss signup and source: fail-safe
    sent = len(items(world))
    assert "No recommendation from the agent" in at.warning[0].value and "unranked" in at.warning[0].value
    assert not [b for b in at.button if b.key and b.key.startswith(f"{did}-choose-")]
    transforms = at.text_area(key=f"{did}-cleaning_plan-v0-transforms")
    transforms.input("[{").run()
    check(at)
    assert any("transforms: not valid JSON" in e.value for e in at.error)
    assert at.button(key=f"{did}-send").disabled
    transforms = at.text_area(key=f"{did}-cleaning_plan-v0-transforms")
    transforms.input(json.dumps([{"tool": "impute", "params": {"columns": ["age"], "strategy": "fancy"}}])).run()
    click(at, f"{did}-send")
    refusal = next(e.value for e in at.error if "Not sent, the catalog refuses" in e.value)
    assert "transforms item 1: impute: strategy" in refusal
    assert len(items(world)) == sent                   # nothing reached the mailbox


def test_a_custom_request_is_logged_and_never_executed(world):
    at, did = at_step(world, "split")
    assert at.button(key=f"{did}-custom-send").disabled
    at.text_area(key=f"{did}-custom").input("Split by signup date instead").run()
    click(at, f"{did}-custom-send")
    assert "Logged as an unsupported request (not executed)." in at.success[0].value
    world.settle()
    at.run()
    assert "Logged, not executed" in at.info[0].value and "Split by signup date instead" in at.info[0].value
    assert world.view()["step"] == "split" and items(world)[-1]["kind"] == "custom"


def test_stopping_needs_a_reason_and_ends_the_run(world):
    at, did = at_step(world, "split")
    assert at.button(key=f"{did}-stop").disabled
    at.text_input(key=f"{did}-stop-reason").input("wrong file uploaded").run()
    click(at, f"{did}-stop")
    assert items(world)[-1] | {"at": None} == items(world)[-1] | {
        "option": "stop_run", "params": {"reason": "wrong file uploaded"}, "at": None}
    world.settle()
    at.run()
    check(at)
    assert "This run waits for no decision" in text(at) and "stopped at step split" in text(at)


def test_explaining_steps_offer_confirm_or_stop_and_show_unsupported_numbers(world):
    at, did = at_step(world, "gate", FOLLOW_TOP_INGEST)
    words = text(at)
    assert "The quality gate PASSED." in at.success[0].value
    assert ":green-badge[passed] **beats baseline**:" in words and ":red-badge[FAILED]" not in words
    assert any(m.label == "ROC AUC" for m in at.metric)                     # the main metric against its baseline
    # Block P: robustness measured at the train step; a new family has nothing in production to compare with
    assert "Robustness (test rows perturbed, seed 2026)" in words
    robust = next(f for f in frames(at) if "test rows" in f.columns)
    assert robust["test rows"].tolist()[0] == "untouched" and "ROC AUC" in robust.columns
    assert ":gray-badge[not applicable] **no worse than production**: not applicable: no model of this family" in words
    assert ":gray-badge[off] **target drift**: off in the gate file (not applicable" in words
    flags = next(w.value for w in at.warning if "Numbers to check" in w.value)
    assert "0.999 (explanation): not found in the facts, please verify" in flags
    assert "Step 6 of 9 · Quality gate" in words
    labels = [e.label for e in at.expander]
    assert "Full catalog: every option of this step" in labels and "Stop the run here" in labels
    assert not any(label.startswith("Edit an option") for label in labels)              # nothing to edit
    click(at, f"{did}-confirm-approve_registration")
    assert items(world)[-1]["option"] == "approve_registration"
    world.settle()
    at.run()
    assert "Step 7 of 9 · Registry" in text(at)
    cards = {m.label: m for m in at.metric}
    assert {"ROC AUC", "F1 (macro)", "Balanced accuracy"} <= set(cards)            # the training result, as cards
    assert "vs baseline 0.5" in cards["ROC AUC"].delta
    assert "Metrics per group of the sensitive attribute" in text(at) and "Confusion matrix (test rows)" in text(at)


def test_the_promotion_page_shows_both_choices_and_refusing_needs_a_reason(world):
    at, did = at_step(world, "promote", FOLLOW_TOP_INGEST)
    words = text(at)
    assert "Step 9 of 9 · Promotion" in words and "passed every check" in words
    assert "Stop the run here" not in [e.label for e in at.expander]                   # no plain stop with a canary up
    assert at.button(key=f"{did}-confirm-reject_promotion").disabled                    # no reason yet
    assert not at.button(key=f"{did}-confirm-promote_model").disabled
    at.text_input(key=f"{did}-reject_promotion-reason").input("Not before the demo").run()
    click(at, f"{did}-confirm-reject_promotion")
    assert items(world)[-1]["option"] == "reject_promotion"
    assert items(world)[-1]["params"] == {"reason": "Not before the demo"}
    world.settle()
    at.run()
    assert "rolled_back" in world.view()["outcome"]["reason"]


def test_the_chat_answers_and_its_option_can_be_chosen(world):
    at, did = at_step(world, "model", FOLLOW_TOP_INGEST)
    at.chat_input(key=f"{did}-ask").set_value("Is there a non-linear option?").run()
    check(at)
    words = text(at)
    assert "A random forest also handles non-linear effects." in words
    assert "**Model: random forest · classes weighted equally** — Non-linear, robust." in words
    chat = items(world)[-1]
    assert chat["kind"] == "chat" and chat["turn"]["question"] == "Is there a non-linear option?"
    world.settle()
    at.run()
    assert words.count("A random forest also handles") == text(at).count("A random forest also handles")  # once
    click(at, f"{did}-chat-0-1")
    assert at.selectbox(key=f"{did}-option").value == "random_forest"
    click(at, f"{did}-send")
    assert items(world)[-1]["option"] == "random_forest"
    world.settle()
    record = world.view()["audit"][3]
    assert record["ranking_source"] == "chat" and record["followed_agent"] == "yes"
    assert record["first_ranking"]["followed_agent"] == "no"
    assert record["chat"][0]["by"] == APPROVER and record["chat"][0]["question"] == "Is there a non-linear option?"


def test_someone_else_can_decide_under_their_own_name(world):
    at, did = at_step(world, "split")
    at.sidebar.text_input(key="approver_override").input("Second Person").run()
    assert "Deciding as **Second Person**" in text(at)
    click(at, f"{did}-choose-1")
    assert items(world)[-1]["by"] == "Second Person"
    world.settle()
    assert world.view()["audit"][-1]["decision"]["by"] == "Second Person"


def test_a_run_that_is_not_paused_has_no_decision_page(world):
    world.upload()
    world.advance_to(None)
    at = page("pause", world.run().run_id)
    assert "This run waits for no decision" in text(at)
    at.button[0].click().run()
    check(at)
    assert at.session_state["page"] == "history" and "1 · Ingest" in text(at)


def test_a_cleaning_option_that_keeps_a_leakage_flagged_column_carries_a_warning(world):
    from tests.test_flow import leaky_churn_csv, leaky_script

    world.llm.script = leaky_script()
    world.upload(leaky_churn_csv())
    at, did = at_step(world, "cleaning", FOLLOW_TOP_INGEST)
    warnings = [w.value for w in at.warning]
    assert sum(w.startswith("**Check this option:**") for w in warnings) == 1               # option 1 only
    assert ":orange-badge[:material/warning: Check: leakage]" in text(at)
    assert any("A warning, not a refusal" in w for w in warnings)
    assert not at.button(key=f"{did}-choose-1").disabled                               # it can still be chosen


def test_the_editor_closes_and_the_page_announces_the_next_pause(world):
    at, did = at_step(world, "split")
    click(at, f"{did}-edit-1")
    at.number_input(key=f"{did}-split-v1-test_size").set_value(0.3).run()
    assert "- test_size: 0.2 → 0.3" in text(at)
    click(at, f"{did}-close-editor")
    assert not [i for i in at.info if i.value.startswith("**Editing")]
    assert "Edit an option yourself, or pick any other catalog option" in [e.label for e in at.expander]
    world.send("decision", option="split", params={"test_size": 0.25})          # decided elsewhere (the CLI)
    at.run()
    check(at)
    assert at.toast[0].value == "Step 4 · Model choice is ready for your decision"


def _gate_page(facts):
    from approval_ui import pages

    pages.gate_rules(facts)


def test_the_gate_page_shows_production_side_by_side_and_the_target_drift():
    """Block P, a family already in production: every metric beside production's on the same test
    rows, the robustness table and the target's class shares against production's training rows."""
    from streamlit.testing.v1 import AppTest

    from pipeline import gate
    from tests.test_gate import facts as gate_facts, production

    measured = gate_facts(production=production(0.78, metrics={"roc_auc": 0.78}),
                          target_drift={"reference_run": "agentic-20261110T191219Z-70d268", "method": "jensenshannon",
                                        "score": 0.04, "current_rows": 400, "reference_rows": 455,
                                        "current_shares": {"B": 0.62, "M": 0.38}, "reference_shares": {"B": 0.63, "M": 0.37}})
    result = gate.evaluate(gate.load_gate(), measured) | {"facts": measured}
    at = AppTest.from_function(_gate_page, args=(result,), default_timeout=30).run()
    assert not at.exception
    cards = [m for m in at.metric if m.label == "ROC AUC"]
    assert len(cards) == 2 and "vs production 0.78" in cards[1].delta                # baseline card, then production
    words = " ".join(m.value for m in at.markdown)
    assert "On the same 200 test rows: the new model against production model agentic-20261110T191219Z-70d268" in words
    assert "Target drift against production: jensenshannon 0.04" in words
    shares = next(f.value for f in at.dataframe if "production %" in f.value.columns)
    assert shares.to_dict("records") == [{"class": "B", "this run %": 62.0, "production %": 63.0},
                                         {"class": "M", "this run %": 38.0, "production %": 37.0}]
    assert ":green-badge[passed] **no worse than production**" in words
