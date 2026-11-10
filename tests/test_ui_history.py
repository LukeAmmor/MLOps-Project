"""Interface page 3, History (approval_ui/pages.py history_page): every pause of a run told as
a story: the question, what the agent proposed, what the person chose (followed_agent in words),
refused attempts, the chat and the result. AppTest against the in-process world
(tests/ui_pages.py); runs in the ui image (tests/run_unit_tests.sh)."""
import pytest

pytest.importorskip("streamlit")
from tests.mailbox_world import APPROVER  # noqa: E402
from tests.test_flow import SCRIPT, mlflow_client  # noqa: E402,F401 - fixture
from tests.ui_pages import check, html_blocks, page, text, world  # noqa: E402,F401 - fixture

TURN = {"question": "Why a quarter for testing?", "answer": "More test rows make the estimate steadier.",
        "options": None, "dropped": [], "number_flags": [], "error": None, "agent": None,
        "at": "2026-11-06T09:00:00.000Z"}


def test_a_finished_run_reads_as_a_story(world):
    world.upload()
    world.advance_to("split")
    world.send("decision", option="split", params={"test_size": 0.9})          # refused by the catalog
    world.send("custom", request="Split by signup date")                       # logged, not executed
    world.send("chat", turn=TURN)
    world.advance_to(None)
    at = page("history", world.run().run_id)
    words = text(at)
    assert [h.value for h in at.subheader] == ["1 · Ingest", "2 · Cleaning plan", "3 · Split", "4 · Model choice",
                                              "5 · Train and evaluate", "6 · Quality gate", "7 · Registry",
                                              "8 · Release", "9 · Promotion"]
    assert "**Agent.** The agent proposed 2 options." in words
    assert f":orange[{APPROVER} chose “choose target”: edited the agent's top option.]" in words
    assert "decided without an agent recommendation" in words                  # cleaning fell to fail-safe
    assert f":blue[{APPROVER} chose “split”: chose differently from the agent (its option 2).]" in words
    assert ":red[Refused before]: split" in words
    assert ":violet[Asked, not executed]: “Split by signup date” — no catalog option does this" in words
    assert "Why a quarter for testing?" in words and "More test rows make the estimate steadier." in words
    assert APPROVER in [c.value for c in at.caption]                            # the asker, above the bubble
    results = html_blocks(at)
    assert "238 training rows, 80 test rows (stratified)" in results
    assert "drop_duplicates removed 4, drop_missing_target removed 2" in results
    assert "roc_auc:" in results and "(baseline 0.5)" in results
    assert {"ROC AUC", "F1 (macro)", "Balanced accuracy"} <= {m.label for m in at.metric}   # train result as cards
    assert "Confusion matrix (test rows)" in words
    assert "> The gate passed; the model scores 0.999 on the main metric." in words
    assert "finished at step promote" in at.success[0].value
    assert [e.label for e in at.expander] == ["Chat with the agent (1 turn)"]


def test_a_paused_run_points_to_its_decision(world):
    world.upload()
    world.advance_to("split")
    at = page("history", world.run().run_id)
    assert "Now waiting at step 3, Split." in at.info[0].value
    assert [h.value for h in at.subheader] == ["1 · Ingest", "2 · Cleaning plan"]
    at.button[0].click().run()
    check(at)
    assert "Step 3 of 9 · Split" in text(at)


def test_no_run_selected(world):
    at = page("history")
    assert "No run selected." in at.info[0].value
