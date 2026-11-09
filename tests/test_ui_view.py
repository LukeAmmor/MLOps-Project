"""The interface's wording (approval_ui/view.py): plain functions, no Streamlit, so they run with
the other unit tests. Progress, parameters in words, fact tables and the story sentences."""
import tomllib
from pathlib import Path

import pytest

from approval_ui import view


def test_progress_marks_done_current_and_failed_steps():
    paused = {"code": "paused", "step": "split", "done": 2}
    assert [s for s, _ in view.progress(paused)] == ["done", "done", "current"] + ["todo"] * 6
    failed = {"code": "failed", "step": "train", "done": 4}
    assert view.progress(failed)[4] == ("failed", "Train and evaluate")
    bar = view.progress_html(paused)
    assert bar.count("<span") == len(view.TITLES) and "● Ingest" in bar and "◉ Split" in bar and "○ Promotion" in bar
    assert view.STEP_STYLES["current"] in bar and view.STEP_STYLES["failed"] not in bar
    assert view.STEP_STYLES["failed"] in view.progress_html(failed) and "✖ Train and evaluate" in view.progress_html(failed)
    assert view.status_line({"code": "stopped", "text": "stopped at step split"}) == "⏹️ stopped at step split"


def test_parameters_in_words_leave_defaults_out():
    assert view.params_lines("choose_target", {"target": "churn", "task_type": None, "kinds": {}, "drop": ["id"]}) == [
        "target: churn", "drop: id"]
    assert view.params_lines("train_and_evaluate", {}) == ["no parameters (the catalog's defaults)"]
    plan = {"row_operations": [{"tool": "drop_duplicates"}],
            "transforms": [{"tool": "impute", "params": {"columns": ["city"], "strategy": "most_frequent"}},
                           {"tool": "encode", "params": {"columns": ["city"], "method": "onehot"}}]}
    assert view.params_lines("cleaning_plan", plan) == [
        "drop duplicate rows — before the split, on all rows",
        "fill missing values of city with the most frequent value — learned from the training rows",
        "encode city (onehot) — learned from the training rows"]
    assert view.plan_lines({}) == ["no row operations and no transforms"]


def test_number_flags_keep_the_check_message():
    assert view.flag_text({"number": "0.999", "where": "explanation"}) == \
        "0.999 (explanation): not found in the facts, please verify"


def test_key_facts_are_readable():
    facts = {"dataset": {"name": "a.csv", "sha256": "ab" * 32, "columns": 9, "missing_share": 0.0144, "kinds": {"numeric": 3}},
             "minority_share": 0.36, "stratified": True, "production": None, "passed": False,
             "model": {"tool": "ridge", "params": {"alpha": 1.0}},
             "gate": {"path": "configs/quality_gate.yaml", "sha256": "f4" * 32},
             "class_counts": [{"value": "no", "count": 206}, {"value": "yes", "count": 112}],
             "columns": [{"name": "x"}], "report": {"bucket": "reports"}}
    rows = {r["fact"]: r["value"] for r in view.key_facts(facts | {"columns_not_listed": 0})}
    assert list(rows)[:2] == ["file", "file SHA-256"]                       # reading order, not alphabetical
    assert rows == {"file": "a.csv", "file SHA-256": "abababababab…", "columns": "9", "missing cells": "1.4%",
                    "column kinds": "numeric: 3", "smallest class": "36.0%", "stratified split": "yes",
                    "production model": "none", "gate verdict": "FAILED", "model": "ridge (alpha 1.0)",
                    "gate file": "configs/quality_gate.yaml (SHA-256 f4f4f4f4f4f4…)", "classes": "no: 206, yes: 112"}


def test_fact_tables():
    facts = {"columns": [{"name": "plan", "kind": "numeric", "missing_rate": 0.0, "unique": 4, "flags": ["code_like"]},
                         {"name": "age", "kind": "numeric", "missing": 3, "flags": ["some_missing"], "code": True}],
             "missing_by_kind": {"numeric": [{"name": "age", "missing": 3, "missing_rate": 0.01}]},
             "impute_strategies_by_kind": {"numeric": ["mean", "median"]},
             "rules": [{"rule": "min_rows", "enabled": True, "passed": True, "value": 318, "limit": 100,
                        "detail": "318 rows"}, {"rule": "group_gap", "enabled": False, "passed": None}],
             "metrics": {"r2": 0.9}, "baseline": {"r2": 0.0}}
    assert view.column_rows(facts) == [
        {"column": "plan", "kind": "numeric", "missing": "0.0%", "distinct": 4, "code-like": "yes", "warnings": ""},
        {"column": "age", "kind": "numeric", "missing": 3, "code-like": "", "numeric code (may be encoded)": "yes",
         "warnings": "some missing"}]
    assert view.missing_rows(facts) == [{"kind": "numeric", "column": "age", "missing": 3, "missing %": "1.0%",
                                         "fill strategies allowed": "mean, median"}]
    assert [r["verdict"] for r in view.rule_rows(facts)] == ["passed", "off"]
    assert view.metric_rows(facts) == [{"metric": "r2", "model": 0.9, "baseline": 0.0}]
    assert view.metric_rows({"metrics": ["r2"]}) == []        # the train step lists names only


def test_the_story_sentences():
    record = {"step": "model", "decision": {"by": "A. Person", "option": "random_forest", "params": {}},
              "followed_agent": "yes", "chosen_rank": 1, "ranking_source": "chat",
              "first_ranking": {"followed_agent": "no", "chosen_rank": None},
              "recommendation": {"source": "agent", "mode": "rank", "ranked": [{}, {}], "retry": {"reason": "x"}},
              "result": {"summary": {"model": "random_forest", "params": {"n_estimators": 200}}}}
    assert view.choice_sentence(record) == (
        "A. Person chose “random forest”: followed the agent (its option 1), as re-ranked in the chat; in the "
        "agent's first ranking, before the chat: chose differently from the agent.")
    record["first_ranking"]["chosen_rank"] = 3
    assert view.choice_sentence(record).endswith("chose differently from the agent (its option 3).")
    explained = {"decision": {"by": "A. Person", "option": "train_and_evaluate"}, "followed_agent": "no_recommendation",
                 "recommendation": {"source": "agent", "mode": "explain"}}
    assert view.choice_sentence(explained) == \
        "A. Person chose “train and evaluate”: confirmed after the agent's explanation (nothing to rank)."
    assert view.agent_sentence(record) == "The agent proposed 2 options after one retry (its first options were all refused)."
    assert view.result_lines(record) == ['random_forest {"n_estimators": 200}']
    fail_safe = {"recommendation": {"source": "fail_safe", "fallback_reason": "Ollama timed out"}}
    assert view.agent_sentence(fail_safe).startswith("The agent gave no recommendation (Ollama timed out)")


def test_retyped_columns_in_words():
    record = {"step": "ingest", "result": {"summary": {"target": "y", "task_type": "binary", "dropped": ["ID"],
              "retyped": {"SEX": {"from": "numeric", "to": "categorical"}, "PAY_0": {"from": "numeric",
                          "to": "categorical"}, "CODE": {"from": "id", "to": "numeric"}}}}}
    assert view.result_lines(record) == ["target y (binary)", "retyped: SEX, PAY_0 → categorical; CODE → numeric",
                                         "left out: ID"]


def test_the_release_steps_ask_their_own_question():
    assert view.question("release", {"question": "Canary beside x. Deploy it?"}) == "Canary beside x. Deploy it?"
    assert view.question("release", {}) == view.QUESTIONS["release"]
    assert view.question("split", None) == view.QUESTIONS["split"]
    assert not {"placement", "question"} & {row["fact"] for row in view.key_facts({"placement": {"kind": "new"}, "question": "q"})}


def test_a_card_shows_its_values_and_escapes_them():
    card = view.cards_html([{"label": "<b>x</b>", "value": "<script>1</script>", "tone": "bad", "note": "a & b"}])
    assert "<script>" not in card and "&lt;script&gt;1&lt;/script&gt;" in card and "&lt;b&gt;x&lt;/b&gt;" in card
    assert "a &amp; b" in card and view.TONES["bad"][0] in card


def test_a_card_without_a_note_has_none():
    assert view.cards_html([{"label": "l", "value": 1, "tone": "info"}]).count("<div") == 4


def test_metric_cards_carry_the_baseline_when_there_is_one():
    facts = {"metrics": {"roc_auc": 0.98}, "baseline": {"roc_auc": 0.5}}
    assert view.metric_cards(facts) == [{"label": "roc_auc", "value": 0.98, "tone": "info", "note": "baseline 0.5"}]
    assert view.metric_cards({"metrics": {"r2": 0.7}})[0]["note"] is None and view.metric_cards({}) == []


def test_check_cards_say_passed_or_failed():
    facts = {"checks": [{"check": "stable_health", "target": "p", "passed": True, "summary": "ok"},
                        {"check": "smoke", "target": "p", "passed": False, "summary": "differs"}]}
    assert view.check_cards(facts) == [{"label": "stable health", "value": "passed", "tone": "good", "note": "ok"},
                                       {"label": "smoke", "value": "FAILED", "tone": "bad", "note": "differs"}]
    assert view.key_facts(facts) == []


@pytest.mark.parametrize("status, tone", [("completed", "good"), ("stopped", "warn"), ("failed", "bad"), (None, "bad")])
def test_a_results_color_follows_how_the_step_ended(status, tone):
    record = {"step": "split", "result": {"status": status, "summary": {"train_rows": 8, "test_rows": 2}}}
    assert view.result_card(record) == {"label": "Result", "value": "8 training rows, 2 test rows", "tone": tone}


def test_the_theme_has_a_light_and_a_dark_side_and_is_in_the_image():
    root = Path(__file__).resolve().parent.parent
    theme = tomllib.loads((root / "infra" / "ui" / "streamlit-config.toml").read_text())["theme"]
    assert set(theme) == {"light", "dark"} and all(side["primaryColor"].startswith("#") for side in theme.values())
    assert "COPY infra/ui/streamlit-config.toml .streamlit/config.toml" in (root / "infra" / "pipeline" / "Dockerfile").read_text()
