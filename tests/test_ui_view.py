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
    bar = view.step_badges(paused)
    assert len(bar) == len(view.TITLES)
    assert bar[0] == {"label": "1 Ingest", "color": "green", "icon": ":material/check_circle:", "state": "done"}
    assert bar[2]["label"] == "3 Split · now" and bar[2]["color"] == "orange" and bar[8]["color"] == "gray"
    assert view.step_badges(failed)[4] == {"label": "5 Train and evaluate", "color": "red", "icon": ":material/cancel:",
                                           "state": "failed"}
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


def test_the_story_sentences():
    record = {"step": "model", "decision": {"by": "A. Person", "option": "random_forest", "params": {}},
              "followed_agent": "yes", "chosen_rank": 1, "ranking_source": "chat",
              "first_ranking": {"followed_agent": "no", "chosen_rank": None},
              "recommendation": {"source": "agent", "mode": "rank", "ranked": [{}, {}],
                                 "retry": {"reason": "x", "analysis": "a", "dropped": [{}], "message": "m"}},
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
    record["recommendation"]["retry"] |= {"analysis": None, "dropped": []}
    assert view.agent_sentence(record) == "The agent proposed 2 options after one retry (its first answer could not be read)."
    explained_again = {"recommendation": {"source": "agent", "mode": "explain", "retry": record["recommendation"]["retry"]}}
    assert view.agent_sentence(explained_again) == ("The agent explained the facts after one retry (its first answer could "
                                                    "not be read); the options were to go on or stop.")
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


# --- the interface's visual pieces (Block O interface feedback) ------------------------------------

def test_option_titles_say_what_each_option_does():
    facts = {"target_candidates": [{"column": "default payment next month", "task_type": "binary"},
                                   {"column": "PAY_6", "task_type": "multiclass"}],
             "rows_by_test_size": [{"test_size": 0.2, "train_rows": 24000, "test_rows": 6000}]}
    assert view.option_title("choose_target", {"target": "default payment next month"}, facts) == \
        "Target: default payment next month (binary)"
    assert view.option_title("choose_target", {"target": "PAY_6", "drop": ["ID"], "sensitive": "SEX",
                                               "kinds": {"SEX": "categorical"}}, facts) == \
        "Target: PAY_6 (multiclass) · retype 1 column · drop ID · sensitive SEX"
    plan = {"row_operations": [{"tool": "drop_duplicates"}],
            "transforms": [{"tool": "clip_outliers", "params": {"columns": ["a", "b"]}},
                           {"tool": "encode", "params": {"columns": ["c"], "method": "onehot"}},
                           {"tool": "scale", "params": {"columns": ["a"], "method": "none"}},
                           {"tool": "drop_columns", "params": {"columns": ["casual", "registered"]}}]}
    assert view.option_title("cleaning_plan", plan) == \
        "Plan: drop duplicates · clip 2 columns · one-hot encode 1 column · drop casual, registered"
    assert view.option_title("split", {"test_size": 0.2}, facts) == \
        "Test share 20% · 6,000 test rows, 24,000 for training"
    assert view.option_title("hist_gradient_boosting", {"class_weight": "balanced"}) == \
        "Model: histogram gradient boosting · classes weighted equally"
    assert view.option_title("approve_registration", {}) == "Approve registration"


def test_the_changes_against_the_agents_option_in_words():
    base = {"target": "default payment next month", "sensitive": None, "drop": ["ID"],
            "kinds": {"SEX": "categorical", "PAY_0": "categorical"}}
    edited = {"target": "default payment next month", "sensitive": "SEX", "drop": ["ID", "AGE"],
              "kinds": {"SEX": "categorical", "PAY_0": "numeric"}}
    assert view.param_changes("choose_target", base, "choose_target", edited) == [
        "sensitive: none → SEX", "drop: + AGE", "kinds: PAY_0 → numeric (was categorical)"]
    assert view.param_changes("choose_target", base, "choose_target", dict(base)) == []
    assert view.param_changes("choose_target", {"drop": []}, "choose_target", {"drop": None}) == []   # both empty
    assert view.param_changes("random_forest", {}, "logistic_regression", {}) == [
        "option: random forest → logistic regression"]
    plan = {"transforms": [{"tool": "clip_outliers", "params": {"columns": ["casual"]}}]}
    dropped = {"transforms": [{"tool": "drop_columns", "params": {"columns": ["casual"]}}]}
    assert view.param_changes("cleaning_plan", plan, "cleaning_plan", dropped) == [
        "removed: clip outliers of casual (iqr) — learned from the training rows",
        "added: drop columns casual — learned from the training rows"]


INGEST = {"dataset": {"rows": 30000, "columns": 4, "missing_share": 0.012, "duplicate_rows": 3},
          "columns": [{"name": "ID", "kind": "id", "missing_rate": 0.0, "flags": []},
                      {"name": "SEX", "kind": "numeric", "missing_rate": 0.0, "flags": ["code_like"]},
                      {"name": "AGE", "kind": "numeric", "missing_rate": 0.05, "flags": ["outliers", "some_missing"]},
                      {"name": "city", "kind": "categorical", "missing_rate": 0.2, "flags": ["some_missing"]}]}


def test_facts_become_cards_chart_rows_and_badges():
    assert [(c["label"], c["value"]) for c in view.overview_cards(INGEST)] == [
        ("Rows", "30,000"), ("Columns", 4), ("Missing cells", "1.2%"), ("Duplicate rows", 3)]
    assert view.missing_chart_rows(INGEST) == [{"column": "city", "missing %": 20.0}, {"column": "AGE", "missing %": 5.0}]
    assert view.kind_counts(INGEST) == [{"kind": "numeric", "count": 2, "color": "blue"},
                                        {"kind": "id", "count": 1, "color": "gray"},
                                        {"kind": "categorical", "count": 1, "color": "violet"}]
    assert [(g["label"], g["columns"]) for g in view.flag_groups(INGEST)] == [
        ("identifier", ["ID"]), ("code-like", ["SEX"]), ("outliers", ["AGE"]), ("missing values", ["AGE", "city"])]
    cleaning = {"target": {"column": "y", "task_type": "binary", "missing": 2, "leakage": [{"column": "paid"}],
                           "class_counts": [{"value": "0", "count": 70}, {"value": "1", "count": 30}]},
                "duplicate_rows": 0, "columns": [{"name": "paid", "kind": "numeric", "missing": 0, "flags": []}]}
    assert view.class_chart_rows(cleaning) == [{"class": "0", "rows": 70}, {"class": "1", "rows": 30}]
    assert view.flag_groups(cleaning)[0] == {"label": "suspected leakage", "color": "red", "columns": ["paid"]}
    cards = {c["label"]: c["value"] for c in view.overview_cards(cleaning)}
    assert cards["Suspected leakage"] == 1 and cards["Rows without a target"] == 2
    spread = {"target": {"column": "cnt", "distribution": {"min": 1.0, "median": 142.0, "mean": 189.4631, "max": 977.0}}}
    assert view.target_distribution_cards(spread) == [{"label": "Minimum", "value": "1"}, {"label": "Median", "value": "142"},
                                                      {"label": "Mean", "value": "189.463"}, {"label": "Maximum", "value": "977"}]


def test_results_become_comparisons_group_bars_and_a_confusion_table():
    rows = view.metric_comparison({"rmse": 41.2, "notes": ["x"], "roc_auc": 0.78}, {"roc_auc": 0.5, "rmse": 186.1})
    assert [(r["label"], r["delta"], r["lower_is_better"]) for r in rows] == [("ROC AUC", 0.28, False),
                                                                             ("RMSE", -144.9, True)]   # catalog order
    assert "metrics computed" not in [r["fact"] for r in view.key_facts({"metrics": {"r2": 0.95}, "rows": 3})]
    groups = {"1": {"rows": 2400, "roc_auc": 0.77}, "2": {"rows": 3600, "roc_auc": 0.79},
              "9": {"rows": 4, "notes": ["fewer than 10 test rows: no metrics"]}}
    assert view.group_chart_rows(groups) == [{"group": "1 (2400 rows)", "metric": "ROC AUC", "value": 0.77},
                                             {"group": "2 (3600 rows)", "metric": "ROC AUC", "value": 0.79}]
    assert view.confusion_rows({"labels": ["0", "1"], "matrix": [[4000, 673], [800, 527]]}) == [
        {"true class": "0", "predicted 0": 4000, "predicted 1": 673, "predicted right": "85.6%"},
        {"true class": "1", "predicted 0": 800, "predicted 1": 527, "predicted right": "39.7%"}]
    assert view.confusion_rows(None) == [] and view.group_chart_rows(None) == []


def test_the_working_screen_says_what_happens_now_and_next():
    train = {"model": {"tool": "random_forest", "params": {}}, "train_rows": 24000, "test_rows": 6000}
    assert view.working_lines("train", "train_and_evaluate", train) == [
        "Training random forest on 24,000 rows, and its Dummy baseline; scoring both on 6,000 test rows. "
        "Usually the longest step.", "Then the agent explains the quality gate's verdict."]
    assert view.working_lines("ingest", "choose_target", INGEST)[1] == \
        "Then the agent analyses the 4 columns and proposes cleaning plans."
    assert view.working_lines("cleaning", "stop_run", {}) == ["Stopping the run and recording why."]


def test_release_promote_and_stopped_results_read_in_words():
    release = {"step": "release", "result": {"status": "completed", "summary": {
        "checks": [{"check": "ready", "passed": True}, {"check": "smoke", "passed": True}], "canary": "every check passed"}}}
    assert view.result_lines(release) == ["2 of 2 checks passed: every check passed"]
    promote = {"step": "promote", "result": {"status": "completed", "summary": {"result": "promoted", "reason": "ok"}}}
    assert view.result_lines(promote) == ["promoted: ok"]
    stopped = {"step": "ingest", "result": {"status": "stopped", "summary": {"reason": "Wrong file"}}}
    assert view.result_lines(stopped) == ["run stopped: Wrong file"]


def test_the_start_form_is_filled_with_the_latest_real_runs_approver():
    index = {"runs": [
        {"run_id": "agentic-20261110T171239Z-a983c9", "by": "Claude Code (live test)", "is_test": True},
        {"run_id": "agentic-20261109T144225Z-71962a", "by": "Amine AMMOR", "is_test": False},
        {"run_id": "agentic-20261110T152918Z-371a19", "by": " Amine Ammor ", "is_test": False}]}
    assert view.last_approver(index) == "Amine Ammor"            # latest by run id, test runs left out
    assert view.last_approver({"runs": index["runs"][:1]}) == ""   # only test runs: nothing to fill in
    assert view.last_approver({"runs": []}) == "" and view.last_approver({}) == ""


# --- Block P: production, robustness and target drift on the gate page ----------------------------

def test_the_new_model_beside_production_on_the_same_test_rows():
    facts = {"model_metrics": {"roc_auc": 0.8, "f1_macro": 0.7}, "test_rows": 200,
             "production": {"run_id": "R", "family": "churn", "metrics": {"roc_auc": 0.78, "f1_macro": 0.72}}}
    rows, title = view.production_comparison(facts)
    assert title == "On the same 200 test rows: the new model against production model R (family churn)"
    assert [(r["metric"], r["baseline"], r["delta"]) for r in rows] == [("roc_auc", 0.78, 0.02), ("f1_macro", 0.72, -0.02)]
    assert view.production_comparison({"production": None}) is None
    assert view.production_comparison({"production": {"run_id": "R", "error": "cannot score"}}) is None


def test_robustness_rows_say_what_was_done_and_the_change():
    robustness = {"metric": "rmse", "clean_score": 10.0,
                  "noise": {"share_of_std": 0.1, "columns": ["a", "b"], "score": 11.0, "drop": 0.1},
                  "missing": None}
    assert view.robustness_rows(robustness) == [
        {"test rows": "untouched", "fields": None, "RMSE": 10.0, "change": None},
        {"test rows": "noise of 0.1 x the training spread", "fields": "a, b", "RMSE": 11.0, "change": "+10.0%"}]
    auc = {"metric": "roc_auc", "clean_score": 0.8, "noise": None,
           "missing": {"share": 0.1, "columns": ["c"], "score": 0.77, "drop": 0.03}}
    assert view.robustness_rows(auc)[1] == {"test rows": "10% of the cells blanked", "fields": "c", "ROC AUC": 0.77,
                                            "change": "-0.03"}
    assert view.robustness_rows(None) == []


def test_drift_rows_per_class_or_the_means():
    drift = {"current_shares": {"no": 0.7, "yes": 0.3}, "reference_shares": {"no": 0.78, "yes": 0.22}}
    assert view.drift_rows(drift) == [{"class": "no", "this run %": 70.0, "production %": 78.0},
                                      {"class": "yes", "this run %": 30.0, "production %": 22.0}]
    assert view.drift_rows({"current_mean": 190.2, "reference_mean": 188.0}) == [
        {"class": "(mean of the target)", "this run": 190.2, "production": 188.0}]
    assert view.drift_rows(None) == [] and view.drift_rows({"error": "x"}) == []
