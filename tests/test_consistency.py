"""The consistency flags (agents/consistency.py): an agent's cleaning plan that keeps a column the
profiler flagged as leakage gets a warning; nothing is refused."""
from agents import consistency

FACTS = {"target": {"column": "cnt", "leakage": [
    {"column": "registered", "severity": "high", "code": "correlated_with_target", "reason": "r = 0.972"},
    {"column": "casual", "severity": "high", "code": "sum_of_target", "reason": "casual + registered = cnt"},
    {"column": "cnt_label", "severity": "low", "code": "name_like_target", "reason": "name"},
    {"column": "instant", "severity": "high", "code": "copy", "reason": "x"}]},
    "dropped_at_ingest": ["cnt_label"], "id_columns_dropped_automatically": ["instant"]}


def plan(*transforms):
    return {"option": "cleaning_plan", "params": {"row_operations": [], "transforms": list(transforms)}}


CLIP = {"tool": "clip_outliers", "params": {"columns": ["casual", "registered"], "method": "iqr"}}
DROP_BOTH = {"tool": "drop_columns", "params": {"columns": ["casual", "registered"]}}


def test_a_plan_that_keeps_flagged_columns_is_flagged_with_their_names():
    flags = consistency.leakage_flags(FACTS, [plan(CLIP), plan(DROP_BOTH)])
    assert flags == [{"rank": 1, "where": "option 1 (cleaning_plan)", "columns": ["registered", "casual"],
                      "message": "keeps leakage-flagged columns: registered, casual"}]


def test_columns_left_out_at_ingest_or_as_identifiers_are_not_kept():
    # cnt_label was dropped at ingest, instant is an identifier: neither is in the model
    assert consistency.kept_leakage_columns(FACTS, plan(DROP_BOTH)["params"]) == []


def test_dropping_one_of_two_flags_the_other_and_a_chat_option_says_where():
    half = plan({"tool": "drop_columns", "params": {"columns": ["registered"]}})
    (flag,) = consistency.leakage_flags(FACTS, [plan(DROP_BOTH), half], "chat option")
    assert flag["rank"] == 2 and flag["where"] == "chat option 2 (cleaning_plan)" and flag["columns"] == ["casual"]


def test_no_leakage_in_the_facts_or_another_step_flags_nothing():
    assert consistency.leakage_flags({"target": {"leakage": []}}, [plan(CLIP)]) == []
    assert consistency.leakage_flags(None, [plan(CLIP)]) == []
    assert consistency.leakage_flags(FACTS, [{"option": "split", "params": {"test_size": 0.2}}]) == []
