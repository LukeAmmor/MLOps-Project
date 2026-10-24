"""Unit tests (no network) for the tool-calling evaluation (experiments/toolcall_eval.py):
the cases are answerable, the scoring is right, and the multi-turn driver feeds results back."""
import ast
import json
import sys
from pathlib import Path

import pytest

from experiments import toolcall_cases as tc
from experiments import toolcall_eval as te

ROOT = Path(__file__).resolve().parent.parent


def concrete(expected: dict) -> dict:
    return {k: "some text" if v is tc.ANY_TEXT else v for k, v in expected["arguments"].items()}


def message(*calls, content: str = "") -> dict:
    return {"role": "assistant", "content": content,
            "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]}


ALL_STEPS = [(case, i, step) for case in tc.cases() for i, step in enumerate(case["steps"])]


@pytest.mark.parametrize("case, index, step", ALL_STEPS, ids=[f"{c['case_id']}#{i + 1}" for c, i, _ in ALL_STEPS])
def test_every_expected_call_is_valid_and_answerable(case, index, step):
    expected = step["expected"]
    if expected is None:
        assert index == len(case["steps"]) - 1, "a plain answer is expected only at the end"
        return
    assert te.schema_valid(expected["name"], concrete(expected))
    # Every exact value is in the request or in a tool result fed back before this step.
    seen = case["user"] + "".join(s["result"] for s in case["steps"][:index])
    for key, value in expected["arguments"].items():
        enum = te.TOOL_SCHEMAS[expected["name"]]["properties"][key].get("enum")
        if value is not tc.ANY_TEXT and not enum:
            assert value in seen, f"{key}={value!r} cannot be derived from the conversation"
    if index < len(case["steps"]) - 1:
        json.loads(step["result"])


def test_case_set_matches_the_brief():
    cases = tc.cases()
    assert len(tc.TOOLS) == 5 and len({c["case_id"] for c in cases}) == len(cases)
    single = [c for c in cases if c["kind"] == "single"]
    assert {c["phrasing"] for c in single} == {"direct", "question", "indirect"}
    assert {c["intent"] for c in single} >= {"data_profile", "metrics", "compare", "concern", "approval"}
    assert all(len(c["steps"]) > 1 for c in cases if c["kind"] == "multi")
    called = {s["expected"]["name"] for c in cases for s in c["steps"] if s["expected"]}
    assert called == set(tc.TOOL_NAMES)


def test_branch_variants_differ_only_in_the_tool_result():
    convs = {c["conversation"]: c for c in tc.MULTI_TURN}
    for a, b in [("profile_concern", "profile_approval"), ("compare_concern", "compare_approval")]:
        assert convs[a]["phrasings"] == convs[b]["phrasings"]
        assert convs[a]["steps"][0]["expected"] == convs[b]["steps"][0]["expected"]
        assert convs[a]["steps"][0]["result"] != convs[b]["steps"][0]["result"]
        assert convs[a]["steps"][1]["expected"]["name"] != convs[b]["steps"][1]["expected"]["name"]


EXPECTED = tc.call("raise_concern", run_id=tc.R1, severity="high", message=tc.ANY_TEXT)
GOOD = {"run_id": tc.R1, "severity": "high", "message": "men are 5% of the rows"}


@pytest.mark.parametrize("msg, category, tool, args", [
    (message(("raise_concern", GOOD)), "valid", True, True),
    (message(("raise_concern", GOOD | {"severity": "medium"})), "valid", True, False),
    (message(("raise_concern", GOOD | {"run_id": tc.R2})), "valid", True, False),
    (message(("raise_concern", GOOD | {"severity": "critical"})), "invalid", True, False),
    (message(("raise_concern", GOOD | {"message": " "})), "invalid", True, False),
    (message(("raise_concern", GOOD | {"extra": "x"})), "invalid", True, False),
    (message(("raise_concern", {"run_id": tc.R1, "severity": "high"})), "invalid", True, False),
    (message(("request_approval", {"run_id": tc.R1, "summary": "ok"})), "valid", False, False),
    (message(("raise_concern", GOOD), ("request_approval", {"run_id": tc.R1, "summary": "ok"})), "valid", False,
     False),
    (message(("delete_run", {"run_id": tc.R1})), "invalid", False, False),
    ({"role": "assistant", "content": 'raise_concern(run_id="x", severity="high")'}, "as_text", False, False),
    ({"role": "assistant", "content": '{"name": "raise_concern", "arguments": {}}'}, "as_text", False, False),
    ({"role": "assistant", "content": "<tool_call>\n{...}\n</tool_call>"}, "as_text", False, False),
    ({"role": "assistant", "content": "I will raise a concern about this run."}, "none", False, False),
])
def test_score(msg, category, tool, args):
    s = te.score(msg, EXPECTED)
    assert (s["category"], s["correct_tool"], s["correct_args"]) == (category, tool, args)
    assert s["correct"] == args


def test_plain_answer_is_correct_only_where_no_call_is_expected():
    assert te.score({"role": "assistant", "content": "It measures the gap in error rates."}, None)["correct"]
    assert not te.score(message(("get_data_profile", {"upload_id": "upload-05"})), None)["correct"]
    assert not te.score({"role": "assistant", "content": "get_data_profile(upload_id='upload-05')"}, None)["correct"]


def scripted(*messages):
    """A fake chat that answers with the given messages in order and keeps what it was sent."""
    sent = []

    def chat(history):
        sent.append([dict(m) for m in history])
        reply = messages[len(sent) - 1]
        if isinstance(reply, Exception):
            raise reply
        return {"message": reply, "done_reason": "stop", "eval_count": 3}, 0.1
    return chat, sent


CASE = next(c for c in tc.cases() if c["case_id"] == "multi/profile_concern/terse")
PLAIN = {"role": "assistant", "content": "Concern recorded."}


def test_run_case_keeps_the_models_own_correct_calls():
    first = message(("get_data_profile", {"upload_id": "upload-05"})) | {"thinking": "check the profile"}
    chat, sent = scripted(first, message(("raise_concern", GOOD)), PLAIN)
    rows = te.run_case(chat, CASE)
    assert [r["correct"] for r in rows] == [True, True, True] and not any(r["forced"] for r in rows)
    assert sent[1][2]["tool_calls"] == first["tool_calls"] and sent[1][2]["thinking"] == "check the profile"
    assert sent[1][3] == {"role": "tool", "tool_name": "get_data_profile", "content": CASE["steps"][0]["result"]}
    assert len(sent[2]) == 6


def test_run_case_forces_the_reference_after_a_wrong_call_and_keeps_scoring():
    chat, sent = scripted({"role": "assistant", "content": "Let me think."},
                          message(("request_approval", {"run_id": tc.R1, "summary": "fine"})), PLAIN)
    rows = te.run_case(chat, CASE)
    assert [r["category"] for r in rows] == ["none", "valid", "none"]
    assert [r["correct"] for r in rows] == [False, False, True]
    assert [r["forced"] for r in rows] == [True, True, False]
    assert sent[1][2] == te.reference_message(CASE["steps"][0]["expected"])
    assert sent[2][4]["tool_calls"][0]["function"]["arguments"]["message"] == te.REFERENCE_TEXT


def test_run_case_records_errors_and_goes_on():
    chat, _ = scripted(TimeoutError("slow"), message(("raise_concern", GOOD)), PLAIN)
    rows = te.run_case(chat, CASE)
    assert rows[0]["category"] == "error" and "slow" in rows[0]["error"] and rows[0]["forced"]
    assert rows[1]["correct"] and rows[2]["correct"]


def test_summary_counts(tmp_path):
    single = next(c for c in tc.cases() if c["case_id"] == "single/data_profile/direct")
    meta = {"model": "m", "model_digest": "d" * 64, "ollama_version": "0", "runs": 2, "cases": 2,
            "steps_per_run": 4, "base_options": te.BASE_OPTIONS, "cases_sha256": "c" * 64}
    rows = []
    for run_no, step1 in [(1, message(("get_data_profile", {"upload_id": "upload-05"}))),
                          (2, message(("get_data_profile", {"upload_id": "upload-5"})))]:
        chat, _ = scripted(step1)
        rows += [{"type": "step", "run": run_no, "think": "off", "sampling": "greedy", **{
            k: single[k] for k in ("case_id", "kind", "intent", "phrasing")}, **r} for r in te.run_case(chat, single)]
    path = tmp_path / "toolcall_eval_x.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [{"type": "meta", **meta}] + rows) + "\n")
    te.summarize(type("A", (), {"jsonl": str(path)}))
    text = (tmp_path / "toolcall_eval_x_summary.md").read_text()
    assert "| off | greedy | 2/2 (100%) | 2/2 (100%) | 1/2 (50%) |" in text
    assert "think off greedy 0/1" in text and 'upload-5' in text
    assert (tmp_path / "toolcall_eval_x.csv").read_text().count("\n") == 3


def test_eval_is_standard_library_only():
    # It runs in any Python container and on the host (summaries) without extra packages.
    for name in ("toolcall_eval.py", "toolcall_cases.py"):
        tree = ast.parse((ROOT / "experiments" / name).read_text())
        modules = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        modules |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert modules <= set(sys.stdlib_module_names) | {"experiments", "toolcall_cases"}, name


def scored(msg, expected, step=1, case_id="single/concern/question"):
    return {**te.score(msg, expected), "step": step, "message": msg, "case_id": case_id,
            "expected_tool": expected["name"] if expected else ""}


APPROVAL = tc.call("request_approval", run_id=tc.R1, summary=tc.ANY_TEXT)


@pytest.mark.parametrize("msg, expected, kind", [
    (message(("raise_concern", GOOD)), EXPECTED, None),
    (message(("get_model_metrics", {"run_id": tc.R1, "source": "holdout"})), EXPECTED, "read_first"),
    ({"role": "assistant", "content": "Now I need to call compare_models."}, EXPECTED, "stall"),
    ({"role": "assistant", "content": "raise_concern(run_id='x')"}, EXPECTED, "as_text"),
    (message(("raise_concern", GOOD | {"severity": "low"})), EXPECTED, "wrong_args"),
    (message(("request_approval", {"run_id": tc.R1, "summary": "ok"})), EXPECTED, "wrong_action"),
    (message(("raise_concern", GOOD)), tc.call("get_data_profile", upload_id="upload-05"), "wrong_tool"),
    (message(("get_data_profile", {"upload_id": "upload-05"})), tc.call("get_model_metrics", run_id=tc.R1,
                                                                        source="holdout"), "wrong_tool"),
    (message(("get_model_metrics", {"run_id": tc.R1, "source": "holdout"})), None, "call_when_done"),
    (message(("raise_concern", GOOD | {"severity": "x"})), EXPECTED, "invalid"),
    (message(("get_model_metrics", {"run_id": tc.R1, "source": "holdout"}), ("raise_concern", GOOD)), EXPECTED,
     "multiple"),
])
def test_failure_types(msg, expected, kind):
    assert te.failure_type(scored(msg, expected)) == kind
    assert kind is None or kind in te.FAILURE_TYPES


def test_ids_must_come_from_the_conversation():
    cases = {c["case_id"]: c for c in tc.cases()}
    made_up = scored(message(("get_data_profile", {"upload_id": "upload-01"})), EXPECTED)
    assert te.ungrounded_ids(made_up, cases[made_up["case_id"]]) == ["upload_id=upload-01"]
    production = scored(message(("compare_models", {"candidate_run_id": tc.R1, "reference": "production"})), EXPECTED)
    assert te.ungrounded_ids(production, cases[production["case_id"]]) == []
    # The previous candidate's ID is grounded only once the metrics result naming it was fed back.
    case_id = "multi/metrics_compare_previous/terse"
    early = scored(message(("compare_models", {"candidate_run_id": tc.R1, "reference": tc.PREVIOUS})), None, 1, case_id)
    later = early | {"step": 2}
    assert te.ungrounded_ids(early, cases[case_id]) == [f"reference={tc.PREVIOUS}"]
    assert te.ungrounded_ids(later, cases[case_id]) == []
