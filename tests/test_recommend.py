"""The step agents (agents/recommend.py) and the number check (agents/numbers.py), with a fake
LLM: valid output, partly invalid options, all invalid, malformed output (one retry, then the
fail-safe path), a timeout, and an explanation with an invented number."""
import json

import pytest

from agents import numbers, recommend
from agents.llm import LLMError

OPTIONS = [{"name": "split", "description": "Split the rows into training and test rows.", "parameters": {
    "type": "object", "properties": {"test_size": {"type": "number", "minimum": 0.1, "maximum": 0.5, "default": 0.2,
                                                   "description": "share of rows kept apart"}},
    "required": [], "additionalProperties": False}},
    {"name": "stop_run", "description": "Stop the run.", "parameters": {
        "type": "object", "properties": {"reason": {"type": "string", "description": "why"}}, "required": ["reason"]}}]
CONTEXT = {"summary": "598 rows after cleaning; task binary.\nClasses: no 403, yes 195", "facts": {"rows": 598},
           "earlier": [{"step": "cleaning", "option": "cleaning_plan", "params": {"row_operations": []}}],
           "options": OPTIONS, "tools": []}


class FakeLLM:
    """Answers with a scripted tool call (or raises), and remembers what it was sent."""

    def __init__(self, arguments=None, *, tool="submit_recommendation", content="", error=None, calls=None):
        self.arguments, self.tool, self.content, self.error = arguments, tool, content, error
        self.sent = []
        self.calls = calls

    def runtime(self):
        return {"ollama_version": "0.40.13", "model": "qwen3.5:9b", "model_digest": "56671c2a" + "0" * 56,
                "think": False, "options": {"temperature": 0, "seed": 2026, "num_ctx": 8192}}

    def __call__(self, messages, tools, timeout):
        self.sent.append({"messages": messages, "tools": tools, "timeout": timeout})
        if self.error:
            raise self.error
        calls = self.calls if self.calls is not None else (
            [{"function": {"name": self.tool, "arguments": self.arguments}}] if self.arguments is not None else [])
        return {"message": {"role": "assistant", "content": self.content, "tool_calls": calls},
                "prompt_tokens": 900, "output_tokens": 120, "done_reason": "stop", "load_s": 0.01}


class Answers(FakeLLM):
    """Answers each call with the next scripted arguments (or raises the next error)."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)

    def __call__(self, messages, tools, timeout):
        self.sent.append({"messages": messages, "tools": tools, "timeout": timeout})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {"message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": "submit_recommendation", "arguments": answer}}]},
                "prompt_tokens": 900 * len(self.sent), "output_tokens": 120, "done_reason": "stop", "load_s": 0.0}


def validate(option, params):
    """The flow's validator, reduced: split's test_size in range."""
    if option not in ("split", "stop_run"):
        return None, [f"{option!r} is not an option of this step"]
    if option == "split":
        size = params.get("test_size", 0.2)
        if not isinstance(size, (int, float)) or not 0.1 <= size <= 0.5:
            return None, ["test_size: between 0.1 and 0.5"]
        return {"test_size": size}, []
    if not params.get("reason"):
        return None, ["reason: required"]
    return params, []


def run(llm, step="split"):
    return recommend.recommend(step, CONTEXT, (lambda **_: llm) if llm else None, validate)


GOOD = {"analysis": "There are 598 rows and the smaller class has 195, so a fifth of the rows is enough to test.",
        "options": [{"option": "split", "params": {"test_size": 0.2}, "reason": "Keeps most rows for training."},
                    {"option": "split", "params": {"test_size": 0.25}, "reason": "More test rows of class yes."}]}


def test_a_valid_recommendation():
    llm = FakeLLM(GOOD)
    result = run(llm)
    rec, agent = result["recommendation"], result["agent"]
    assert rec["source"] == "agent" and rec["mode"] == "rank" and rec["fallback_reason"] is None
    assert [(o["option"], o["params"]) for o in rec["ranked"]] == [("split", {"test_size": 0.2}),
                                                                   ("split", {"test_size": 0.25})]
    assert rec["dropped"] == [] and rec["number_flags"] == []
    assert agent["model"] == "qwen3.5:9b" and agent["model_digest"].startswith("56671c2a")
    assert agent["prompt"]["sha256"] == recommend.prompt("split")["sha256"] and agent["latency_s"] >= 0
    assert agent["raw_response"]["tool_calls"][0]["function"]["arguments"] == GOOD and agent["error"] is None
    sent = llm.sent[0]
    assert sent["timeout"] == recommend.CALL_TIMEOUT_S and sent["tools"][0]["function"]["name"] == "submit_recommendation"
    system, user = sent["messages"][0]["content"], sent["messages"][1]["content"]
    assert system.startswith("<!-- prompt common, version 1 -->") and "Step: split." in system
    assert "598 rows after cleaning" in user and "- cleaning: cleaning_plan" in user
    assert "- split: Split the rows" in user and "test_size: number 0.1..0.5, optional (default 0.2)" in user


def test_partly_invalid_options_are_dropped_and_recorded():
    proposed = GOOD["options"] + [
        {"option": "split", "params": {"test_size": 0.9}, "reason": "Test on most rows."},
        {"option": "xgboost", "params": {}, "reason": "Fast."},
        {"option": "split", "params": {"test_size": 0.2}, "reason": "Again."},
        {"option": "split", "params": {"test_size": 0.3}},
    ]
    rec = run(FakeLLM(GOOD | {"options": proposed}))["recommendation"]
    assert rec["source"] == "agent" and len(rec["ranked"]) == 2
    assert [d["errors"][0] for d in rec["dropped"]] == ["test_size: between 0.1 and 0.5",
                                                        "'xgboost' is not an option of this step",
                                                        "the same option and parameters as an earlier one",
                                                        "no reason given"]


def test_more_than_three_valid_options_keep_the_first_three():
    proposed = [{"option": "split", "params": {"test_size": s}, "reason": "ok"} for s in (0.2, 0.25, 0.3, 0.35)]
    rec = run(FakeLLM(GOOD | {"options": proposed}))["recommendation"]
    assert [o["params"]["test_size"] for o in rec["ranked"]] == [0.2, 0.25, 0.3]
    assert rec["dropped"][0]["errors"] == ["more than 3 options"]


BAD = GOOD | {"options": [{"option": "split", "params": {"test_size": 0.9}, "reason": "a"},
                          {"option": "deploy", "params": {}, "reason": "b"}]}


def test_all_invalid_options_twice_fall_back_to_the_fail_safe_path():
    llm = FakeLLM(BAD)                                                       # the same answer to the retry
    result = run(llm)
    rec = result["recommendation"]
    assert rec["source"] == "fail_safe" and rec["ranked"] == [] and rec["analysis"] is None
    assert rec["fallback_reason"] == "no valid option after one retry: the 2 proposed were all dropped"
    assert len(rec["dropped"]) == 2 and len(llm.sent) == 2                  # one retry, no more
    assert "The step's full catalog is shown unranked" in rec["note"]
    assert result["agent"]["raw_response"] is not None                     # what the model said is kept
    assert rec["retry"]["analysis"] == GOOD["analysis"] and len(rec["retry"]["dropped"]) == 2


def test_one_retry_sends_the_refusal_reasons_back():
    llm = Answers(BAD, GOOD)
    result = run(llm)
    rec, agent = result["recommendation"], result["agent"]
    assert rec["source"] == "agent" and [o["params"]["test_size"] for o in rec["ranked"]] == [0.2, 0.25]
    assert rec["dropped"] == [] and rec["fallback_reason"] is None
    retry = rec["retry"]
    assert retry["reason"] == "the 2 proposed options were all dropped"
    assert [d["option"] for d in retry["dropped"]] == ["split", "deploy"]
    assert "- option 1 (split): test_size: between 0.1 and 0.5" in retry["message"]
    assert "- option 2 (deploy): 'deploy' is not an option of this step" in retry["message"]
    second = llm.sent[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert second[2]["tool_calls"][0]["function"]["arguments"] == BAD and second[3]["content"] == retry["message"]
    assert second[3]["tool_name"] == "submit_recommendation"
    assert agent["prompt_tokens"] == 1800 and agent["first_attempt"]["prompt_tokens"] == 900  # both calls recorded
    assert agent["first_attempt"]["raw_response"]["tool_calls"][0]["function"]["arguments"] == BAD


def test_a_failed_retry_falls_back_with_the_reason():
    result = run(Answers(BAD, LLMError("Ollama /api/chat: TimeoutError: timed out")))
    rec = result["recommendation"]
    assert rec["source"] == "fail_safe" and rec["fallback_reason"].startswith("the retry failed: LLM failed")
    assert rec["retry"]["dropped"] and result["agent"]["first_attempt"]["error"] is None


def test_no_retry_when_an_option_survives_or_none_is_proposed():
    partly = Answers(GOOD | {"options": BAD["options"] + GOOD["options"][:1]})
    assert run(partly)["recommendation"]["retry"] is None and len(partly.sent) == 1
    empty = FakeLLM({"analysis": "x", "options": []})
    rec = run(empty)["recommendation"]
    assert rec["retry"] is None and rec["fallback_reason"] == "no option proposed" and len(empty.sent) == 1


class Replies(FakeLLM):
    """Answers each call with the next scripted message (a tool call or plain text)."""

    def __init__(self, *messages):
        super().__init__()
        self.messages = list(messages)

    def __call__(self, messages, tools, timeout):
        self.sent.append({"messages": messages, "tools": tools, "timeout": timeout})
        return {"message": {"role": "assistant", "content": ""} | self.messages.pop(0), "prompt_tokens": 900,
                "output_tokens": 120, "done_reason": "stop", "load_s": 0.0}


def tool_call(arguments, name="submit_recommendation"):
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


# Seen live (run 8c5d30, ingest): options written as a JSON string, the list followed by stray text.
BROKEN = GOOD | {"options": json.dumps(GOOD["options"]) + ', "options"}]'}


def test_an_answer_that_cannot_be_read_gets_the_one_retry_with_what_was_wrong():
    llm = Answers(BROKEN, GOOD)
    result = run(llm)
    rec, agent = result["recommendation"], result["agent"]
    assert rec["source"] == "agent" and [o["params"]["test_size"] for o in rec["ranked"]] == [0.2, 0.25]
    assert len(llm.sent) == 2 and rec["fallback_reason"] is None
    retry = rec["retry"]
    assert retry["reason"] == "the first answer could not be read: options: not a list"
    assert retry["dropped"] == [] and retry["analysis"] is None
    assert retry["message"].startswith("Your answer could not be read: options: not a list. Call submit_recommendation")
    assert '"options" as a JSON list (not a string)' in retry["message"]
    second = llm.sent[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"] and second[3]["content"] == retry["message"]
    assert agent["first_attempt"]["error"] == "invalid output: options: not a list" and agent["error"] is None
    assert agent["first_attempt"]["raw_response"]["tool_calls"][0]["function"]["arguments"] == BROKEN


def test_a_second_answer_that_cannot_be_read_falls_back():
    llm = FakeLLM(BROKEN)
    result = run(llm)
    rec = result["recommendation"]
    assert len(llm.sent) == 2 and rec["source"] == "fail_safe"
    assert rec["fallback_reason"] == "the retry failed: options: not a list"
    assert result["agent"]["error"] == "invalid output: options: not a list" and rec["retry"]["dropped"] == []


def test_a_plain_text_answer_is_told_why_as_the_persons_word():
    llm = Replies({"content": "I recommend a test size of 0.2."}, tool_call(GOOD))
    rec = run(llm)["recommendation"]
    assert rec["source"] == "agent" and "plain text" in rec["retry"]["reason"]
    assert [m["role"] for m in llm.sent[1]["messages"]] == ["system", "user", "assistant", "user"]


def test_an_explanation_that_cannot_be_read_gets_the_retry_too():
    llm = Replies(tool_call({"explanation": ""}, "submit_explanation"),
                  tool_call({"explanation": "The model beats the baseline."}, "submit_explanation"))
    rec = run(llm, step="train")["recommendation"]
    assert rec["source"] == "agent" and rec["analysis"] == "The model beats the baseline."
    assert rec["retry"]["reason"] == "the first answer could not be read: explanation: missing or not text"
    assert '"explanation" as plain text' in rec["retry"]["message"]


@pytest.mark.parametrize("first, second, reason", [
    (BAD, BROKEN, "the retry failed: options: not a list"),
    (BROKEN, BAD, "no valid option after one retry: the 2 proposed were all dropped"),
])
def test_there_is_only_one_retry_whatever_its_reason(first, second, reason):
    llm = Answers(first, second)
    rec = run(llm)["recommendation"]
    assert len(llm.sent) == 2 and rec["source"] == "fail_safe" and rec["fallback_reason"] == reason


@pytest.mark.parametrize("llm, reason", [
    (FakeLLM(None, content="I recommend a test size of 0.2."), "answered in plain text"),
    (FakeLLM(GOOD, tool="submit_answer"), "called 'submit_answer'"),
    (FakeLLM("{not json"), "not valid JSON"),
    (FakeLLM(["a list"]), "not an object"),
    (FakeLLM({"options": GOOD["options"]}), "analysis: missing"),
    (FakeLLM({"analysis": "x", "options": "split"}), "options: not a list"),
    (FakeLLM({"analysis": "x", "options": []}), "no option proposed"),
])
def test_malformed_output_falls_back_to_the_fail_safe_path(llm, reason):
    result = run(llm)
    assert result["recommendation"]["source"] == "fail_safe" and reason in result["recommendation"]["fallback_reason"]


def test_arguments_sent_as_a_json_string_are_read():
    assert run(FakeLLM(json.dumps(GOOD)))["recommendation"]["source"] == "agent"
    # seen live: options (or an option's params) written as a JSON string inside the arguments
    nested = GOOD | {"options": json.dumps(GOOD["options"])}
    assert len(run(FakeLLM(nested))["recommendation"]["ranked"]) == 2
    as_text = GOOD | {"options": [o | {"params": json.dumps(o["params"])} for o in GOOD["options"]]}
    assert [o["params"] for o in run(FakeLLM(as_text))["recommendation"]["ranked"]] == [{"test_size": 0.2},
                                                                                        {"test_size": 0.25}]


TIMED_OUT = LLMError("Ollama /api/chat: TimeoutError: timed out", timed_out=True)


def test_a_second_timeout_falls_back_to_the_fail_safe_path():
    llm = FakeLLM(error=TIMED_OUT)
    result = run(llm)
    rec, agent = result["recommendation"], result["agent"]
    assert len(llm.sent) == 2
    assert rec["source"] == "fail_safe" and "LLM failed: Ollama /api/chat: TimeoutError" in rec["fallback_reason"]
    assert agent["error"] == rec["fallback_reason"] and agent["latency_s"] is not None
    assert [a["error"] for a in agent["timed_out_attempts"]] == [str(TIMED_OUT)]


def test_a_timeout_is_tried_once_more_and_recorded():
    llm = Answers(TIMED_OUT, GOOD)
    result = run(llm)
    rec, agent = result["recommendation"], result["agent"]
    assert len(llm.sent) == 2 and rec["source"] == "agent" and rec["ranked"] and agent["error"] is None
    assert len(agent["timed_out_attempts"]) == 1 and agent["prompt_tokens"] == 1800


def test_another_llm_failure_is_not_retried():
    llm = FakeLLM(error=LLMError("Ollama /api/chat: HTTPError: HTTP Error 500"))
    result = run(llm)
    assert len(llm.sent) == 1 and result["recommendation"]["source"] == "fail_safe"
    assert "timed_out_attempts" not in result["agent"]


def test_ollama_unreachable_and_agents_off():
    class Down(FakeLLM):
        def runtime(self):
            raise LLMError("Ollama /api/version: URLError: connection refused")

    assert "connection refused" in run(Down(GOOD))["recommendation"]["fallback_reason"]
    off = run(None)
    assert off["recommendation"]["fallback_reason"] == recommend.AGENTS_OFF and off["agent"] is None


def test_an_explanation_with_an_invented_number_is_flagged():
    text = "The model reaches a ROC AUC of 0.98 against 0.5 for the baseline, above the 0.55 needed. It is 12% better."
    context = CONTEXT | {"summary": "Gate PASSED.\n- beats_baseline: passed (roc_auc 0.979592 vs dummy_classifier 0.5:"
                                    " at least 0.55 needed (baseline + 0.05))", "facts": {"passed": True}}
    llm = FakeLLM({"explanation": text}, tool="submit_explanation")
    rec = recommend.recommend("gate", context | {"options": OPTIONS[1:]}, lambda **_: llm, validate)["recommendation"]
    assert rec["source"] == "agent" and rec["mode"] == "explain" and rec["ranked"] == [] and rec["analysis"] == text
    assert rec["number_flags"] == [{"number": "12%", "where": "explanation", "message": numbers.MESSAGE}]      # 0.98, 0.5, 0.55 are in the facts
    assert llm.sent[0]["tools"][0]["function"]["name"] == "submit_explanation"


def test_the_analysis_may_quote_its_options_parameters():
    analysis = "A test share of 0.25 keeps more rows of class yes than 0.2; 0.4 is not proposed."
    rec = run(FakeLLM(GOOD | {"analysis": analysis}))["recommendation"]
    assert rec["number_flags"] == [{"number": "0.4", "where": "analysis", "message": numbers.MESSAGE}]


def test_a_reason_may_quote_its_own_parameters_but_not_invent():
    options = [{"option": "split", "params": {"test_size": 0.25}, "reason": "Keeps 0.25 of the rows, 150 of them."},
               {"option": "split", "params": {"test_size": 0.2}, "reason": "The default."}]
    rec = run(FakeLLM(GOOD | {"options": options}))["recommendation"]
    assert rec["number_flags"] == [{"number": "150", "where": "reason 1 (split)", "message": numbers.MESSAGE}]
    assert numbers.MESSAGE == "not found in the facts, please verify"


def test_every_step_has_a_versioned_prompt():
    for step in recommend.RECOMMEND_STEPS + recommend.EXPLAIN_STEPS:
        p = recommend.prompt(step)
        assert p["versions"]["common.md"] >= 1 and p["versions"][f"{step}.md"] >= 1 and len(p["sha256"]) == 64
    assert recommend.prompt("cleaning")["versions"]["cleaning.md"] == 3      # booleans read as 1/0
    assert recommend.prompt("gate")["versions"]["gate.md"] == 3              # the comparison line copied, robustness redefined
    assert recommend.prompt("model", extra="chat")["versions"]["chat.md"] == 1
    with pytest.raises(ValueError, match="no agent"):
        recommend.mode_of("deploy")


def test_the_chat_asks_for_a_longer_reply_than_a_recommendation():
    asked = []

    def factory(**overrides):
        asked.append(overrides)
        return FakeLLM({"answer": "Yes."}, tool="submit_answer") if overrides else FakeLLM(GOOD)

    recommend.recommend("split", CONTEXT, factory, validate)
    recommend.chat("split", CONTEXT, "Why?", [], factory, validate)
    assert asked == [{}, {"num_predict": recommend.CHAT_NUM_PREDICT}] and recommend.CHAT_NUM_PREDICT == 2048


def test_the_chat_answers_and_may_rerank():
    answer = {"answer": "A larger test share gives a steadier score with 195 rows of class yes.",
              "options": [{"option": "split", "params": {"test_size": 0.3}, "reason": "More test rows."},
                          {"option": "split", "params": {"test_size": 0.7}, "reason": "Too many."}]}
    llm = FakeLLM(answer, tool="submit_answer")
    history = [{"question": "What does test_size do?", "answer": "It sets the share of test rows.", "options": None}]
    turn = recommend.chat("split", CONTEXT, "Should I keep more rows for the test?", history, lambda **_: llm, validate)
    assert turn["answer"] == answer["answer"] and turn["error"] is None and turn["number_flags"] == []
    assert [o["params"] for o in turn["options"]] == [{"test_size": 0.3}] and len(turn["dropped"]) == 1
    sent = [m["content"] for m in llm.sent[0]["messages"]]
    assert sent[2:] == ["What does test_size do?", "It sets the share of test rows.",
                        "Should I keep more rows for the test?"]
    assert "version 1 -->" in sent[0] and "The person asks you a question" in sent[0]
    unreadable = FakeLLM({"answer": "Keep 0.2.", "options": "[{not json"}, tool="submit_answer")
    kept = recommend.chat("split", CONTEXT, "Which size?", [], lambda **_: unreadable, validate)
    assert kept["answer"] == "Keep 0.2." and kept["options"] is None and kept["error"] is None
    assert kept["dropped"][0]["errors"] == ["options unreadable: options: not a list"]
    # an answer in plain text (no tool call) is kept, without options, and number-checked
    words = recommend.chat("split", CONTEXT, "Why?", [], lambda **_: FakeLLM(None, content=" Because 598 rows. "),
                           validate)
    assert words["answer"] == "Because 598 rows." and words["answered_in_text"] is True and words["error"] is None
    assert words["options"] is None and words["number_flags"] == []
    invented = recommend.chat("split", CONTEXT, "Why?", [], lambda **_: FakeLLM(None, content="About 512 rows."),
                              validate)
    assert [f["number"] for f in invented["number_flags"]] == ["512"]
    failed = recommend.chat("split", CONTEXT, "Why?", [], lambda **_: FakeLLM(None, content="  "), validate)
    assert failed["answer"] is None and "plain text" in failed["error"] and failed["answered_in_text"] is False
    # a turn that got no answer is not sent back: the model would answer it instead of the new question
    later = FakeLLM({"answer": "Yes."}, tool="submit_answer")
    recommend.chat("split", CONTEXT, "And now?", [failed, words], lambda **_: later, validate)
    assert [m["content"] for m in later.sent[0]["messages"]][2:] == ["Why?", "Because 598 rows.", "And now?"]
    with pytest.raises(ValueError):
        recommend.chat("split", CONTEXT, " ", [], lambda **_: llm, validate)


# --- the number check ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("ROC AUC 0.98 (0.979592), 32.6% of rows, 30,000 rows", []),
    ("PAY_AMT1 and X2 and the 2nd column", []),
    ("ROC AUC 0.97", []),                    # cut to two decimals
    ("ROC AUC 0.96", ["0.96"]),
    ("about 31%", ["31%"]),
    ("3 rows", ["3"]),                       # a whole number must be given exactly: 2.6 is not 3
    ("30000 rows and 98% and 97%", []),      # a percentage may be rounded or cut: 97.9592%
    ("1 model", ["1"]),                      # 0.979592 does not make "1" a fact
    ("0.326 of the rows", []),               # 32.6% as a share
    ("dates 2025-01-03", ["2025", "01", "03"]),
])
def test_number_check(text, expected):
    given = {"auc": 0.979592, "share": "32.6%", "rows": 30000, "mean": 2.6}
    assert numbers.unsupported(text, numbers.allowed_numbers(given)) == expected


def test_a_cleaning_plan_that_keeps_a_leakage_flagged_column_is_flagged_beside_the_number_check():
    facts = {"target": {"column": "cnt", "leakage": [{"column": "casual", "severity": "high", "code": "sum_of_target",
                                                      "reason": "casual + registered = cnt"}]}}
    keeps = {"row_operations": [], "transforms": [{"tool": "clip_outliers", "params": {"columns": ["casual"]}}]}
    drops = {"row_operations": [], "transforms": [{"tool": "drop_columns", "params": {"columns": ["casual"]}}]}
    answer = {"analysis": "casual leaks the target.", "options": [
        {"option": "cleaning_plan", "params": keeps, "reason": "Clips casual."},
        {"option": "cleaning_plan", "params": drops, "reason": "Drops casual."}]}
    context = CONTEXT | {"options": [{"name": "cleaning_plan", "description": "A plan.", "parameters": {
        "type": "object", "properties": {}, "required": []}}]}
    rec = recommend.recommend("cleaning", context, lambda **_: FakeLLM(answer), lambda o, p: (p, []),
                              facts=facts)["recommendation"]
    assert len(rec["ranked"]) == 2                                   # kept: a warning, not a refusal
    assert rec["leakage_flags"] == [{"rank": 1, "where": "option 1 (cleaning_plan)", "columns": ["casual"],
                                     "message": "keeps leakage-flagged columns: casual"}]
    turn = recommend.chat("cleaning", context, "Which plan?", [], lambda **_: FakeLLM(
        {"answer": "The first.", "options": answer["options"]}, tool="submit_answer"), lambda o, p: (p, []), facts=facts)
    assert [f["where"] for f in turn["leakage_flags"]] == ["chat option 1 (cleaning_plan)"]
    assert run(FakeLLM(GOOD))["recommendation"]["leakage_flags"] == []     # no facts given: nothing to compare
