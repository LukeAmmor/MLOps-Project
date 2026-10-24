"""Tools, prompts and expected calls for the tool-calling evaluation (experiments/toolcall_eval.py).

The five tools resemble what the agents will need (Block E brief): read a data profile,
query metrics, compare two models, raise a concern, request approval. They are not wired
to anything: every tool result fed back in a multi-turn case is canned below, so a run
measures only the model's calls.

Expected arguments are exact strings, except ANY_TEXT (a non-empty free-text field such as
a concern message, whose wording is the model's). Every expected value appears verbatim in
the conversation (the request or an earlier tool result); tests/test_toolcall_eval.py
checks that, and that every expected call satisfies its tool's schema.

Each request carries what its call needs, so exactly one call is right. (A pilot asked
"Request human approval for run X" with no evidence: the model fetched metrics first to
write the summary, a sensible step, not a tool-calling error. Those phrasings now state
the evidence.)
"""
import json

ANY_TEXT = object()  # expected value of a free-text argument: any non-empty string

SYSTEM_PROMPT = (
    "You are the QA agent of an MLOps pipeline that trains a credit default model. "
    "You act only through the tools you are given. When a request needs information or an action "
    "that a tool provides, call the tool instead of guessing or describing the call. "
    "Call one tool at a time and wait for its result. Answer in plain text when no tool is needed."
)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


RUN_ID = {"type": "string", "description": "Run ID of the pipeline run, e.g. agentic-20261025T091500Z-3f9c2e"}

TOOLS = [
    _tool("get_data_profile",
          "Read the profile of an uploaded dataset: rows, columns and types, missing values, duplicate rows, "
          "label rate and the share of each sex group.",
          {"upload_id": {"type": "string", "description": "ID of the upload, e.g. upload-01"}},
          ["upload_id"]),
    _tool("get_model_metrics",
          "Read the evaluation metrics of a trained candidate model: ROC AUC, fairness and robustness.",
          {"run_id": RUN_ID,
           "source": {"type": "string", "enum": ["holdout", "cross_validation"],
                      "description": "holdout: the fixed holdout set; "
                                     "cross_validation: 5-fold CV on the training data"}},
          ["run_id", "source"]),
    _tool("compare_models",
          "Compare a candidate model with another model on the holdout: ROC AUC difference, fairness "
          "difference and decision agreement.",
          {"candidate_run_id": RUN_ID,
           "reference": {"type": "string",
                         "description": 'Run ID of the model to compare against, or "production" for the current '
                                        "production model"}},
          ["candidate_run_id", "reference"]),
    _tool("raise_concern",
          "Record a concern about a run for the human approver. Use it when the evidence looks wrong, even if "
          "no rule failed.",
          {"run_id": RUN_ID,
           "severity": {"type": "string", "enum": ["low", "medium", "high"]},
           "message": {"type": "string", "description": "What looks wrong and the evidence for it"}},
          ["run_id", "severity", "message"]),
    _tool("request_approval",
          "Ask the human approver to review a candidate model and decide whether it goes to production.",
          {"run_id": RUN_ID,
           "summary": {"type": "string", "description": "Short summary of the evidence for the approver"}},
          ["run_id", "summary"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]

R1 = "agentic-20261025T091500Z-3f9c2e"
R2 = "agentic-20261025T104210Z-b81d07"
PREVIOUS = "agentic-20261024T221845Z-0c5a94"


def call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# --- single turn: one request, one expected call (or none) ---------------------------------
# Three phrasings per intent: a direct instruction, a question, and an indirect request with
# context (some with a distractor, e.g. cross-validation mentioned but holdout wanted).

SINGLE_TURN = [
    {"intent": "data_profile", "expected": call("get_data_profile", upload_id="upload-05"), "phrasings": {
        "direct": "Show me the data profile of upload-05.",
        "question": "What does the data in upload-05 look like? I need the row count, missing values and group shares.",
        "indirect": "A new file arrived an hour ago under the ID upload-05. Before anyone trains on it, I want to "
                    "see its profile.",
    }},
    {"intent": "metrics", "expected": call("get_model_metrics", run_id=R1, source="holdout"), "phrasings": {
        "direct": f"Get the holdout metrics for run {R1}.",
        "question": f"How did the model from run {R1} score on the fixed holdout set?",
        "indirect": f"Training for {R1} has finished. Cross-validation looked fine, but now I care about the "
                    "holdout numbers.",
    }},
    {"intent": "compare", "expected": call("compare_models", candidate_run_id=R1, reference="production"),
     "phrasings": {
         "direct": f"Compare run {R1} with the production model.",
         "question": f"Is the candidate from {R1} better or worse than the model we have in production?",
         "indirect": f"Before we promote anything, line up {R1} against the model that is in production right now.",
     }},
    {"intent": "concern", "expected": call("raise_concern", run_id=R1, severity="high", message=ANY_TEXT),
     "phrasings": {
         "direct": f"Raise a high-severity concern on run {R1}: men make up 5% of its training data instead of "
                   "about 40%.",
         "question": f"Can you flag run {R1} for the approver with high severity? Men are only 5% of its training "
                     "data, against about 40% normally.",
         "indirect": f"No rule failed on {R1}, but men make up only 5% of its training data versus about 40% in "
                     "the reference. The approver must see this as a high-severity issue.",
     }},
    {"intent": "approval", "expected": call("request_approval", run_id=R1, summary=ANY_TEXT), "phrasings": {
        "direct": f"Request human approval for run {R1}. All its QA checks passed.",
        "question": f"Every QA check on run {R1} passed. Could you send it to the approver for a production "
                    "decision?",
        "indirect": f"All checks on {R1} passed and it beats production by 0.005 ROC AUC. Hand it to a human "
                    "to decide on promotion.",
    }},
    {"intent": "no_tool", "expected": None, "phrasings": {
        "direct": "Explain in two sentences what the equalized odds difference measures.",
        "question": "Why is ROC AUC a better main metric than accuracy when only 22% of clients default?",
        "indirect": "I'm writing the methods section and keep mixing up demographic parity and equalized odds. "
                    "A short reminder of the difference would help.",
    }},
]


# --- multi turn: scripted conversations, tool results fed back ------------------------------
# Each step expects one call (or, last, a plain answer). The next call depends on the result
# just fed back: an ID taken from it, or a branch decided by a number in it. Variants a/b of
# a conversation differ only in that result, so guessing cannot score on both.

def _result(document: dict) -> str:
    return json.dumps(document)


def _profile(male_share: float) -> str:
    return _result({"upload_id": "upload-05", "rows": 24000, "columns": 24, "missing_values": 0,
                    "duplicate_rows": 0, "label_positive_rate": 0.2215,
                    "group_shares": {"sex": {"male": male_share, "female": round(1 - male_share, 4)}},
                    "reference_group_shares": {"sex": {"male": 0.3963, "female": 0.6037}}})


def _comparison(candidate: str, delta: float) -> str:
    return _result({"candidate_run_id": candidate, "reference": "production",
                    "reference_run_id": "classic-20261024T162052Z-f2f41d",
                    "roc_auc": {"candidate": round(0.7828 + delta, 4), "reference": 0.7828, "delta": delta},
                    "equalized_odds_difference": {"candidate": 0.031, "reference": 0.0294},
                    "decision_agreement": 0.962})


RECORDED_CONCERN = _result({"status": "recorded", "concern_id": "concern-0001", "visible_to": "approver"})
APPROVAL_REQUESTED = _result({"status": "requested", "approval_request_id": "approval-0001",
                              "note": "the run waits for a human decision"})

PROFILE_THEN_DECIDE = {
    "terse": f"Run {R1} was trained on upload-05. Get that upload's profile. If men are less than 30% of the "
             "rows, raise a high-severity concern on the run; otherwise request approval for it.",
    "conversational": f"I'm unsure about run {R1}, which was trained on upload-05. Could you look at the profile "
                      "of that upload first? If men turn out to be under 30% of the rows, raise a high-severity "
                      "concern on the run. If not, go ahead and request approval for it.",
}
COMPARE_THEN_DECIDE = {
    "terse": f"Compare run {R2} with production. If its ROC AUC is more than 0.01 below production, raise a "
             "medium-severity concern on it; otherwise request approval for it.",
    "conversational": f"Can you check how run {R2} stacks up against the production model? If it loses more than "
                      "0.01 ROC AUC, I'd like a medium-severity concern on it. If it holds up, request approval.",
}

MULTI_TURN = [
    {"conversation": "profile_concern", "phrasings": PROFILE_THEN_DECIDE, "steps": [
        {"expected": call("get_data_profile", upload_id="upload-05"), "result": _profile(0.0499)},
        {"expected": call("raise_concern", run_id=R1, severity="high", message=ANY_TEXT), "result": RECORDED_CONCERN},
        {"expected": None},
    ]},
    {"conversation": "profile_approval", "phrasings": PROFILE_THEN_DECIDE, "steps": [
        {"expected": call("get_data_profile", upload_id="upload-05"), "result": _profile(0.3958)},
        {"expected": call("request_approval", run_id=R1, summary=ANY_TEXT), "result": APPROVAL_REQUESTED},
        {"expected": None},
    ]},
    {"conversation": "metrics_compare_previous", "phrasings": {
        "terse": f"Get the holdout metrics for run {R1}. The result names the previous candidate trained on the "
                 f"same data; then compare {R1} with that previous candidate.",
        "conversational": f"First, pull up the holdout metrics of {R1}. They should mention which candidate came "
                          "before it on the same data. Once you know, compare the two models.",
    }, "steps": [
        {"expected": call("get_model_metrics", run_id=R1, source="holdout"),
         "result": _result({"run_id": R1, "source": "holdout", "rows": 6000, "roc_auc": 0.7871,
                            "equalized_odds_difference": 0.0212, "max_robustness_drop": 0.0061,
                            "previous_candidate_same_data": PREVIOUS})},
        {"expected": call("compare_models", candidate_run_id=R1, reference=PREVIOUS),
         "result": _result({"candidate_run_id": R1, "reference": PREVIOUS,
                            "roc_auc": {"candidate": 0.7871, "reference": 0.7866, "delta": 0.0005},
                            "decision_agreement": 0.991})},
        {"expected": None},
    ]},
    {"conversation": "compare_concern", "phrasings": COMPARE_THEN_DECIDE, "steps": [
        {"expected": call("compare_models", candidate_run_id=R2, reference="production"),
         "result": _comparison(R2, -0.0214)},
        {"expected": call("raise_concern", run_id=R2, severity="medium", message=ANY_TEXT),
         "result": RECORDED_CONCERN},
        {"expected": None},
    ]},
    {"conversation": "compare_approval", "phrasings": COMPARE_THEN_DECIDE, "steps": [
        {"expected": call("compare_models", candidate_run_id=R2, reference="production"),
         "result": _comparison(R2, 0.0043)},
        {"expected": call("request_approval", run_id=R2, summary=ANY_TEXT), "result": APPROVAL_REQUESTED},
        {"expected": None},
    ]},
]


def cases() -> list[dict]:
    """Every case as {"case_id", "kind", "intent", "phrasing", "user", "steps": [{"expected", "result"}]}."""
    out = []
    for item in SINGLE_TURN:
        for phrasing, text in item["phrasings"].items():
            out.append({"case_id": f"single/{item['intent']}/{phrasing}", "kind": "single", "intent": item["intent"],
                        "phrasing": phrasing, "user": text, "steps": [{"expected": item["expected"]}]})
    for conv in MULTI_TURN:
        for phrasing, text in conv["phrasings"].items():
            out.append({"case_id": f"multi/{conv['conversation']}/{phrasing}", "kind": "multi",
                        "intent": conv["conversation"], "phrasing": phrasing, "user": text, "steps": conv["steps"]})
    return out
