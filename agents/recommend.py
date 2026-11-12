"""The step agents (Block L): one recommender with step-specific instructions.

At the RECOMMEND stage (pipeline/flow.py) the agent reads the step's compact facts, its catalog
options (names, descriptions, parameters with their ranges) and the run's earlier decisions,
and answers with one tool call:
  - recommending steps (ingest, cleaning, split, model): submit_recommendation, a short
    analysis and 2 to 3 options, best first, each a catalog option, its parameters and a
    one-sentence reason;
  - explaining steps (train, gate, registry, release, promote): submit_explanation, a short explanation
    of the facts; the options stay confirm or stop, unranked.
Every proposed option is validated against the catalog and the data (the validate function
the flow passes): an invalid one is dropped and recorded with why. When every option of a
recommendation is dropped, the agent gets one retry (Block L review): the refusal reasons go
back to it as the tool's answer, and it may submit again once; the first attempt, the reasons
sent and the second call are recorded (recommendation.retry, agent.first_attempt). An answer that
cannot be read (plain text, another tool, arguments or options that are not valid JSON of the
right shape, a missing analysis) gets the same single retry, with what was wrong (live, run
8c5d30: options written as a JSON string with stray text after the list); nothing is repaired.
A call that times out is sent once more, and the timed-out attempt is recorded
(agent.timed_out_attempts). No other retry: a second timeout, an LLM error, or a second answer
that cannot be read or has no valid option goes straight to the fail-safe path.
Every number in the agent's text is checked against what it was given (agents/numbers.py);
unsupported numbers are flagged to the person. If the LLM is unavailable, times out, answers
badly, or no option survives, the step falls back to the fail-safe path (the full catalog,
unranked), with the reason recorded. The full catalog is always shown besides the agent's
options, and the person decides.

Instructions are prompt files in agents/prompts/ (common.md + <step>.md, each with a version
line); the exact system prompt's SHA-256 is recorded with each call, as are the model, its
digest, the raw response and the latency.

    result = recommend(step, context, llm_factory, validate)
    result["recommendation"]   # what the person sees, and the audit record keeps
    result["agent"]            # the LLM call: model, digest, prompt hash, raw response, latency
"""
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable

from agents import numbers
from agents.llm import LLMError

PROMPTS = Path(__file__).resolve().parent / "prompts"
RECOMMEND_STEPS = ("ingest", "cleaning", "split", "model")
EXPLAIN_STEPS = ("train", "gate", "registry", "release", "promote")
NUM_CTX = 8192                 # every agent call: Ollama reloads the model when num_ctx changes
CALL_TIMEOUT_S = 120           # absorbs a cold model load (about 80 s, see the Ollama notes)
TIMEOUT_RETRIES = 1            # a call that timed out is sent once more: Ollama can stall for a minute or
                               # two with the model loaded (live, run 07908b: 4.83 tokens/s instead of ~1,900)
MAX_OPTIONS = 3
CHAT_HISTORY_TURNS = 6         # earlier chat turns sent back to the model
CHAT_NUM_PREDICT = 2048        # a chat answer may carry 3 full plans (Block L review); recommendations keep 1024
FAIL_SAFE_NOTE = "The step's full catalog is shown unranked; the person decides."
RETRY_ATTEMPT_FIELDS = ("latency_s", "load_s", "prompt_tokens", "output_tokens", "raw_response", "error")

# validate(option, params) -> (normalized params, []) or (None, [reasons])
Validator = Callable[[str, dict], tuple]


# --- prompts and messages -------------------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt(step: str, extra: str | None = None) -> dict:
    """The system prompt for a step: common.md, <step>.md (and chat.md for a chat), joined."""
    names = ["common.md", f"{step}.md"] + ([f"{extra}.md"] if extra else [])
    texts = {name: (PROMPTS / name).read_text() for name in names}
    versions = {}
    for name, text in texts.items():
        found = re.match(r"<!-- prompt (\w+), version (\d+) -->", text)
        if not found or found.group(1) != name[:-3]:
            raise ValueError(f"agents/prompts/{name}: the first line must be <!-- prompt {name[:-3]}, version N -->")
        versions[name] = int(found.group(2))
    text = "\n\n".join(t.strip() for t in texts.values())
    return {"text": text, "sha256": _sha(text), "files": {n: _sha(t) for n, t in texts.items()}, "versions": versions}


def _type_of(schema: dict, defs: dict) -> str:
    if "$ref" in schema:
        schema = defs[schema["$ref"].split("/")[-1]]
    if schema.get("type") == "object" and schema.get("properties"):
        return "{" + ", ".join(f"{k}: {_type_of(v, defs)}" for k, v in schema["properties"].items()) + "}"
    if "anyOf" in schema:
        kinds = [_type_of(s, defs) for s in schema["anyOf"]]
        return " or ".join(dict.fromkeys(kinds))
    if "const" in schema:
        return json.dumps(schema["const"])
    if "enum" in schema:
        return "one of " + "|".join(json.dumps(v) for v in schema["enum"])
    kind = schema.get("type", "any")
    if kind == "array":
        return f"list of {_type_of(schema.get('items', {}), defs)}"
    if kind == "object":
        values = schema.get("additionalProperties")
        return f"{{column: {_type_of(values, defs)}}}" if isinstance(values, dict) else "object"
    bounds = []
    if "minimum" in schema or "maximum" in schema:
        bounds.append(f"{schema.get('minimum', '')}..{schema.get('maximum', '')}")
    return kind + (f" {bounds[0]}" if bounds else "")


def render_tool(describe: dict) -> str:
    """One catalog entry as compact text: name(parameters): description."""
    schema = describe["parameters"]
    defs = schema.get("$defs", {})
    params = []
    for name, prop in schema.get("properties", {}).items():
        text = f"{name}: {_type_of(prop, defs)}"
        if name not in schema.get("required", []):
            text += f", optional (default {json.dumps(prop.get('default'))})" if "default" in prop else ", optional"
        if prop.get("description"):
            text += f" - {prop['description']}"
        params.append(text)
    head = f"- {describe['name']}: {describe['description']}"
    return head + "".join(f"\n    {p}" for p in params) if params else head + "\n    (no parameters)"


def catalog_text(options: list[dict], tools: list[dict]) -> str:
    text = "Options of this step (recommend only these):\n" + "\n".join(render_tool(o) for o in options)
    if tools:
        text += "\n\nTools a cleaning_plan may list:\n" + "\n".join(render_tool(t) for t in tools)
    return text


def user_message(step: str, context: dict) -> str:
    parts = [f"Step: {step}", "Facts (computed by code):", context["summary"]]
    if context.get("facts") is not None:
        parts += ["Facts as data:", json.dumps(context["facts"], separators=(",", ":"), default=str)]
    earlier = context.get("earlier") or []
    parts += ["Earlier decisions in this run:",
              "\n".join(f"- {d['step']}: {d['option']} {json.dumps(d['params'], separators=(',', ':'))}"
                        for d in earlier) or "- none yet",
              catalog_text(context["options"], context.get("tools") or [])]
    return "\n\n".join(parts)


def _option_schema(names: list[str]) -> dict:
    return {"type": "object", "properties": {
        "option": {"type": "string", "enum": names, "description": "an option name from the catalog"},
        "params": {"type": "object", "description": "the option's parameters, as listed in the catalog"},
        "reason": {"type": "string", "description": "one sentence: why this option"}},
        "required": ["option", "params", "reason"]}


def tool_schema(mode: str, names: list[str]) -> dict:
    if mode == "rank":
        name, description, properties, required = (
            "submit_recommendation", "Your recommendation: a short analysis and 2 to 3 options, best first.",
            {"analysis": {"type": "string", "description": "2 to 4 sentences: what in the facts matters here"},
             "options": {"type": "array", "minItems": 2, "maxItems": MAX_OPTIONS, "items": _option_schema(names),
                         "description": "2 to 3 options, best first"}}, ["analysis", "options"])
    elif mode == "explain":
        name, description, properties, required = (
            "submit_explanation", "Your explanation of the facts for the person.",
            {"explanation": {"type": "string", "description": "a few sentences explaining the facts"}},
            ["explanation"])
    else:
        name, description, properties, required = (
            "submit_answer", "Your answer to the person's question, and optionally 1 to 3 options, best first.",
            {"answer": {"type": "string", "description": "1 to 4 sentences"},
             "options": {"type": "array", "maxItems": MAX_OPTIONS, "items": _option_schema(names),
                         "description": "optional: a new or re-ranked list of options, best first"}}, ["answer"])
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


# --- the call ---------------------------------------------------------------------------------------

class BadOutput(ValueError):
    pass


PLAIN_TEXT = "the model answered in plain text, without calling the tool"


def _arguments(reply: dict, tool_name: str) -> dict:
    calls = (reply.get("message") or {}).get("tool_calls") or []
    if not calls:
        raise BadOutput(PLAIN_TEXT)
    function = calls[0].get("function") or {}
    if function.get("name") != tool_name:
        raise BadOutput(f"the model called {function.get('name')!r}, not {tool_name}")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            raise BadOutput("the tool call's arguments are not valid JSON") from None
    if not isinstance(arguments, dict):
        raise BadOutput("the tool call's arguments are not an object")
    return arguments


def _text(arguments: dict, key: str, required: bool = True) -> str | None:
    value = arguments.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise BadOutput(f"{key}: missing or not text")
    return value.strip()


AGENTS_OFF = "agents are off for this run (no LLM configured)"


def _call(llm_factory, mode: str, messages: list[dict], names: list[str], system: dict):
    """(arguments or None, agent record or None when no call was made, error or None)."""
    reply, agent, error = _ask(llm_factory, mode, messages, names, system)
    if error:
        return None, agent, error
    try:
        return _arguments(reply, tool_schema(mode, names)["function"]["name"]), agent, None
    except BadOutput as e:
        agent["error"] = f"invalid output: {e}"
        return None, agent, agent["error"]


def _ask(llm_factory, mode: str, messages: list[dict], names: list[str], system: dict):
    """(the LLM's reply or None, agent record or None when no call was made, error or None): the call
    itself, with its one resend after a timeout; reading the answer is the caller's part."""
    if llm_factory is None:
        return None, None, AGENTS_OFF
    agent = {"model": None, "model_digest": None, "ollama_version": None, "settings": None,
             "prompt": {k: system[k] for k in ("sha256", "files", "versions")}, "latency_s": None,
             "load_s": None, "prompt_tokens": None, "output_tokens": None, "raw_response": None, "error": None}
    tool = tool_schema(mode, names)
    try:
        llm = llm_factory(**({"num_predict": CHAT_NUM_PREDICT} if mode == "chat" else {}))
        runtime = llm.runtime()
        agent.update(model=runtime["model"], model_digest=runtime["model_digest"],
                     ollama_version=runtime["ollama_version"],
                     settings={"think": runtime["think"], "options": runtime["options"]})
        for attempts_left in range(TIMEOUT_RETRIES, -1, -1):
            started = time.monotonic()
            try:
                reply = llm(messages, [tool], timeout=CALL_TIMEOUT_S)
                break
            except LLMError as e:
                if not e.timed_out or not attempts_left:
                    raise
                agent["timed_out_attempts"] = [*agent.get("timed_out_attempts", []),
                                               {"latency_s": round(time.monotonic() - started, 3), "error": str(e)}]
            finally:
                agent["latency_s"] = round(time.monotonic() - started, 3)
        agent.update(load_s=reply["load_s"], prompt_tokens=reply["prompt_tokens"],
                     output_tokens=reply["output_tokens"], raw_response=reply["message"])
        return reply, agent, None
    except LLMError as e:
        if e.reply:
            agent.update(raw_response=e.reply.get("message"), prompt_tokens=e.reply.get("prompt_tokens"),
                         output_tokens=e.reply.get("output_tokens"))
        agent["error"] = f"LLM failed: {e}"
    return None, agent, agent["error"]


def _decoded(value):
    """A list or object the model wrote as a JSON string (qwen does this for nested values, as
    for the whole arguments): read it; anything else is returned as it is."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def check_options(proposed, validate: Validator) -> tuple[list[dict], list[dict]]:
    """(valid options in order, dropped options with why). Duplicates and options past the
    third are dropped too."""
    valid, dropped = [], []
    proposed = _decoded(proposed)
    if not isinstance(proposed, list):
        raise BadOutput("options: not a list")
    for item in proposed:
        if not isinstance(item, dict):
            dropped.append({"option": None, "params": None, "reason": None, "errors": ["not an object"]})
            continue
        option, params, reason = item.get("option"), _decoded(item.get("params")), item.get("reason")
        entry = {"option": option, "params": params, "reason": reason}
        if params is None:
            params = {}
        errors = []
        if not isinstance(option, str):
            errors.append("no option name")
        if not isinstance(params, dict):
            errors.append("params: not an object")
        if not isinstance(reason, str) or not reason.strip():
            errors.append("no reason given")
        if not errors:
            normalized, errors = validate(option, params)
            if not errors:
                entry = {"option": option, "params": normalized, "reason": reason.strip()}
                if any(v["option"] == option and v["params"] == normalized for v in valid):
                    errors = ["the same option and parameters as an earlier one"]
                elif len(valid) >= MAX_OPTIONS:
                    errors = [f"more than {MAX_OPTIONS} options"]
        if errors:
            dropped.append(entry | {"errors": errors})
        else:
            valid.append(entry)
    return valid, dropped


def _flags(given: list, analysis: str | None, ranked: list[dict], label: str) -> list[dict]:
    """The analysis may quote the facts and the parameters of the options it proposes; a reason,
    the facts and its own option's parameters."""
    texts = {label: analysis} if analysis else {}
    flags = numbers.check(texts, *given, [o["params"] for o in ranked])
    for i, option in enumerate(ranked, 1):
        flags += numbers.check({f"reason {i} ({option['option']})": option["reason"]}, *given, option["params"])
    return flags


def mode_of(step: str) -> str:
    if step in RECOMMEND_STEPS:
        return "rank"
    if step in EXPLAIN_STEPS:
        return "explain"
    raise ValueError(f"no agent for step {step!r}")


def retry_message(dropped: list[dict]) -> str:
    """The tool's answer when every option was refused: each option and why, then the request
    to submit again (sent once; agents/prompts are unchanged)."""
    lines = ["None of your options can be shown: the catalog check refused every one of them."]
    for i, d in enumerate(dropped, 1):
        lines.append(f"- option {i} ({d.get('option')}): " + "; ".join(d["errors"]))
    lines.append("Call submit_recommendation again with corrected options that fix these problems "
                 "(same rules as before).")
    return "\n".join(lines)


def unreadable_message(mode: str, problem: str) -> str:
    """The answer to an answer that could not be read: what was wrong, and the shape expected (sent once)."""
    if mode == "explain":
        shape = 'with "explanation" as plain text'
    else:
        shape = ('with "analysis" as plain text and "options" as a JSON list (not a string) of 2 to 3 objects, '
                 'each with "option", "params" and "reason", and nothing after the list')
    return (f"Your answer could not be read: {problem}. Call {tool_schema(mode, [])['function']['name']} again "
            f"{shape} (same rules as before).")


def _read(mode: str, reply: dict, names: list[str], validate: Validator) -> tuple[str, list[dict], list[dict]]:
    """(analysis or explanation, valid options, dropped options) of one answer; BadOutput when it
    cannot be read."""
    arguments = _arguments(reply, tool_schema(mode, names)["function"]["name"])
    if mode == "explain":
        return _text(arguments, "explanation"), [], []
    analysis = _text(arguments, "analysis")
    ranked, dropped = check_options(arguments.get("options"), validate)
    return analysis, ranked, dropped


def _assistant(message) -> dict:
    """The model's message as it goes back into the conversation (agents/loop.py does the same)."""
    message = message if isinstance(message, dict) else {}
    return {"role": "assistant", "content": "",
            **{k: message[k] for k in ("content", "tool_calls") if message.get(k)}}


def recommend(step: str, context: dict, llm_factory, validate: Validator, facts: dict | None = None) -> dict:
    """{"recommendation", "agent"} for a step's RECOMMEND stage (module docstring). facts: the
    step's facts, for the consistency flags (agents/consistency.py); the agent may read only the
    summary of them (context)."""
    from agents.consistency import leakage_flags

    mode = mode_of(step)
    system = prompt(step)
    message = user_message(step, context)
    names = [o["name"] for o in context["options"]]
    given = [message]
    messages = [{"role": "system", "content": system["text"]}, {"role": "user", "content": message}]
    reply, agent, error = _ask(llm_factory, mode, messages, names, system)
    recommendation = {"source": "agent", "mode": mode, "analysis": None, "ranked": [], "dropped": [],
                      "number_flags": [], "leakage_flags": [], "fallback_reason": None, "note": None, "retry": None}
    try:
        if error:   # no answer at all (agents off, LLM error, a second timeout): no retry
            raise BadOutput(error)
        try:
            analysis, ranked, dropped = _read(mode, reply, names, validate)
            problem = None
        except BadOutput as e:
            agent["error"] = f"invalid output: {e}"
            problem, analysis, ranked, dropped = str(e), None, [], []
        if problem or (mode == "rank" and not ranked and dropped):   # one retry, with what was wrong
            if problem:
                feedback = unreadable_message(mode, problem)
                reason = f"the first answer could not be read: {problem}"
            else:
                feedback = retry_message(dropped)
                reason = f"the {len(dropped)} proposed options were all dropped"
            recommendation["retry"] = {"reason": reason, "analysis": analysis, "dropped": dropped, "message": feedback}
            first = agent
            # the answer goes back as the tool's result after a tool call, as the person's word after plain text
            called = bool((first["raw_response"] or {}).get("tool_calls"))
            back = ({"role": "tool", "tool_name": tool_schema(mode, names)["function"]["name"], "content": feedback}
                    if called else {"role": "user", "content": feedback})
            messages = messages + [_assistant(first["raw_response"]), back]
            given.append(feedback)
            reply, agent, error = _ask(llm_factory, mode, messages, names, system)
            agent["first_attempt"] = {k: first[k] for k in RETRY_ATTEMPT_FIELDS}
            if error:
                raise BadOutput(f"the retry failed: {error}")
            try:
                analysis, ranked, dropped = _read(mode, reply, names, validate)
            except BadOutput as e:
                agent["error"] = f"invalid output: {e}"
                raise BadOutput(f"the retry failed: {e}") from None
        recommendation.update(analysis=analysis, ranked=ranked, dropped=dropped)
        if mode == "rank" and not ranked:
            after = " after one retry" if recommendation["retry"] else ""
            raise BadOutput(f"no valid option{after}: the {len(dropped)} proposed were all dropped" if dropped
                            else f"no option proposed{after}")
        recommendation["number_flags"] = _flags(given, recommendation["analysis"], recommendation["ranked"],
                                                "explanation" if mode == "explain" else "analysis")
        recommendation["leakage_flags"] = leakage_flags(facts, recommendation["ranked"])
        recommendation["note"] = ("The agent explains; the options are unranked." if mode == "explain" else
                                  "The agent's options, best first; the full catalog stays available.")
    except BadOutput as e:
        reason = str(e)
        recommendation.update(source="fail_safe", analysis=None, ranked=[], number_flags=[], leakage_flags=[],
                              fallback_reason=reason, note=f"No agent recommendation ({reason}). {FAIL_SAFE_NOTE}")
    return {"recommendation": recommendation, "agent": agent}


def chat(step: str, context: dict, question: str, history: list[dict], llm_factory, validate: Validator,
         facts: dict | None = None) -> dict:
    """One chat turn at a pause: the agent answers the person's question and may return a new
    or re-ranked list of options, validated like a recommendation. Nothing is executed.

    An answer written as plain text, without the tool call, is kept as the answer (marked
    answered_in_text, number-checked like any answer) with no options: in the chat the tool only
    carries options, which can come from nowhere else. Turns that got no answer are left out of
    the history sent to the model, or it would answer the earlier question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("a question is required")
    system = prompt(step, extra="chat")
    message = user_message(step, context)
    names = [o["name"] for o in context["options"]]
    messages = [{"role": "system", "content": system["text"]}, {"role": "user", "content": message}]
    for turn in [t for t in history if t.get("answer")][-CHAT_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": turn["question"]})
        answer = turn.get("answer") or "(no answer)"
        if turn.get("options"):
            answer += " Options: " + json.dumps([{k: o[k] for k in ("option", "params")} for o in turn["options"]])
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": question.strip()})
    arguments, agent, error = _call(llm_factory, "chat", messages, names, system)
    text = ((agent or {}).get("raw_response") or {}).get("content")
    in_text = bool(error and error.endswith(PLAIN_TEXT) and isinstance(text, str) and text.strip())
    if in_text:
        arguments, error = {"answer": text.strip()}, None
    turn = {"question": question.strip(), "answer": None, "options": None, "dropped": [], "number_flags": [],
            "leakage_flags": [], "error": error, "agent": agent, "answered_in_text": in_text}
    if error:
        return turn
    try:
        turn["answer"] = _text(arguments, "answer")
        if arguments.get("options"):
            try:
                turn["options"], turn["dropped"] = check_options(arguments["options"], validate)
            except BadOutput as e:  # the answer stands; only its options are unreadable
                turn["dropped"] = [{"option": None, "params": None, "reason": None,
                                    "errors": [f"options unreadable: {e}"], "raw": arguments["options"]}]
        # numbers may come from the facts or from the person's own questions, not from earlier answers
        asked = [question] + [t["question"] for t in history]
        turn["number_flags"] = _flags([message, asked], turn["answer"], turn["options"] or [], "answer")
        from agents.consistency import leakage_flags
        turn["leakage_flags"] = leakage_flags(facts, turn["options"], "chat option")
    except BadOutput as e:
        turn.update(answer=None, options=None, error=f"invalid output: {e}")
    return turn
