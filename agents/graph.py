"""The agent loop, a LangGraph graph shared by every agent:

    START -> model -> (one tool call) -> act -> model -> ... -> act (terminal tool) -> END

`model` sends the conversation to the LLM; `act` runs the one tool it called and feeds the
result back. The review ends when a terminal tool (the agent's decision) succeeds. It fails
closed, with the reason recorded, on (Block E rules):

  - a plain answer where a tool call was expected (a "stall"), or several calls at once;
  - the LLM call limit or the time limit (Limits), or any LLMError (agents/llm.py);
  - LangGraph's recursion limit, a backstop above the call limit.

A tool that refuses a call (unknown tool, arguments outside the schema, an unknown ID, a
decision before the evidence was read) raises ToolError: the message goes back to the
model, which may correct itself within the limits. A tool that crashes is a bug, not an
agent failure: the exception propagates and the stage fails.

    review = run_agent(system_prompt=..., task=..., tools=[Tool(...)], chat=chat, limits=Limits(...))
    review["status"]    # "decided" or "failed"
"""
import json
import time
from dataclasses import dataclass
from typing import Callable, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from agents.llm import LLMError
from tools.run_record import ZERO_LLM, utc_now


class ToolError(Exception):
    """A tool refuses a call; the message is returned to the model as the tool result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    required: list
    run: Callable[[dict], dict]
    terminal: bool = False

    @classmethod
    def bind(cls, definition: dict, run: Callable[[dict], dict]) -> "Tool":
        """A tool as agents/definitions.py defines it, running `run`."""
        return cls(definition["name"], definition["description"], definition["properties"],
                   list(definition["required"]), run, definition["terminal"])

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": {
            "type": "object", "properties": self.properties, "required": self.required}}}

    def check(self, arguments) -> dict:
        """Arguments exactly as the schema says: required keys, no others, non-empty strings, enums."""
        if not isinstance(arguments, dict):
            raise ToolError(f"{self.name}: arguments must be an object")
        missing = [k for k in self.required if k not in arguments]
        unknown = [k for k in arguments if k not in self.properties]
        if missing or unknown:
            raise ToolError(f"{self.name}: missing arguments {missing}, unknown arguments {unknown}")
        for key, value in arguments.items():
            if not isinstance(value, str) or not value.strip():
                raise ToolError(f"{self.name}: {key} must be a non-empty string")
            allowed = self.properties[key].get("enum")
            if allowed and value not in allowed:
                raise ToolError(f"{self.name}: {key} must be one of {allowed}, got {value!r}")
        return {k: v.strip() for k, v in arguments.items()}


@dataclass(frozen=True)
class Limits:
    max_llm_calls: int
    timeout_s: float
    call_timeout_s: float


class State(TypedDict):
    messages: list
    llm_calls: list
    tool_calls: list
    outcome: dict | None


def _assistant(message: dict) -> dict:
    """The model's message as it goes back into the conversation (as in Block E)."""
    kept = {k: message[k] for k in ("content", "thinking", "tool_calls") if message.get(k)}
    return {"role": "assistant", "content": "", **kept}


def _failed(reason: str) -> dict:
    return {"status": "failed", "error": reason}


def usage(llm_calls: list[dict]) -> dict:
    """The run record's per-stage LLM fields (tools/run_record.py ZERO_LLM)."""
    if not llm_calls:
        return dict(ZERO_LLM)
    return {"calls": len(llm_calls), "input_tokens": sum(c["prompt_tokens"] for c in llm_calls),
            "output_tokens": sum(c["output_tokens"] for c in llm_calls),
            "latency_s": round(sum(c["latency_s"] for c in llm_calls), 3)}


def not_started(reason: str) -> dict:
    """The review of an agent that could not start (e.g. the LLM is unreachable)."""
    return {"status": "failed", "error": reason, "decision": None, "tool_calls": [], "llm_calls": [],
            "usage": usage([]), "transcript": []}


def run_agent(*, system_prompt: str, task: str, tools: list[Tool], chat, limits: Limits,
              clock=time.monotonic) -> dict:
    """Run one review. `chat(messages, tools, timeout)` is agents.llm.OllamaChat or a test fake."""
    by_name = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    deadline = clock() + limits.timeout_s

    def model(state: State) -> dict:
        n = len(state["llm_calls"])
        if n >= limits.max_llm_calls:
            return {"outcome": _failed(f"no decision after {n} LLM calls (limit {limits.max_llm_calls})")}
        remaining = deadline - clock()
        if remaining <= 0:
            return {"outcome": _failed(f"no decision within {limits.timeout_s:g} s (time limit)")}
        started = clock()
        try:
            reply, error = chat(state["messages"], schemas, timeout=min(remaining, limits.call_timeout_s)), None
        except LLMError as e:
            reply, error = e.reply, str(e)
        call = {"at": utc_now(), "latency_s": round(clock() - started, 3),
                "prompt_tokens": (reply or {}).get("prompt_tokens", 0),
                "output_tokens": (reply or {}).get("output_tokens", 0),
                "done_reason": (reply or {}).get("done_reason"), "error": error}
        update = {"llm_calls": state["llm_calls"] + [call]}
        if error:
            return update | {"outcome": _failed(f"LLM call failed: {error}")}
        message = reply["message"]
        update["messages"] = state["messages"] + [_assistant(message)]
        calls = message.get("tool_calls") or []
        if not calls:
            update["outcome"] = _failed("plain answer where a tool call was expected: "
                                        + json.dumps((message.get("content") or "")[:300]))
        elif len(calls) > 1:
            update["outcome"] = _failed(f"{len(calls)} tool calls in one message (one at a time)")
        return update

    def act(state: State) -> dict:
        function = state["messages"][-1]["tool_calls"][0].get("function") or {}
        name, raw = function.get("name"), function.get("arguments")
        tool = by_name.get(name)
        try:
            if tool is None:
                raise ToolError(f"unknown tool {name!r}; the tools are {sorted(by_name)}")
            arguments = tool.check(raw)
            result, error = tool.run(arguments), None
        except ToolError as e:
            arguments, result, error = None, {"error": str(e)}, str(e)
        entry = {"at": utc_now(), "tool": name, "arguments": raw, "ok": error is None, "error": error}
        update = {"tool_calls": state["tool_calls"] + [entry],
                  "messages": state["messages"] + [{"role": "tool", "tool_name": str(name),
                                                    "content": json.dumps(result, ensure_ascii=False)}]}
        if error is None and tool.terminal:
            update["outcome"] = {"status": "decided", "error": None, "decision": {"tool": name, **arguments}}
        return update

    graph = StateGraph(State)
    graph.add_node("model", model)
    graph.add_node("act", act)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: END if s["outcome"] else "act", ["act", END])
    graph.add_conditional_edges("act", lambda s: END if s["outcome"] else "model", ["model", END])
    app = graph.compile()

    state: State = {"messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}],
                    "llm_calls": [], "tool_calls": [], "outcome": None}
    try:
        state = app.invoke(state, {"recursion_limit": 2 * limits.max_llm_calls + 2})
        outcome = state["outcome"]
    except GraphRecursionError:
        outcome = _failed("LangGraph recursion limit reached")
    return {
        "status": outcome["status"],
        "error": outcome["error"],
        "decision": outcome.get("decision"),
        "tool_calls": state["tool_calls"],
        "llm_calls": state["llm_calls"],
        "usage": usage(state["llm_calls"]),
        "transcript": state["messages"][1:],  # the system prompt is in the repository, hashed in the record
    }
