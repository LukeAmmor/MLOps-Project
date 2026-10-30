"""Deterministic stand-in for the agents' LLM client (agents/llm.py OllamaChat) in unit
tests: no network, same interface, every request recorded.

    llm = FakeLLM([call("get_data_profile", upload_id="upload-01"), text("done")])
    FakeLLM.factory(llm)        # the make_chat(num_ctx) the agents expect

A reply is an assistant message (call, calls, text), an LLMError to raise, or a callable
policy(messages) -> reply that reads the conversation so far (e.g. the tool results).
Running out of replies is a test error, never a silent default.
"""
import json

from agents.llm import LLMError


def call(name: str, **arguments) -> dict:
    """An assistant message with one tool call, as Ollama returns it."""
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def calls(*pairs: tuple[str, dict]) -> dict:
    """An assistant message with several tool calls at once."""
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in pairs]}


def text(content: str) -> dict:
    return {"role": "assistant", "content": content}


def tool_results(messages: list[dict]) -> dict[str, dict]:
    """The latest result of each tool in the conversation, parsed."""
    return {m["tool_name"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}


class FakeLLM:
    RUNTIME = {"ollama_version": "fake", "model": "fake-llm", "model_digest": "0" * 64, "think": False,
               "options": {"temperature": 0}}

    def __init__(self, replies, prompt_tokens: int = 900, output_tokens: int = 40, runtime_error: str | None = None):
        self.replies = list(replies)
        self.prompt_tokens, self.output_tokens = prompt_tokens, output_tokens
        self.runtime_error = runtime_error
        self.requests: list[dict] = []  # every request: messages (a copy), tools, timeout
        self.num_ctx = None

    @staticmethod
    def factory(llm: "FakeLLM"):
        def make_chat(num_ctx: int) -> "FakeLLM":
            llm.num_ctx = num_ctx
            return llm
        return make_chat

    def runtime(self) -> dict:
        if self.runtime_error:
            raise LLMError(self.runtime_error)
        return dict(self.RUNTIME)

    def __call__(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "timeout": timeout})
        if not self.replies:
            raise AssertionError(f"FakeLLM: no reply left for request {len(self.requests)}")
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, LLMError):
            raise reply
        return {"message": reply, "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "done_reason": "stop"}

    def seen(self) -> str:
        """Everything the model was sent, as one string (visibility tests)."""
        return json.dumps(self.requests, ensure_ascii=False)


def diligent_data_agent(upload_id: str, concern_when=None):
    """A scripted data agent that reads both evidence tools, then decides from the checks:
    stop if one failed, else proceed, or escalate with one concern when
    concern_when(profile) returns a message."""

    def decide(messages):
        results = tool_results(messages)
        if results["get_quality_checks"]["passed"] is False:
            return call("submit_decision", upload_id=upload_id, decision="stop", rationale="A quality check failed.")
        message = concern_when(results["get_data_profile"]["profile"]) if concern_when else None
        if message and "raise_concern" not in results:
            return call("raise_concern", upload_id=upload_id, message=message)
        if message:
            return call("submit_decision", upload_id=upload_id, decision="escalate", rationale="See the concern.")
        return call("submit_decision", upload_id=upload_id, decision="proceed", rationale="Every check passed.")

    return [call("get_data_profile", upload_id=upload_id), call("get_quality_checks", upload_id=upload_id),
            decide, decide, decide]
