"""Unit tests (no network) for the Ollama client (agents/llm.py), with a fake HTTP opener: the
fixed settings, the runtime check, transport errors and timeouts, load time, cut replies and the
context limit. (The Phase 4 agent loop and its tests were deleted on 2026-11-12, unused by the
step agents; git history keeps them: agents/graph.py at tag classic-final, then agents/loop.py.)"""
import io
import json
import urllib.error

import pytest

from agents.llm import LLMError, OllamaChat


def call(name: str, **arguments) -> dict:
    """An assistant message with one tool call, as Ollama returns it."""
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def text(content: str) -> dict:
    return {"role": "assistant", "content": content}

class FakeOllama:
    """Fake urlopen: answers /api/version, /api/tags and /api/chat, records the requests."""

    def __init__(self, chat_response=None, error=None, models=("qwen3.5:9b",)):
        self.chat_response = chat_response or {"message": call("lookup", item_id="item-1"), "prompt_eval_count": 1000,
                                               "eval_count": 30, "done_reason": "stop", "load_duration": 0}
        self.error, self.models, self.requests = error, models, []

    def __call__(self, request, timeout):
        self.requests.append({"url": request.full_url, "body": json.loads(request.data) if request.data else None,
                              "timeout": timeout})
        if self.error:
            raise self.error
        path = request.full_url.split("11434", 1)[1]
        body = {"/api/version": {"version": "0.40.13"},
                "/api/tags": {"models": [{"name": m, "digest": "56671c2ab938" + "0" * 52} for m in self.models]},
                "/api/chat": self.chat_response}[path]
        return io.BytesIO(json.dumps(body).encode())


def client(opener, num_ctx=8192):
    return OllamaChat("http://host.docker.internal:11434", num_ctx=num_ctx, opener=opener)


def test_chat_sends_the_block_e_setting():
    ollama = FakeOllama()
    reply = client(ollama)([{"role": "user", "content": "hi"}], [], timeout=30)
    assert reply == {"message": call("lookup", item_id="item-1"), "prompt_tokens": 1000, "output_tokens": 30,
                     "done_reason": "stop", "load_s": 0.0}
    sent = ollama.requests[0]
    assert sent["url"].endswith("/api/chat") and sent["timeout"] == 30
    assert sent["body"]["model"] == "qwen3.5:9b" and sent["body"]["think"] is False and sent["body"]["stream"] is False
    assert sent["body"]["options"] == {"temperature": 0, "seed": 2026, "num_predict": 1024, "num_ctx": 8192}
    assert sent["body"]["keep_alive"] == "30m"   # stays loaded through a person's pause; not an option of the model


def test_runtime_names_the_model_digest_and_refuses_a_missing_model():
    runtime = client(FakeOllama()).runtime()
    assert runtime["ollama_version"] == "0.40.13" and runtime["model_digest"].startswith("56671c2ab938")
    with pytest.raises(LLMError, match="not available"):
        client(FakeOllama(models=("other:1b",))).runtime()


@pytest.mark.parametrize("error", [urllib.error.URLError("connection refused"), TimeoutError("timed out"),
                                   ConnectionResetError("reset")])
def test_transport_errors_become_llm_errors(error):
    with pytest.raises(LLMError, match="Ollama /api/chat"):
        client(FakeOllama(error=error))([{"role": "user", "content": "hi"}], [], timeout=5)


@pytest.mark.parametrize("error, timed_out", [
    (TimeoutError("timed out"), True), (urllib.error.URLError(TimeoutError("timed out")), True),
    (urllib.error.URLError("connection refused"), False), (ConnectionResetError("reset"), False)])
def test_only_a_timeout_is_marked_as_one(error, timed_out):
    with pytest.raises(LLMError) as caught:
        client(FakeOllama(error=error))([{"role": "user", "content": "hi"}], [], timeout=5)
    assert caught.value.timed_out is timed_out


def test_the_runtime_check_has_its_own_longer_limit():
    ollama = FakeOllama()
    client(ollama).runtime()
    assert [r["timeout"] for r in ollama.requests] == [30.0, 30.0]


def test_model_load_time_is_reported_apart():
    ollama = FakeOllama({"message": text("x"), "prompt_eval_count": 10, "eval_count": 2, "done_reason": "stop",
                         "load_duration": 41_500_000_000})
    assert client(ollama)([{"role": "user", "content": "hi"}], [], timeout=5)["load_s"] == 41.5


def test_a_cut_reply_or_a_full_context_is_an_error():
    cut = FakeOllama({"message": text("partial"), "prompt_eval_count": 500, "eval_count": 1024,
                      "done_reason": "length"})
    with pytest.raises(LLMError, match="cut at num_predict") as exc:
        client(cut)([{"role": "user", "content": "hi"}], [], timeout=5)
    assert exc.value.reply["output_tokens"] == 1024
    full = FakeOllama({"message": text("x"), "prompt_eval_count": 8100, "eval_count": 100, "done_reason": "stop"})
    with pytest.raises(LLMError, match="context window full"):
        client(full)([{"role": "user", "content": "hi"}], [], timeout=5)


def test_a_conversation_too_long_for_the_context_is_refused_before_sending():
    ollama = FakeOllama()
    with pytest.raises(LLMError, match="too long for the context window"):
        client(ollama, num_ctx=2048)([{"role": "user", "content": "x" * 4000}], [], timeout=5)
    assert ollama.requests == []


def test_a_call_may_raise_the_reply_cap_without_changing_the_context():
    chat = OllamaChat("http://ollama", num_ctx=8192, num_predict=2048)
    assert chat.options["num_predict"] == 2048 and chat.options["num_ctx"] == 8192
    assert OllamaChat("http://ollama", num_ctx=8192).options["num_predict"] == 1024
    assert OllamaChat.from_env(num_ctx=8192, num_predict=2048, environ={"OLLAMA_URL": "http://o"}).options[
        "num_predict"] == 2048


def test_from_env_needs_the_url_and_the_defined_model():
    with pytest.raises(LLMError, match="OLLAMA_URL"):
        OllamaChat.from_env(num_ctx=8192, environ={})
    with pytest.raises(LLMError, match="defined for 'qwen3.5:9b'"):
        OllamaChat.from_env(num_ctx=8192, environ={"OLLAMA_URL": "http://x:11434", "OLLAMA_MODEL": "llama3:8b"})
    chat = OllamaChat.from_env(num_ctx=4096, environ={"OLLAMA_URL": "http://x:11434/", "OLLAMA_MODEL": "qwen3.5:9b"})
    assert chat.url == "http://x:11434" and chat.options["num_ctx"] == 4096

