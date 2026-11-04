"""Unit tests (no network) for the agent framework: the LangGraph loop and its fail-closed
guards (agents/graph.py), the Ollama client (agents/llm.py, with a fake HTTP opener) and
the agent definitions (agents/definitions.py)."""
import io
import json
import urllib.error

import pytest

from agents import definitions
from agents.graph import Limits, Tool, ToolError, run_agent
from agents.llm import LLMError, OllamaChat
from tests.fake_llm import FakeLLM, call, calls, text

LIMITS = Limits(max_llm_calls=5, max_calls_per_message=3, timeout_s=60, call_timeout_s=20)


def lookup_tools(log=None):
    """A read tool that validates its ID, and a terminal decision tool."""

    def lookup(arguments):
        if arguments["item_id"] != "item-1":
            raise ToolError(f"unknown item id {arguments['item_id']!r}")
        (log if log is not None else []).append(arguments)
        return {"item_id": "item-1", "value": 42}

    def crash(arguments):
        raise RuntimeError("bug in a tool")

    item = {"type": "string"}
    return [
        Tool("lookup", "Look an item up.", {"item_id": item}, ["item_id"], lookup),
        Tool("crash", "A broken tool.", {"item_id": item}, ["item_id"], crash),
        Tool("decide", "Decide.", {"choice": {"type": "string", "enum": ["yes", "no"]}, "why": item},
             ["choice", "why"], lambda a: {"recorded": True}, terminal=True),
    ]


def agent(replies, limits=LIMITS, clock=None, **fake):
    llm = FakeLLM(replies, **fake)
    kwargs = {"clock": clock} if clock else {}
    review = run_agent(system_prompt="You are a test agent.", task="Decide on item-1.", tools=lookup_tools(),
                       chat=llm, limits=limits, **kwargs)
    return review, llm


# --- the loop ---------------------------------------------------------------------------------

def test_a_review_reads_then_decides():
    review, llm = agent([call("lookup", item_id="item-1"), call("decide", choice="yes", why="value is 42")])
    assert review["status"] == "decided" and review["error"] is None
    assert review["decision"] == {"tool": "decide", "choice": "yes", "why": "value is 42"}
    assert [c["tool"] for c in review["tool_calls"]] == ["lookup", "decide"]
    assert review["usage"] == {"calls": 2, "input_tokens": 1800, "output_tokens": 80,
                               "latency_s": review["usage"]["latency_s"]}
    # The second request carries the tool result; the transcript leaves out the system prompt.
    assert json.loads(llm.requests[1]["messages"][-1]["content"]) == {"item_id": "item-1", "value": 42}
    assert review["transcript"][0] == {"role": "user", "content": "Decide on item-1."}
    assert [m["role"] for m in review["transcript"]] == ["user", "assistant", "tool", "assistant", "tool"]
    assert llm.requests[0]["tools"][0]["function"]["name"] == "lookup"


def test_a_plain_answer_where_a_call_was_expected_fails_closed():
    review, _ = agent([call("lookup", item_id="item-1"), text("Now I will decide yes.")])
    assert review["status"] == "failed" and review["decision"] is None
    assert review["error"].startswith("plain answer where a tool call was expected")
    assert "Now I will decide yes." in review["error"]


def test_several_calls_in_one_message_run_in_order():
    review, llm = agent([calls(("lookup", {"item_id": "item-1"}), ("lookup", {"item_id": "item-9"})),
                         call("decide", choice="yes", why="read both")])
    assert review["status"] == "decided"
    assert [(c["tool"], c["ok"]) for c in review["tool_calls"]] == [("lookup", True), ("lookup", False),
                                                                     ("decide", True)]
    answers = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert [json.loads(m["content"]).get("value") for m in answers] == [42, None]  # one answer per call, in order


def test_a_decision_sent_with_other_calls_is_refused():
    review, _ = agent([calls(("lookup", {"item_id": "item-1"}), ("decide", {"choice": "yes", "why": "x"})),
                       call("decide", choice="yes", why="value is 42")])
    assert review["status"] == "decided" and review["decision"]["why"] == "value is 42"
    refused = review["tool_calls"][1]
    assert refused["tool"] == "decide" and "must be called on its own" in refused["error"]


def test_too_many_calls_in_one_message_fail_closed():
    review, _ = agent([calls(*[("lookup", {"item_id": "item-1"})] * 4)])
    assert review["status"] == "failed" and review["error"] == "4 tool calls in one message (limit 3)"
    assert review["tool_calls"] == []  # nothing was executed


def test_the_call_limit_stops_a_loop():
    review, llm = agent([call("lookup", item_id="item-1")] * 10)
    assert review["status"] == "failed" and review["error"] == "no decision after 5 LLM calls (limit 5)"
    assert len(llm.requests) == 5 and review["usage"]["calls"] == 5


def test_the_time_limit_stops_a_slow_agent():
    now = [0.0]

    def slow_lookup(messages):
        now[0] += 40  # each LLM call takes 40 s of the 60 s budget
        return call("lookup", item_id="item-1")

    review, llm = agent([slow_lookup, slow_lookup, slow_lookup], clock=lambda: now[0])
    assert review["status"] == "failed" and review["error"] == "no decision within 60 s (time limit)"
    assert len(llm.requests) == 2
    assert llm.requests[0]["timeout"] == 20 and llm.requests[1]["timeout"] == 20  # min(remaining, per call)


def test_an_llm_error_fails_closed_and_is_counted():
    review, _ = agent([call("lookup", item_id="item-1"), LLMError("Ollama /api/chat: TimeoutError: timed out")])
    assert review["status"] == "failed" and review["error"].startswith("LLM call failed: Ollama /api/chat")
    assert review["usage"]["calls"] == 2 and review["llm_calls"][-1]["error"]


@pytest.mark.parametrize("bad, expected", [
    (call("lookup", item_id="item-9"), "unknown item id 'item-9'"),
    (call("search", query="x"), "unknown tool 'search'"),
    (call("lookup"), "missing arguments ['item_id']"),
    (call("lookup", item_id="item-1", extra="x"), "unknown arguments ['extra']"),
    (call("lookup", item_id=7), "item_id must be a non-empty string"),
    (call("decide", choice="maybe", why="x"), "choice must be one of ['yes', 'no']"),
])
def test_a_refused_call_goes_back_to_the_model(bad, expected):
    review, llm = agent([bad, call("lookup", item_id="item-1"), call("decide", choice="no", why="checked")])
    assert review["status"] == "decided"
    first = review["tool_calls"][0]
    assert not first["ok"] and expected in first["error"]
    assert expected in json.loads(llm.requests[1]["messages"][-1]["content"])["error"]


def test_a_crashing_tool_is_a_bug_not_an_agent_failure():
    with pytest.raises(RuntimeError, match="bug in a tool"):
        agent([call("crash", item_id="item-1")])


# --- the Ollama client ---------------------------------------------------------------------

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


def test_from_env_needs_the_url_and_the_defined_model():
    with pytest.raises(LLMError, match="OLLAMA_URL"):
        OllamaChat.from_env(num_ctx=8192, environ={})
    with pytest.raises(LLMError, match="defined for 'qwen3.5:9b'"):
        OllamaChat.from_env(num_ctx=8192, environ={"OLLAMA_URL": "http://x:11434", "OLLAMA_MODEL": "llama3:8b"})
    chat = OllamaChat.from_env(num_ctx=4096, environ={"OLLAMA_URL": "http://x:11434/", "OLLAMA_MODEL": "qwen3.5:9b"})
    assert chat.url == "http://x:11434" and chat.options["num_ctx"] == 4096


# --- definitions ------------------------------------------------------------------------------

def test_definitions_are_complete_and_hashed():
    for name, spec in definitions.AGENTS.items():
        assert definitions.system_prompt(name).strip()
        assert sum(t["terminal"] for t in spec["tools"]) == 1, f"{name}: exactly one decision tool"
        for tool in spec["tools"]:
            assert set(tool["required"]) <= set(tool["properties"])
            assert all(p["type"] == "string" for p in tool["properties"].values())
        hashes = definitions.hashes(name)
        assert len(hashes["prompt_sha256"]) == 64 and len(hashes["definition_sha256"]) == 64
        assert hashes["prompt"] == f"agents/prompts/{spec['prompt']}"
        assert f".v{spec['version']}." in spec["prompt"], "the prompt file carries the version"


def test_the_definition_hash_changes_with_anything_the_agent_is_given(monkeypatch):
    before = definitions.hashes("data")["definition_sha256"]
    monkeypatch.setitem(definitions.AGENTS["data"], "task", "Another task: {upload_id}.")
    assert definitions.hashes("data")["definition_sha256"] != before
    monkeypatch.undo()
    monkeypatch.setitem(definitions.LLM["options"], "temperature", 0.7)
    assert definitions.hashes("data")["definition_sha256"] != before


# Frozen for Phase 5 (owner's instruction, 2026-11-04; git tag agents-frozen-v1): the agents that ran in
# Blocks I to K. A later version gets a new prompt file and version number, its own entry here and a logged
# reason in experiments/agentic.md; these entries are never edited.
FROZEN = {
    ("data", 1): ("1edd2352be1901289356f6fcd5d27a00276d9e8b3de10c12482fb10a4bcc0b65",
                  "771aed59d574d428bf35b4d3098fda4b06c69594860e47cfc2dc98163b7ae908"),
    ("training", 1): ("c82b0106f9dcd3eb5fbee904f66994c1aeec61e4ee3795a5d6392643a422018d",
                      "8d02763d9ec3d5d6714e958bf9f28365ef367090861a34cfb9b034057166b053"),
    ("qa", 1): ("51744fd8fde83b84c7c615626dcea0997214cf7aeccd098303c20d8cf5ed9752",
                "bad99cc61a99a4e30764b9a14bd6a46332157f6ca8c959ccb9398853fe663a71"),
    ("release", 1): ("ff170d8f1606de182914bd12a2325e2e1d58b70a59dabdc21c39c14a8b9439a6",
                     "4a9a770dea123b44e7757df5c85d56edf9827314ca02c85e0b2b0c261cf9ecf0"),
}


@pytest.mark.parametrize("name", sorted(definitions.AGENTS))
def test_agent_definitions_are_frozen(name):
    hashes = definitions.hashes(name)
    key = (name, hashes["version"])
    assert key in FROZEN, f"{name} v{hashes['version']} is not recorded as frozen"
    assert (hashes["prompt_sha256"], hashes["definition_sha256"]) == FROZEN[key], \
        f"{name} v{hashes['version']} changed after the freeze: give it a new version instead"


def test_decision_layer_record():
    layer = definitions.decision_layer()
    assert layer["kind"] == "llm_agents" and layer["module"] == "pipeline_agentic/layer.py"
    assert layer["llm"]["model"] == "qwen3.5:9b" and layer["llm"]["think"] is False
    assert layer["agents"]["data"] == definitions.hashes("data")
