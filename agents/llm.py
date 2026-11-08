"""The agents' LLM client: Ollama's chat API over plain HTTP (standard library), the same
requests and settings Block E evaluated (experiments/toolcall_eval.md): thinking off,
greedy, fixed seed, explicit context size (LLM below).

Runs inside the step containers, which reach Ollama at OLLAMA_URL
(http://host.docker.internal:11434, infra/docker-compose.yml):

    chat = OllamaChat.from_env(num_ctx=8192)
    chat.runtime()                               # Ollama version and model digest, for the record
    reply = chat(messages, tools, timeout=60)
    # {"message", "prompt_tokens", "output_tokens", "done_reason", "load_s"}

Every failure raises LLMError, which the agent loop turns into a stop (fail closed): an HTTP
error or timeout, an unknown model, a reply cut at num_predict, or a conversation too long
for num_ctx (Ollama would silently drop its beginning).
"""
import json
import os
import urllib.error
import urllib.request

# Block E recommendation, accepted by the owner (2026-10-26): thinking off, greedy decoding.
# The seed is fixed (it only matters if sampling ever changes); num_predict caps a runaway
# reply, and a reply cut there fails the agent. The context size is set per agent (num_ctx).
# (Moved from agents/definitions.py, deleted with the v1 agents in Phase 6 Block 1.)
LLM = {"model": "qwen3.5:9b", "think": False, "options": {"temperature": 0, "seed": 2026, "num_predict": 1024}}

# Conservative token estimate for the context check, before the request: English text and
# JSON run at about 3.5 to 4 characters per token for this tokenizer.
CHARS_PER_TOKEN = 3

# How long Ollama keeps the model in memory after a call (its default is 5 minutes). A run pauses
# for a person between agent calls; this keeps the model loaded through ordinary pauses, so a
# call does not start with a load. It changes when the memory is freed, not what the model answers.
KEEP_ALIVE = "30m"
INFO_TIMEOUT_S = 30.0   # /api/version and /api/tags, which can wait behind a call in progress


class LLMError(RuntimeError):
    """The LLM call failed or cannot be trusted; `reply` holds the token counts if Ollama answered;
    `timed_out` says Ollama did not answer in time (the one failure worth trying again)."""

    def __init__(self, message: str, reply: dict | None = None, timed_out: bool = False):
        super().__init__(message)
        self.reply = reply
        self.timed_out = timed_out


def _is_timeout(error: Exception) -> bool:
    return isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)


class OllamaChat:
    def __init__(self, url: str, *, num_ctx: int, num_predict: int | None = None, settings: dict = LLM,
                 opener=urllib.request.urlopen):
        """num_predict: a larger reply cap for one kind of call (the chat, Block L review); it
        does not reload the model (only num_ctx does)."""
        self.url = url.rstrip("/")
        self.model = settings["model"]
        self.think = settings["think"]
        self.num_ctx = num_ctx
        self.options = dict(settings["options"]) | {"num_ctx": num_ctx}
        if num_predict is not None:
            self.options["num_predict"] = num_predict
        self._open = opener

    @classmethod
    def from_env(cls, *, num_ctx: int, num_predict: int | None = None, environ=os.environ) -> "OllamaChat":
        url = environ.get("OLLAMA_URL")
        if not url:
            raise LLMError("OLLAMA_URL is not set in this container")
        configured = environ.get("OLLAMA_MODEL")
        if configured and configured != LLM["model"]:
            raise LLMError(f"OLLAMA_MODEL is {configured!r}, the agents are defined for {LLM['model']!r}")
        return cls(url, num_ctx=num_ctx, num_predict=num_predict)

    def _request(self, path: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self._open(request, timeout=timeout) as response:
                return json.load(response)
        except (OSError, ValueError) as e:  # URLError, HTTPError, timeouts, refused connections, bad JSON
            raise LLMError(f"Ollama {path}: {type(e).__name__}: {e}", timed_out=_is_timeout(e)) from None

    def runtime(self) -> dict:
        """What will answer: Ollama's version and the model's digest. Refuses a missing model."""
        version = self._request("/api/version", timeout=INFO_TIMEOUT_S).get("version")
        models = {m.get("name"): m for m in self._request("/api/tags", timeout=INFO_TIMEOUT_S).get("models", [])}
        if self.model not in models:
            raise LLMError(f"model {self.model} is not available in Ollama at {self.url}")
        return {"ollama_version": version, "model": self.model, "model_digest": models[self.model].get("digest"),
                "think": self.think, "options": self.options}

    def __call__(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        estimate = (len(json.dumps(messages)) + len(json.dumps(tools))) // CHARS_PER_TOKEN
        if estimate > self.num_ctx - self.options["num_predict"]:
            raise LLMError(f"conversation too long for the context window: about {estimate} tokens, "
                           f"num_ctx {self.num_ctx} with {self.options['num_predict']} kept for the reply")
        payload = {"model": self.model, "messages": messages, "tools": tools, "stream": False, "think": self.think,
                   "keep_alive": KEEP_ALIVE, "options": self.options}
        response = self._request("/api/chat", payload, timeout)
        reply = {"message": response.get("message") or {}, "prompt_tokens": int(response.get("prompt_eval_count") or 0),
                 "output_tokens": int(response.get("eval_count") or 0), "done_reason": response.get("done_reason"),
                 "load_s": round((response.get("load_duration") or 0) / 1e9, 3)}  # loading the model, if it was not
        if reply["done_reason"] == "length":
            raise LLMError(f"reply cut at num_predict ({self.options['num_predict']} tokens)", reply)
        if reply["prompt_tokens"] + reply["output_tokens"] >= self.num_ctx:
            raise LLMError(f"context window full ({reply['prompt_tokens']} + {reply['output_tokens']} tokens, "
                           f"num_ctx {self.num_ctx})", reply)
        return reply
