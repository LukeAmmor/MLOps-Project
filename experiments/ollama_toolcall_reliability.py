"""Tool-calling reliability of the local LLM through the Ollama chat API.

Sends the same single-turn request N times with temperature 0 and one tool
definition, then classifies each response:

  valid    structured call in message.tool_calls, right tool name, arguments
           match the JSON schema (required keys present, strings, no extras)
  invalid  structured call present but wrong name or arguments
  as_text  no structured call, but the content looks like a printed tool call
           (the failure mode reported for some models in Ollama)
  none     plain answer without any tool call
  error    HTTP error or timeout

"exact" additionally counts valid calls whose argument values are exactly the
ones asked for in the prompt.

Standard library only (runs from the venv or inside any Python container).
Writes a JSON report with every raw response to experiments/results/.

    python experiments/ollama_toolcall_reliability.py --ollama-url http://localhost:11434
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

TOOL = {
    "type": "function",
    "function": {
        "name": "count_missing_values",
        "description": "Count the missing values in one column of a dataset stored in the object store.",
        "parameters": {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Name of the dataset"},
                "column": {"type": "string", "description": "Name of the column to inspect"},
            },
            "required": ["dataset", "column"],
        },
    },
}
PROMPT = "How many missing values are there in the column LIMIT_BAL of the dataset credit-default?"
EXPECTED_ARGS = {"dataset": "credit-default", "column": "LIMIT_BAL"}

# Heuristics for a tool call printed in the text instead of returned as structure.
TEXT_CALL_PATTERNS = [
    re.compile(r"<tool_call>", re.I),
    re.compile(r"count_missing_values\s*\("),
    re.compile(r'"name"\s*:\s*"count_missing_values"'),
]


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def classify(message: dict) -> tuple[str, bool]:
    """Return (category, exact_args) for one assistant message."""
    calls = message.get("tool_calls") or []
    if calls:
        fn = calls[0].get("function", {})
        args = fn.get("arguments")
        schema = TOOL["function"]["parameters"]
        valid = (
            len(calls) == 1
            and fn.get("name") == TOOL["function"]["name"]
            and isinstance(args, dict)
            and set(args) == set(schema["properties"])
            and all(isinstance(args[k], str) and args[k].strip() for k in schema["required"])
        )
        if not valid:
            return "invalid", False
        return "valid", args == EXPECTED_ARGS
    content = message.get("content") or ""
    if any(p.search(content) for p in TEXT_CALL_PATTERNS):
        return "as_text", False
    return "none", False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--think", choices=["default", "on", "off"], default="default",
        help="Ollama 'think' flag; 'default' leaves it unset (model default)",
    )
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    base = args.ollama_url.rstrip("/")
    version = get_json(f"{base}/api/version")["version"]
    model_meta = next((m for m in get_json(f"{base}/api/tags")["models"] if m["name"] == args.model), None)
    if model_meta is None:
        print(f"model {args.model} not found in Ollama at {base}", file=sys.stderr)
        return 2

    options = {"temperature": 0}
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPT}],
        "tools": [TOOL],
        "stream": False,
        "options": options,
    }
    if args.think != "default":
        payload["think"] = args.think == "on"

    runs = []
    for i in range(1, args.runs + 1):
        started = time.perf_counter()
        try:
            resp = post_json(f"{base}/api/chat", payload, args.timeout)
            message = resp.get("message", {})
            category, exact = classify(message)
            run = {
                "run": i,
                "category": category,
                "exact_args": exact,
                "wall_s": round(time.perf_counter() - started, 2),
                "load_s": round(resp.get("load_duration", 0) / 1e9, 2),
                "prompt_tokens": resp.get("prompt_eval_count"),
                "output_tokens": resp.get("eval_count"),
                "done_reason": resp.get("done_reason"),
                "message": message,
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            run = {"run": i, "category": "error", "exact_args": False,
                   "wall_s": round(time.perf_counter() - started, 2), "error": repr(e)}
        runs.append(run)
        print(f"run {i:>2}: {run['category']:<8} exact={run['exact_args']!s:<5} {run['wall_s']:>6.2f}s"
              f"  out_tokens={run.get('output_tokens')}")

    counts = Counter(r["category"] for r in runs)
    walls = sorted(r["wall_s"] for r in runs)
    summary = {
        "valid": counts["valid"],
        "invalid": counts["invalid"],
        "as_text": counts["as_text"],
        "none": counts["none"],
        "error": counts["error"],
        "exact_args": sum(r["exact_args"] for r in runs),
        "runs": len(runs),
        "valid_rate": counts["valid"] / len(runs),
        "wall_s_median": walls[len(walls) // 2],
        "wall_s_max": walls[-1],
    }

    stamp = datetime.now(timezone.utc)
    report = {
        "experiment": "ollama_toolcall_reliability",
        "timestamp_utc": stamp.isoformat(timespec="seconds"),
        "ollama_url": base,
        "ollama_version": version,
        "model": args.model,
        "model_digest": model_meta["digest"],
        "model_details": model_meta.get("details"),
        "options": options,
        "think": args.think,
        "prompt": PROMPT,
        "tool": TOOL,
        "expected_args": EXPECTED_ARGS,
        "summary": summary,
        "runs": runs,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"toolcall_{args.model.replace(':', '_')}_think-{args.think}_{stamp:%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"\nvalid structured tool calls: {summary['valid']}/{summary['runs']} "
          f"(exact args {summary['exact_args']}, invalid {summary['invalid']}, as text {summary['as_text']}, "
          f"none {summary['none']}, errors {summary['error']}); median {summary['wall_s_median']}s")
    print(f"report: {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
