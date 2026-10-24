"""Extended tool-calling evaluation of the local LLM through the Ollama chat API (Phase 2 Block E).

Five agent-like tools, single-turn and multi-turn cases with tool results fed back, three
phrasings per single-turn intent and two per conversation (experiments/toolcall_cases.py),
thinking on and off, two sampling settings, several runs each. Every request is scored:

  category      valid    structured call(s), each naming a known tool with arguments that
                         satisfy its schema (required keys, strings, enum values, no extras)
                invalid  structured call(s), at least one breaking its tool's schema
                as_text  no structured call, but the content looks like a printed tool call
                none     plain answer
                error    HTTP error or timeout
  correct_tool  exactly one call, naming the expected tool
  correct_args  correct tool, valid, and every expected argument exact (free text: non-empty)
  correct       correct_args where a call is expected; a plain answer (none) where none is
  truncated     generation hit num_predict (done_reason "length")

Failure types and grounding (summary only, defined after seeing the first failures; they
explain the metrics above without changing them): each wrong step is typed by consequence
(an extra read before acting is harmless, a stall or a wrong action is not), and every call
is checked for IDs that appear nowhere in the conversation so far (an agent acting on a run
that does not exist).

Multi-turn: after each step the expected tool result is fed back. If the model's call was
right, its own message stays in the history; if not, the reference call replaces it
(forced = true), so every later step is still scored with a correct history.

Sampling: greedy (temperature 0, as in the Block C baseline) and model_default (the model's
own Ollama parameters, which Qwen recommends for thinking mode; greedy decoding is said to
cause repetition). A fixed seed per run makes model_default runs repeatable.

Standard library only. Run it where Ollama is reachable (a container, see CLAUDE.md); it
writes JSON lines to stdout (a meta line, one line per request with the raw message, an end
line) and progress to stderr, so the container needs no writable mount and no credentials:

    mkdir -p experiments/results/block_e
    docker run --rm -v "$PWD/experiments":/app/experiments:ro mlops-pipeline:local \\
        python -m experiments.toolcall_eval run --runs 3 --git-commit "$(git rev-parse HEAD)" \\
        > experiments/results/block_e/toolcall_eval_$(date -u +%Y%m%dT%H%M%SZ).jsonl

Then, on the host: per-request CSV next to the JSON lines, and the summary tables:

    python3 -m experiments.toolcall_eval summarize experiments/results/block_e/toolcall_eval_<stamp>.jsonl
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:  # python -m experiments.toolcall_eval (repository root or /app)
    from experiments import toolcall_cases as tc
except ImportError:  # python experiments/toolcall_eval.py
    import toolcall_cases as tc

DEFAULT_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
THINK_MODES = {"off": False, "on": True}
SAMPLING = {"greedy": {"temperature": 0}, "model_default": {}}
# num_ctx fixed so context never depends on Ollama's default; num_predict caps a runaway
# generation (it is then recorded as truncated, not waited out).
BASE_OPTIONS = {"num_ctx": 8192, "num_predict": 4096}
REFERENCE_TEXT = "Reference call inserted by the evaluation."
ACTION_TOOLS = {"raise_concern", "request_approval"}  # the others only read
ID_ARGUMENTS = {"upload_id", "run_id", "candidate_run_id", "reference"}
FAILURE_TYPES = {
    "read_first": "a read-only tool instead of the expected call (e.g. more evidence before acting)",
    "stall": "plain answer where a call was needed (often announcing the call without making it)",
    "as_text": "call printed in the content instead of made",
    "wrong_args": "right tool, wrong argument value",
    "wrong_action": "the other action tool (concern instead of approval, or the reverse)",
    "wrong_tool": "another tool where an action or a different read was expected",
    "call_when_done": "a call where a plain answer was expected",
    "invalid": "call breaking its tool's schema",
    "multiple": "more than one call at once",
    "error": "HTTP error or timeout",
}

TOOL_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in tc.TOOLS}
TEXT_CALL_PATTERNS = [re.compile(r"<tool_call>", re.I), re.compile(r'"arguments"\s*:')] + [
    p for name in tc.TOOL_NAMES
    for p in (re.compile(rf"\b{name}\s*\("), re.compile(rf'"name"\s*:\s*"{name}"'))]
CSV_FIELDS = ["run", "think", "sampling", "case_id", "kind", "intent", "phrasing", "step", "expected_tool",
              "category", "n_calls", "called_tool", "correct_tool", "correct_args", "correct", "failure_type",
              "ungrounded_ids", "forced",
              "truncated", "done_reason", "wall_s", "load_s", "prompt_tokens", "output_tokens",
              "thinking_chars", "content_chars", "arguments", "error"]


# --- scoring ---------------------------------------------------------------------------------

def schema_valid(name: str, arguments) -> bool:
    schema = TOOL_SCHEMAS.get(name)
    if schema is None or not isinstance(arguments, dict):
        return False
    props = schema["properties"]
    if not set(schema["required"]) <= set(arguments) <= set(props):
        return False
    for key, value in arguments.items():
        if not isinstance(value, str) or not value.strip():
            return False
        if "enum" in props[key] and value not in props[key]["enum"]:
            return False
    return True


def args_match(expected: dict, actual: dict) -> bool:
    if set(expected) != set(actual):
        return False
    return all(isinstance(actual[k], str) and actual[k].strip() if v is tc.ANY_TEXT else actual[k] == v
               for k, v in expected.items())


def score(message: dict, expected: dict | None) -> dict:
    """Score one assistant message against the expected call (None: a plain answer is expected)."""
    calls = [c.get("function", {}) for c in message.get("tool_calls") or []]
    if calls:
        valid = all(schema_valid(c.get("name"), c.get("arguments")) for c in calls)
        category = "valid" if valid else "invalid"
    else:
        content = message.get("content") or ""
        category = "as_text" if any(p.search(content) for p in TEXT_CALL_PATTERNS) else "none"
    first = calls[0] if calls else {}
    correct_tool = expected is not None and len(calls) == 1 and first.get("name") == expected["name"]
    correct_args = (correct_tool and category == "valid"
                    and args_match(expected["arguments"], first.get("arguments")))
    return {"category": category, "n_calls": len(calls), "called_tool": first.get("name", ""),
            "arguments": first.get("arguments"), "correct_tool": correct_tool, "correct_args": correct_args,
            "correct": correct_args if expected is not None else category == "none"}


def reference_message(expected: dict) -> dict:
    arguments = {k: REFERENCE_TEXT if v is tc.ANY_TEXT else v for k, v in expected["arguments"].items()}
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": expected["name"],
                                                                             "arguments": arguments}}]}


def history_message(message: dict) -> dict:
    """The model's own assistant message, as it goes back into the conversation."""
    kept = {k: message[k] for k in ("role", "content", "thinking", "tool_calls") if message.get(k)}
    return {"role": "assistant", "content": "", **kept}


def run_case(chat, case: dict) -> list[dict]:
    """Play one case through `chat(messages) -> (response, wall_s)`; one scored row per step."""
    messages = [{"role": "system", "content": tc.SYSTEM_PROMPT}, {"role": "user", "content": case["user"]}]
    rows = []
    for index, step in enumerate(case["steps"]):
        expected = step["expected"]
        row = {"step": index + 1, "expected_tool": expected["name"] if expected else "", "forced": False}
        try:
            response, wall_s = chat(messages)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            response, wall_s = None, None
            row |= {"category": "error", "n_calls": 0, "called_tool": "", "arguments": None, "correct_tool": False,
                    "correct_args": False, "correct": False, "error": repr(e), "message": None}
        if response is not None:
            message = response.get("message", {})
            row |= score(message, expected) | {
                "message": message,
                "done_reason": response.get("done_reason"),
                "truncated": response.get("done_reason") == "length",
                "load_s": round(response.get("load_duration", 0) / 1e9, 3),
                "prompt_tokens": response.get("prompt_eval_count"),
                "output_tokens": response.get("eval_count"),
                "thinking_chars": len(message.get("thinking") or ""),
                "content_chars": len(message.get("content") or ""),
            }
        row["wall_s"] = wall_s
        rows.append(row)
        if index + 1 == len(case["steps"]):
            break
        if row["correct_args"]:
            messages.append(history_message(row["message"]))
        else:
            messages.append(reference_message(expected))
            row["forced"] = True
        messages.append({"role": "tool", "tool_name": expected["name"], "content": step["result"]})
    return rows


# --- Ollama ----------------------------------------------------------------------------------

def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def make_chat(base: str, model: str, think: bool, options: dict, timeout: float):
    def chat(messages):
        payload = {"model": model, "messages": messages, "tools": tc.TOOLS, "stream": False, "think": think,
                   "options": options}
        started = time.perf_counter()
        response = post_json(f"{base}/api/chat", payload, timeout)
        return response, round(time.perf_counter() - started, 3)
    return chat


def cases_digest() -> str:
    def plain(value):
        return "<any text>" if value is tc.ANY_TEXT else repr(value)
    document = {"system": tc.SYSTEM_PROMPT, "tools": tc.TOOLS, "cases": tc.cases()}
    return hashlib.sha256(json.dumps(document, sort_keys=True, default=plain).encode()).hexdigest()


def emit(document: dict) -> None:
    print(json.dumps(document, ensure_ascii=False, default=lambda v: "<any text>"), flush=True)


def run(args) -> int:
    base = args.ollama_url.rstrip("/")
    model_meta = next((m for m in get_json(f"{base}/api/tags")["models"] if m["name"] == args.model), None)
    if model_meta is None:
        print(f"model {args.model} not found in Ollama at {base}", file=sys.stderr)
        return 2
    shown = post_json(f"{base}/api/show", {"model": args.model}, 60)
    cases = tc.cases()
    think_modes = args.think.split(",")
    samplings = args.sampling.split(",")
    warm, warm_s = make_chat(base, args.model, False, BASE_OPTIONS, args.timeout)(
        [{"role": "user", "content": "Reply with OK."}])
    emit({"type": "meta", "experiment": "toolcall_eval", "started_utc": datetime.now(timezone.utc).isoformat(
        timespec="seconds"), "git_commit": args.git_commit, "ollama_url": base,
        "ollama_version": get_json(f"{base}/api/version")["version"], "model": args.model,
        "model_digest": model_meta["digest"], "model_details": model_meta.get("details"),
        "model_parameters": shown.get("parameters"), "base_options": BASE_OPTIONS,
        "sampling": {s: SAMPLING[s] for s in samplings}, "think_modes": think_modes, "runs": args.runs,
        "seed": "run number", "system_prompt": tc.SYSTEM_PROMPT, "tools": tc.TOOLS, "cases_sha256": cases_digest(),
        "cases": len(cases), "steps_per_run": sum(len(c["steps"]) for c in cases),
        "warmup": {"wall_s": warm_s, "load_s": round(warm.get("load_duration", 0) / 1e9, 3)}})
    requests = 0
    for run_no in range(1, args.runs + 1):
        for think in think_modes:
            for sampling in samplings:
                options = BASE_OPTIONS | SAMPLING[sampling] | {"seed": run_no}
                chat = make_chat(base, args.model, THINK_MODES[think], options, args.timeout)
                correct = total = 0
                started = time.perf_counter()
                for case in cases:
                    for row in run_case(chat, case):
                        emit({"type": "step", "run": run_no, "think": think, "sampling": sampling,
                              **{k: case[k] for k in ("case_id", "kind", "intent", "phrasing")}, **row})
                        correct += row["correct"]
                        total += 1
                requests += total
                print(f"run {run_no} think={think:<3} sampling={sampling:<13} correct {correct}/{total}"
                      f"  {time.perf_counter() - started:6.1f}s", file=sys.stderr, flush=True)
    emit({"type": "end", "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "requests": requests})
    return 0


# --- summary ---------------------------------------------------------------------------------

def load(path: Path) -> tuple[dict, list[dict]]:
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    meta = next(line for line in lines if line["type"] == "meta")
    return meta, [line for line in lines if line["type"] == "step"]


def rate(rows: list[dict], key: str) -> str:
    hits = sum(bool(r[key]) for r in rows)
    return f"{hits}/{len(rows)} ({hits / len(rows):.0%})" if rows else "–"


def median(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.median(values):.2f}" if values else "–"


def p90(values: list) -> str:
    values = sorted(v for v in values if v is not None)  # nearest rank
    return f"{values[math.ceil(0.9 * len(values)) - 1]:.2f}" if values else "–"


def table(header: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in body]


def summarize_rows(meta: dict, rows: list[dict]) -> str:
    for r in rows:
        r["category_valid"] = r["category"] == "valid"
    configs = sorted({(r["think"], r["sampling"]) for r in rows}, key=lambda c: (c[0] != "off", c[1] != "greedy"))
    by_config = {c: [r for r in rows if (r["think"], r["sampling"]) == c] for c in configs}

    def calls(rs):
        return [r for r in rs if r["expected_tool"]]

    out = [f"Model `{meta['model']}` (digest `{meta['model_digest'][:12]}`), Ollama {meta['ollama_version']}, "
           f"{meta['runs']} runs, {meta['cases']} cases ({meta['steps_per_run']} steps) per run and configuration, "
           f"options {json.dumps(meta['base_options'])}, cases SHA-256 `{meta['cases_sha256'][:12]}`.", ""]
    out += ["**Per configuration.** Rates over steps that expect a call; *as text* over all steps; *no call* over "
            "steps where a plain answer is expected. Latency: wall time per request in seconds.", ""]
    out += table(["Think", "Sampling", "Valid structured call", "Correct tool", "Correct arguments",
                  "Printed as text", "Correct no call", "Truncated", "Errors", "Median s", "p90 s"],
                 [[t, s, rate(calls(rs), "category_valid"), rate(calls(rs), "correct_tool"),
                   rate(calls(rs), "correct_args"), sum(r["category"] == "as_text" for r in rs),
                   rate([r for r in rs if not r["expected_tool"]], "correct"),
                   sum(bool(r.get("truncated")) for r in rs),
                   sum(r["category"] == "error" for r in rs), median([r["wall_s"] for r in rs]),
                   p90([r["wall_s"] for r in rs])] for (t, s), rs in by_config.items()])
    out += ["", "**Single turn vs multi turn** (correct over all steps of that kind, median latency):", ""]
    kinds = ["single", "multi"]
    out += table(["Think", "Sampling"] + [f"{k} correct" for k in kinds] + [f"{k} median s" for k in kinds],
                 [[t, s] + [rate([r for r in rs if r["kind"] == k], "correct") for k in kinds]
                  + [median([r["wall_s"] for r in rs if r["kind"] == k]) for k in kinds]
                  for (t, s), rs in by_config.items()])
    phrasings = sorted({r["phrasing"] for r in rows})
    out += ["", "**By phrasing** (correct over all steps):", ""]
    out += table(["Think", "Sampling"] + phrasings,
                 [[t, s] + [rate([r for r in rs if r["phrasing"] == p], "correct") for p in phrasings]
                  for (t, s), rs in by_config.items()])
    groups = defaultdict(list)
    for r in rows:
        groups[(r["think"], r["sampling"], r["case_id"], r["step"])].append(r)
    consistency = []
    for t, s in configs:
        mine = [rs for key, rs in groups.items() if key[:2] == (t, s)]
        same = sum(len({r["correct"] for r in rs}) == 1 for rs in mine)
        consistency.append(f"think {t} {s} {same}/{len(mine)}")
    out += ["", "**Run-to-run consistency** ((case, step) with the same outcome in every run): "
            + ", ".join(consistency) + "."]
    out += diagnostics(rows, configs)
    failures = [(key, rs) for key, rs in sorted(groups.items()) if not all(r["correct"] for r in rs)]
    out += ["", "**Failures** (case and step, failed runs, what the model did instead):", ""]
    out += table(["Think", "Sampling", "Case", "Step", "Expected", "Failed", "Observed"],
                 [[t, s, f"`{case}`", step, rs[0]["expected_tool"] or "no call", f"{sum(not r['correct'] for r in rs)}"
                   f"/{len(rs)}", "; ".join(f"{n}× {o}" for o, n in Counter(observed(r) for r in rs if not r["correct"])
                                            .most_common())]
                  for (t, s, case, step), rs in failures]) if failures else ["None."]
    return "\n".join(out) + "\n"


def failure_type(row: dict) -> str | None:
    """Consequence class of a wrong step (None if correct); see FAILURE_TYPES."""
    if row["correct"]:
        return None
    if row["category"] in ("error", "as_text", "invalid"):
        return row["category"]
    if not row["expected_tool"]:
        return "call_when_done"
    if row["category"] == "none":
        return "stall"
    if row["n_calls"] > 1:
        return "multiple"
    if row["called_tool"] == row["expected_tool"]:
        return "wrong_args"
    if row["called_tool"] not in ACTION_TOOLS:
        return "read_first" if row["expected_tool"] in ACTION_TOOLS else "wrong_tool"
    return "wrong_action" if row["expected_tool"] in ACTION_TOOLS else "wrong_tool"


def conversation_text(case: dict, step: int) -> str:
    """What the model has been told before `step` (1-based): the request and the results fed back."""
    return case["user"] + "".join(s["result"] for s in case["steps"][:step - 1])


def ungrounded_ids(row: dict, case: dict) -> list[str]:
    """ID arguments of the row's calls that appear nowhere in the conversation so far."""
    seen = conversation_text(case, row["step"])
    out = []
    for c in (row.get("message") or {}).get("tool_calls") or []:
        arguments = c.get("function", {}).get("arguments")
        if isinstance(arguments, dict):
            out += [f"{k}={v}" for k, v in arguments.items()
                    if k in ID_ARGUMENTS and isinstance(v, str) and v != "production" and v not in seen]
    return out


def diagnostics(rows: list[dict], configs: list) -> list[str]:
    cases = {c["case_id"]: c for c in tc.cases()}
    out = ["", "**Failure types** (wrong steps by consequence; summed over runs):", ""]
    counts = {c: Counter(failure_type(r) for r in rows if (r["think"], r["sampling"]) == c) for c in configs}
    present = [f for f in FAILURE_TYPES if any(counts[c][f] for c in configs)]
    out += table(["Think", "Sampling"] + present + ["Total wrong"],
                 [[t, s] + [counts[(t, s)][f] for f in present] + [sum(counts[(t, s)][f] for f in present)]
                  for t, s in configs]) if present else ["None."]
    out += [""] + [f"- `{f}`: {FAILURE_TYPES[f]}" for f in present]
    grounded = []
    for t, s in configs:
        mine = [r for r in rows if (r["think"], r["sampling"]) == (t, s) and r["n_calls"]]
        bad = [(r["case_id"], r["step"], ids) for r in mine for ids in [ungrounded_ids(r, cases[r["case_id"]])] if ids]
        grounded.append(f"think {t} {s}: {len(bad)} of {len(mine)} requests with a call"
                        + (" (" + "; ".join(f"`{c}` step {st}: {', '.join(i)}" for c, st, i in bad) + ")"
                           if bad else ""))
    out += ["", "**Ungrounded IDs** (a call whose upload or run ID appears nowhere in the conversation so far):", ""]
    out += [f"- {g}" for g in grounded]
    return out


def observed(row: dict) -> str:
    if row["category"] in ("none", "as_text", "error"):
        return row["category"] + (" (truncated)" if row.get("truncated") else "")
    args = json.dumps(row.get("arguments"), ensure_ascii=False)
    return f"{row['category']} {row['called_tool']} {args[:120]}" + (f" (+{row['n_calls'] - 1} calls)"
                                                                   if row["n_calls"] > 1 else "")


def summarize(args) -> int:
    path = Path(args.jsonl)
    meta, rows = load(path)
    cases = {c["case_id"]: c for c in tc.cases()}
    if meta["cases_sha256"] != cases_digest():
        print("warning: the cases changed since this run; failure types and grounding use the current cases",
              file=sys.stderr)
    for r in rows:
        r["failure_type"] = failure_type(r) or ""
        r["ungrounded_ids"] = " ".join(ungrounded_ids(r, cases[r["case_id"]]))
    with path.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**r, "arguments": json.dumps(r.get("arguments"), ensure_ascii=False)} for r in rows)
    text = summarize_rows(meta, rows)
    path.with_name(path.stem + "_summary.md").write_text(text)
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.toolcall_eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the evaluation; JSON lines to stdout")
    r.add_argument("--ollama-url", default=DEFAULT_URL)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--think", default="off,on", help="comma-separated: off, on")
    r.add_argument("--sampling", default="greedy,model_default", help="comma-separated: " + ", ".join(SAMPLING))
    r.add_argument("--timeout", type=float, default=600)
    r.add_argument("--git-commit", default="unknown", help="commit of the cases and scoring (recorded only)")
    s = sub.add_parser("summarize", help="CSV and summary tables from a JSON lines file")
    s.add_argument("jsonl")
    args = parser.parse_args()
    if args.command == "run":
        if not set(args.think.split(",")) <= set(THINK_MODES) or not set(args.sampling.split(",")) <= set(SAMPLING):
            parser.error("unknown think mode or sampling setting")
        return run(args)
    return summarize(args)


if __name__ == "__main__":
    sys.exit(main())
