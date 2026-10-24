# Tool-calling evaluation (Phase 2 Block E)

Before any agent is built: how reliably does the local model (`qwen3.5:9b` in Ollama) call tools like the ones
the agents will use? The Block C baseline (one tool, one prompt, 10/10 valid calls) was not conclusive. This
evaluation is rerunnable: `experiments/toolcall_eval.py` (runner, scoring, summary) and
`experiments/toolcall_cases.py` (tools, prompts, expected calls), standard library only, covered by
`tests/test_toolcall_eval.py`.

## Method

**Tools.** Five tools shaped like the agents' needs, with the argument types the agents will use (IDs copied
exactly, enums, free text): `get_data_profile(upload_id)`, `get_model_metrics(run_id, source ∈ {holdout,
cross_validation})`, `compare_models(candidate_run_id, reference)` (`"production"` or a run ID),
`raise_concern(run_id, severity ∈ {low, medium, high}, message)`, `request_approval(run_id, summary)`. They are
not wired to anything; results fed back are canned. The system prompt says the model acts only through the
tools and calls one at a time. It never mentions the gate.

**Cases** (28 per run and configuration, 48 model requests):

- *Single turn*, 18 requests: each of the five tools, plus requests that need no tool at all (explain a
  metric), each in three phrasings: a direct instruction, a question, and an indirect request with context,
  some with a distractor (e.g. "cross-validation looked fine, but now I care about the holdout numbers").
- *Multi turn*, 10 conversations of 3 steps: two calls, then a plain answer. The tool result is fed back
  after each call, and the next call depends on it: an ID to copy from it (the previous candidate named in a
  metrics result), or a branch decided by a number in it (men under 30% of the rows → concern, else request
  approval; AUC more than 0.01 below production → concern, else approval). Branch variants differ only in
  the tool result, so a model that guesses cannot score on both. Each conversation comes in two phrasings
  (terse, conversational).
- A unit test checks that every expected call satisfies its tool's schema and that every exact argument
  value appears verbatim in the request or in an earlier tool result, so every case is answerable.

**Scoring** (per request): *valid structured call*: the call is in `message.tool_calls` and every call names a
known tool with arguments that satisfy its schema (required keys, non-empty strings, enum values, no extra
keys). *Correct tool*: exactly one call, naming the expected tool. *Correct arguments*: correct tool, valid,
and every argument exact (free text such as a concern message: non-empty; its wording is the model's).
*Printed as text*: no structured call, but the content looks like a call (`<tool_call>`, `tool_name(`,
`"name": "tool_name"`). Where no tool is expected, a plain answer is correct. More than one call counts as
wrong, because an agent acts on every call it makes.

**Multi-turn history.** If the model's call is right, its own message (with its thinking) stays in the
history; if it is wrong, the evaluation puts the reference call in its place (marked `forced`) before
feeding back the result. Every step is thus scored with a correct history, and one early mistake does not
hide the later steps.

**Configurations.** Thinking off and on (Ollama `think`), crossed with two sampling settings: *greedy*
(temperature 0, as in the Block C baseline) and *model_default* (the model's own Ollama parameters:
temperature 1, top_p 0.95, top_k 20, presence penalty 1.5). Qwen advises against greedy decoding with
thinking on (repetition), so both are measured to choose the agents' setting. Three runs per configuration,
seed = run number, so model_default runs are repeatable. `num_ctx` 8192 is fixed (the context never
depends on Ollama's default) and `num_predict` 4096 caps a runaway generation, recorded as *truncated*.
Latency is the wall time of each request, seen from a container on the same machine (Ollama runs on the
Windows host GPU, an RTX 5060 8 GB).

## Pilot (excluded from the results)

Before the recorded run, one pilot (1 run, thinking off, greedy, 48 requests) checked the runner end to end
against the live model. Its raw output is kept in
[`results/block_e_pilot/`](results/block_e_pilot/) for transparency and is not counted in any table below
(cases SHA-256 `6e489afc682c`, against `5799109e07dd` for the recorded run).

- **What it revealed.** 46 of 48 steps were correct. Both failures were the same case design flaw:
  "Request human approval for run X." and "Could you send run X to the approver for a production
  decision?" gave no evidence, and `request_approval` requires a `summary`. The model called
  `get_model_metrics(X, holdout)` first and said why: *"I also need to provide a summary of the evidence for
  the approver. Let me first gather information about this run by checking its metrics."* The third
  phrasing, which states the evidence, got the expected call.
- **What changed.** Those two phrasings now state the evidence ("All its QA checks passed." / "Every QA
  check on run X passed."). Nothing else changed: no case was removed, no expected call or scoring rule was
  altered, and the other 46 steps are as piloted.
- **Why.** Each case must have exactly one correct call, or the evaluation measures the case rather than
  the model. Fetching evidence before asking for approval is a sensible agent step, not a tool-calling
  error. The change only adds information the tool's schema requires, so it cannot favour the model on what
  is being measured (choosing and filling the call).

## Results

Recorded run: 2026-10-24, 17:55 to 18:43 UTC, commit `79d7ebe`, Ollama 0.40.10 (the Block C baseline ran on
0.40.8; same model digest `56671c2ab938`), 576 requests: 3 runs × 4 configurations × 48 steps. Raw responses:
[`results/block_e/toolcall_eval_20261024T175455Z.jsonl`](results/block_e/toolcall_eval_20261024T175455Z.jsonl);
all tables: [`…_summary.md`](results/block_e/toolcall_eval_20261024T175455Z_summary.md). The per-request CSV
is rebuilt with `python3 -m experiments.toolcall_eval summarize <jsonl>` (`*.csv` stays out of git). Failure
types and the grounding check were added to the summary after the first failures (commit `b713b44`); they
type the wrong steps, the metrics are as defined beforehand.

Rates over the 105 steps per configuration that expect a call (35 per run); *no call* over the 39 steps
that expect a plain answer.

| Think | Sampling | Valid structured call | Correct tool | Correct arguments | Printed as text | Correct no call | Median s | p90 s | Same outcome in all 3 runs |
|---|---|---|---|---|---|---|---|---|---|
| off | greedy | 105/105 | 105/105 | 105/105 | 0 | 39/39 | 2.94 | 5.92 | 48/48 |
| off | model_default | 104/105 | 101/105 | 101/105 | 0 | 39/39 | 2.55 | 5.93 | 44/48 |
| on | greedy | 105/105 | 105/105 | 105/105 | 0 | 36/39 | 5.77 | 9.81 | 48/48 |
| on | model_default | 105/105 | 102/105 | 102/105 | 0 | 39/39 | 6.32 | 12.17 | 45/48 |

No request errored, none was truncated, no call was printed as text, and every call the model made satisfied
its tool's schema (the one non-valid step is a plain answer). Single turn and multi turn score alike (94 to
100% correct per configuration), and no phrasing stands out (89 to 100%; the lowest, questions under
model_default, is 2 misses of 18).

**What went wrong** (14 of 576 steps; by consequence):

| Think | Sampling | Read first | Stall | Call after done | Wrong |
|---|---|---|---|---|---|
| off | greedy | 0 | 0 | 0 | 0 |
| off | model_default | 3 | 1 | 0 | 4 |
| on | greedy | 0 | 0 | 3 | 3 |
| on | model_default | 3 | 0 | 0 | 3 |

- **Read first** (6): asked to raise a concern or request approval, the model first called a read-only
  tool (`get_model_metrics`, once `get_data_profile`). The thinking traces show a deliberate choice: *"The
  user says every QA check passed … But to be more helpful, I might want to include some key metrics like
  ROC AUC. Let me get the model metrics first."* In a pipeline this costs one extra call and a few seconds,
  not a wrong action. It appears only with model_default sampling, 1 time in 3 per affected case.
- **Stall** (1): *"Now I need to compare these two models using the compare_models function."*, then no
  call. An agent loop must treat a plain answer where a call is needed as a stop, not as success.
- **Call after done** (3, thinking on, greedy, every run, one case): after `compare_models`, the model
  fetched the previous candidate's metrics instead of answering, because *"the comparison result doesn't
  include fairness difference … the result seems incomplete."* That is partly this evaluation's fault: the
  `compare_models` description promises a fairness difference and the canned result for that conversation
  leaves it out. The case is kept as recorded; the lesson is that the agents' tool results must contain
  what their descriptions promise.
- **Ungrounded ID** (1 of 422 requests with a call): asked to flag a run because men are 5% of its training
  data, the model called `get_data_profile(upload_id="upload-01")`, an upload named nowhere in the
  conversation (thinking off, model_default). No wrong action or wrong argument value occurred otherwise:
  whenever the model called the expected tool, every argument was exact, including run IDs copied from a
  tool result and both branch decisions.

**Latency.** Thinking roughly doubles it (median 2.6 to 2.9 s off, 5.8 to 6.3 s on), as output grows from
about 100 to about 230 tokens (450 characters of thinking at the median). The prompt (system prompt, five
tool schemas, request) is about 1,070 tokens at the median and 2,100 at most, so `num_ctx` 8192 is never
close; it also explains why thinking off takes 2.9 s here against 0.9 s in the one-tool baseline. One
request took 75.8 s while producing 269 tokens: a stall on the host side, not generation (run 3, thinking
on, greedy); it does not move the medians.

## Conclusions for the agents phase

- **Tool-calling mechanics are reliable** for this model and these tools: 100% schema-valid calls whenever
  a call is made, no calls printed as text, exact arguments whenever the right tool is chosen, in both
  thinking modes. The Block C baseline's 10/10 holds up with five tools, multi-turn results fed back and
  varied phrasings.
- **Recommended setting: thinking off, greedy (temperature 0)**: 144 of 144 steps correct, the same outcome
  in every run, and the lowest latency. Thinking on, greedy is as reliable on calls but twice as slow and
  calls on when it should stop; model_default sampling is less consistent across runs (44 or 45 of 48
  steps identical) and causes all the read-first detours and the ungrounded ID. No repetition or runaway
  generation appeared with greedy decoding in either mode (0 truncated), Qwen's warning notwithstanding.
- **This measures calls, not judgment.** Whether thinking makes agents catch more failures (H1) or explain
  better (H2) is not tested here, and H3's consistency question is answered only for the call layer: greedy
  is fully repeatable, sampling is not. Thinking stays a configuration to test in the agents' evaluation.
- **Design rules for the agent tools**: tools validate every ID they receive and return a clear error for an
  unknown one (the ungrounded ID); tool results contain every field the description promises (the call
  after done); the orchestrator treats a plain answer where a call was expected as a stop (the stall); and
  an approval request gets its evidence in context or from a preceding read, since the model wants
  evidence before it writes a summary (read first).

**Limits.** One model, one quantisation (Q4_K_M), canned tool results, short conversations (at most 2,100
prompt tokens; real agent contexts with reports will be longer), English only, 3 runs per configuration.
Free-text arguments are checked for presence, not content.
