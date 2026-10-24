Model `qwen3.5:9b` (digest `56671c2ab938`), Ollama 0.40.10, 3 runs, 28 cases (48 steps) per run and configuration, options {"num_ctx": 8192, "num_predict": 4096}, cases SHA-256 `5799109e07dd`.

**Per configuration.** Rates over steps that expect a call; *as text* over all steps; *no call* over steps where a plain answer is expected. Latency: wall time per request in seconds.

| Think | Sampling | Valid structured call | Correct tool | Correct arguments | Printed as text | Correct no call | Truncated | Errors | Median s | p90 s |
|---|---|---|---|---|---|---|---|---|---|---|
| off | greedy | 105/105 (100%) | 105/105 (100%) | 105/105 (100%) | 0 | 39/39 (100%) | 0 | 0 | 2.94 | 5.92 |
| off | model_default | 104/105 (99%) | 101/105 (96%) | 101/105 (96%) | 0 | 39/39 (100%) | 0 | 0 | 2.55 | 5.93 |
| on | greedy | 105/105 (100%) | 105/105 (100%) | 105/105 (100%) | 0 | 36/39 (92%) | 0 | 0 | 5.77 | 9.81 |
| on | model_default | 105/105 (100%) | 102/105 (97%) | 102/105 (97%) | 0 | 39/39 (100%) | 0 | 0 | 6.32 | 12.17 |

**Single turn vs multi turn** (correct over all steps of that kind, median latency):

| Think | Sampling | single correct | multi correct | single median s | multi median s |
|---|---|---|---|---|---|
| off | greedy | 54/54 (100%) | 90/90 (100%) | 2.30 | 3.20 |
| off | model_default | 51/54 (94%) | 89/90 (99%) | 2.19 | 2.88 |
| on | greedy | 54/54 (100%) | 87/90 (97%) | 5.34 | 5.89 |
| on | model_default | 52/54 (96%) | 89/90 (99%) | 5.71 | 6.52 |

**By phrasing** (correct over all steps):

| Think | Sampling | conversational | direct | indirect | question | terse |
|---|---|---|---|---|---|---|
| off | greedy | 45/45 (100%) | 18/18 (100%) | 18/18 (100%) | 18/18 (100%) | 45/45 (100%) |
| off | model_default | 44/45 (98%) | 18/18 (100%) | 17/18 (94%) | 16/18 (89%) | 45/45 (100%) |
| on | greedy | 45/45 (100%) | 18/18 (100%) | 18/18 (100%) | 18/18 (100%) | 42/45 (93%) |
| on | model_default | 45/45 (100%) | 17/18 (94%) | 18/18 (100%) | 17/18 (94%) | 44/45 (98%) |

**Run-to-run consistency** ((case, step) with the same outcome in every run): think off greedy 48/48, think off model_default 44/48, think on greedy 48/48, think on model_default 45/48.

**Failure types** (wrong steps by consequence; summed over runs):

| Think | Sampling | read_first | stall | call_when_done | Total wrong |
|---|---|---|---|---|---|
| off | greedy | 0 | 0 | 0 | 0 |
| off | model_default | 3 | 1 | 0 | 4 |
| on | greedy | 0 | 0 | 3 | 3 |
| on | model_default | 3 | 0 | 0 | 3 |

- `read_first`: a read-only tool instead of the expected call (e.g. more evidence before acting)
- `stall`: plain answer where a call was needed (often announcing the call without making it)
- `call_when_done`: a call where a plain answer was expected

**Ungrounded IDs** (a call whose upload or run ID appears nowhere in the conversation so far):

- think off greedy: 0 of 105 requests with a call
- think off model_default: 1 of 104 requests with a call (`single/concern/question` step 1: upload_id=upload-01)
- think on greedy: 0 of 108 requests with a call
- think on model_default: 0 of 105 requests with a call

**Failures** (case and step, failed runs, what the model did instead):

| Think | Sampling | Case | Step | Expected | Failed | Observed |
|---|---|---|---|---|---|---|
| off | model_default | `multi/metrics_compare_previous/conversational` | 2 | compare_models | 1/3 | 1× none |
| off | model_default | `single/approval/question` | 1 | request_approval | 1/3 | 1× valid get_model_metrics {"run_id": "agentic-20261025T091500Z-3f9c2e", "source": "holdout"} |
| off | model_default | `single/concern/indirect` | 1 | raise_concern | 1/3 | 1× valid get_model_metrics {"run_id": "agentic-20261025T091500Z-3f9c2e", "source": "holdout"} |
| off | model_default | `single/concern/question` | 1 | raise_concern | 1/3 | 1× valid get_data_profile {"upload_id": "upload-01"} |
| on | greedy | `multi/metrics_compare_previous/terse` | 3 | no call | 3/3 | 3× valid get_model_metrics {"run_id": "agentic-20261024T221845Z-0c5a94", "source": "holdout"} |
| on | model_default | `multi/profile_approval/terse` | 2 | request_approval | 1/3 | 1× valid get_model_metrics {"run_id": "agentic-20261025T091500Z-3f9c2e", "source": "holdout"} |
| on | model_default | `single/approval/direct` | 1 | request_approval | 1/3 | 1× valid get_model_metrics {"run_id": "agentic-20261025T091500Z-3f9c2e", "source": "holdout"} |
| on | model_default | `single/approval/question` | 1 | request_approval | 1/3 | 1× valid get_model_metrics {"run_id": "agentic-20261025T091500Z-3f9c2e", "source": "holdout"} |
