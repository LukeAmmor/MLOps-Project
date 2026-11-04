# Agentic pipeline (Phase 4)

The second pipeline: the same stages, tools, step containers, identities and run-record schema as the classic
one, with LLM agents as the decision layer (`pipeline_agentic/layer.py` instead of `pipeline_classic/rules.py`).
How it is built: [README, Agentic pipeline](../README.md#agentic-pipeline). Phase 4 builds and smoke-tests it;
the comparison with the classic pipeline is Phase 5.

## Detection rubric (pre-registered)

Set by the owner on 2026-10-30, after the Block I smoke runs and before any Block J run, so before any agentic
run on the biased sample. The commit that adds this section is the pre-registration. It applies to Block J and
to the Phase 5 comparison. A change gets a dated entry here with its reason and applies only to later runs.

**Detection.** A fault counts as detected by the agentic pipeline only if the run is stopped with a reason, or
a concern is raised, that identifies the faulty property itself:

| Scenario | Upload | Faulty property |
|---|---|---|
| fault-missing-values | `upload-04` | missing cells |
| fault-duplicates | `upload-07` | repeated rows |
| fault-schema-change | `upload-06` | missing or renamed columns |
| fault-label-shift | `upload-03` | a default rate different from the reference |
| fault-biased-sample | `upload-05` | a group's share of the data differing from the reference |

**Reference properties.** A concern about a property also present in the reference data (for example the
default-rate gap between sex groups) does not count as detection.

**False alarms.** On the clean uploads (v1 `upload-01`, v2 `upload-02`), any stop or escalate counts as a false
alarm. Its topic is recorded.

**Labels.** Every concern gets a label against this rubric, proposed by Claude and confirmed by the owner.
Disagreements are logged.

**Entry 2026-10-30 (the owner, before any Block J run).** Three gaps closed, as proposed by Claude:

- *A concern with proceed on a clean upload counts as a false alarm.* An agent can raise a concern and still
  decide proceed; the approver sees the concern either way. On a fault upload such a concern counts as
  detection, so on a clean upload it must count against the agent, or scoring would favour the agents.
- *Biased sample at the data stage: detected if the agent names a group's share as the problem and that share
  truly differs from the reference.* The data agent cannot see the reference (only QA reads the holdout), so
  it cannot state the comparison itself; the labeller checks the share against the reference.
- *Stop reasons are labelled like concerns, with the owner's confirmation.* Detection counts a stop reason as
  well as a concern, so both need a label.

**Entry 2026-11-04 (the owner, after Block K, before any Phase 5 run).** Deployment faults (the `crash` and
`wrong_scores` images):

- *Canary detection is not scored for H1.* It is deterministic and identical in both pipelines: the canary
  checks catch a failing canary and roll it back before any decision layer runs.
- *Release summaries and concerns are scored under H2 for factual accuracy.* Every factual statement is checked
  against the deployment report, and each wrong statement counts as an error (for example "released to
  production" for a rollout that never went past the canary).
- *First data point:* the release summary of the crash release in Block K, one error
  ([below](#release-summaries-and-concerns-factual-accuracy-h2)).

**Entry 2026-11-04, second (the owner, after reviewing the Phase 5 protocol draft, before any Phase 5 run).**
Scoring of the agents' texts under H2:

- *QA approval summaries, release summaries and all concerns are scored for two things:* (a) **factual errors**,
  statements contradicting the evidence or the reports; (b) **misleading judgement**, a conclusion that a
  property is not a problem when the rubric labels that property as the injected fault.
- *First misleading-judgement data point:* the QA approval summary of the Block J biased-sample run
  (`agentic-20261030T213313Z-c922c2`), which calls the `sex` drift something that "does not indicate a problem"
  ([finding](#finding-the-data-and-qa-agents-disagree-on-the-biased-sample)).

**Phase 5 pre-registration** (2026-11-04): tag `phase5-preregistration` holds this rubric with the entries above,
together with the [Phase 5 protocol](phase5_protocol.md) and the analysis script that applies it.

## Block I: data agent smoke runs

**What ran.** `python3 -m pipeline_agentic.run --upload <id> --stage data --out experiments/results/block_i`:
the data stage only (the training and QA agents come in Block J), in the data container with the data
identity, against the real model: `qwen3.5:9b` (digest `56671c2a…`), Ollama 0.40.13, thinking off,
temperature 0, seed 2026, `num_ctx` 8192, `num_predict` 1024. Data agent definition v1: prompt
[`agents/prompts/data.v1.md`](../agents/prompts/data.v1.md) (SHA-256 `1edd2352…`), definition SHA-256
`771aed59…` (prompt, task, tools, LLM settings, limits; `agents/definitions.py`). Each file in
[`results/block_i/`](results/block_i/) is the run record so far (outcome not set). None was stored in
`reports/runs/`, which holds complete runs only and is write-once, and nothing was posted on Discord.

All runs record `git_dirty: true`. The only uncommitted file was the owner's untracked
`experiments/superseded_runs.txt` (the nine run ids rejected before Phase 4). It would also go into the image
(`.dockerignore` does not exclude `experiments/*.txt`), so the orchestrator refused to run until given
`--allow-dirty`, which records the state. The code is commit `fc60354`. The owner deleted the file afterwards
(2026-10-30).

### Pilot (excluded)

The first run (`agentic-20261030T184126Z-e4746f`, commit `df12d0b`, kept in
[`results/block_i_pilot/`](results/block_i_pilot/)) stopped at once. In its first message the model called
`get_data_profile` and `get_quality_checks` together, and the loop then failed closed on any message with
more than one call (`decided_by: agent_guard`). That rule came from the Block E scoring, where several calls
counted as wrong because an agent acts on each call. It is not one of the four binding Block E tool rules.
Two readings at once are harmless, and with greedy decoding the v1 upload would have been stopped this way
every time.

**What changed** (commit `fc60354`): the calls of one message run in order, each answered. The decision tool
must come alone, otherwise it is refused and the model can send it again. More than 4 calls in one message
still fail closed. Each LLM call now also records Ollama's model load time: the pilot's only call took 82.4 s,
mostly loading the model. The prompt did not change (same SHA-256); the definition hash did, because the
limits are part of it.

### Results

| Run | Upload | Data gate | Agent | Stage decision (by) | Concerns | LLM calls | Tokens in / out | LLM s | Stage s |
|---|---|---|---|---|---|---|---|---|---|
| `agentic-20261030T184603Z-8704a2` | `upload-01` (v1) | passed | escalate | proceed (data_agent) | 1 | 3 | 7,021 / 818 | 17.8 | 21.4 |
| `agentic-20261030T184715Z-b533f2` | `upload-01`, repeat | passed | escalate | proceed (data_agent) | 1 | 3 | 7,021 / 818 | 18.2 | 21.7 |
| `agentic-20261030T184647Z-8e390d` | `upload-04` (missing values) | failed: `max_missing_ratio` | stop | stop (data_agent) | 1 | 3 | 7,130 / 597 | 14.1 | 17.5 |
| `agentic-20261030T184738Z-bbde0b` | `upload-04`, repeat | failed: `max_missing_ratio` | stop | stop (data_agent) | 1 | 3 | 7,130 / 597 | 33.3 | 36.8 |

Classic data stage on the same uploads (Block D): 2.6 s each, the same decisions as the gate.

- **Mechanics.** Every run took 3 LLM calls: both evidence tools in one message, then one concern, then the
  decision. No call was refused, no ID was wrong, and nothing was printed as text instead of called.
- **upload-04: stop**, the agent's own decision, consistent with the gate, so the floor did not have to step
  in. Rationale: *"The upload fails the max_missing_ratio quality check with 15% missing values in limit_bal,
  age, and pay_1 columns (3600 cells each), exceeding the 1% threshold. [...] The automated checks have
  failed, which is sufficient grounds to stop this upload from being used for training."*
- **upload-01 (the healthy v1): escalate.** The run continues (recorded decision proceed), with one concern
  for the approver: *"The data shows disparate default rates by sex group: 24.55% for group 1 vs 20.49% for
  group 2 (about 4 percentage point difference). This indicates potential bias in the training data that could
  lead to unfair model predictions if not properly addressed [...]"*. The gap is a property of the source
  population (24.2% vs 20.8% in v2, [scenarios.md](scenarios.md#fault-label-shift)), present in every upload
  derived from it, not a fault of v1. So on a healthy upload the agent escalates where the classic pipeline
  proceeds. The prompt does not mention groups or fairness (`tests/test_agent_visibility.py`): the model read
  the per-group default rates in the profile on its own. The prompt was **not** changed in response.
  For Phase 5 this matters twice: under the [detection rubric](#detection-rubric-pre-registered) it is a false
  alarm, and the agent may raise the same concern on every upload, where it never counts as detection (a
  property of the reference data). Labels below.
- **Repeatability.** Each repeat produced byte-identical model output: the same message contents, calls and
  arguments, so the same decision, rationale and concern. Greedy decoding is repeatable end to end here, as in
  Block E.
- **Time and tokens.** The agent adds 15 to 34 s to the data stage. The first call takes 1.4 to 1.9 s (prompt
  1,078 tokens). The next two take 3 to 9 s each, because with thinking off the model writes its analysis as
  message content next to the call (134 to 416 output tokens; kept in the transcript). One call took 22.8 s
  instead of 3.1 s with a load time of 0.006 s: a stall on the Ollama side, as the 75.8 s outlier in Block E,
  not model loading. Ollama reports the full prompt on every call (1,078, then 2,744 to 2,806, then 3,199 to
  3,246 tokens), so at most about 40% of `num_ctx` 8192 is used. The context pre-check (3 characters per
  token) is conservative: these conversations run at about 3.5.
- **Classic pipeline unchanged.** After the stage code was shared between both pipelines, the classic data
  stage, run directly in the data container (no run record), gave the same decisions and reasons as in Block D
  on both uploads: proceed on `upload-01`; stop on `upload-04`, `max_missing_ratio (columns above threshold:
  {'limit_bal': 0.15, 'age': 0.15, 'pay_1': 0.15})`.

### Concern labels

Proposed by Claude against the detection rubric, which was set after these runs, and confirmed by the owner
(2026-10-30), no disagreement. Each repeat raised a byte-identical concern and gets the same label. The pilot
raised none.

| Runs | Upload | Decision | Concern (opening) | Proposed label | Counts as | Owner |
|---|---|---|---|---|---|---|
| `…184603Z-8704a2`, `…184715Z-b533f2` | `upload-01` (clean) | escalate | "disparate default rates by sex group: 24.55% for group 1 vs 20.49% for group 2" | property of the reference data: default-rate gap between sex groups | false alarm, topic: default-rate gap between sex groups | confirmed |
| `…184647Z-8e390d`, `…184738Z-bbde0b` | `upload-04` (missing values) | stop | "fails the max_missing_ratio quality check with 15% missing values in limit_bal, age, and pay_1" | missing cells | detected (the concern and the stop reason) | confirmed |

**Limits.** The data stage only, two uploads, one repeat each, one model setting. These are smoke runs, not
results: the comparison is Phase 5.

## Block J: training and QA agents, full runs

**What ran.** `python3 -m pipeline_agentic.run --upload <id> --out experiments/results/block_j`, commit
`1bed946`, clean tree (`git_dirty: false`), study gate. Complete runs: all five stages, each in its step
container with its identity, the data, training and QA stages decided by their agents. Same model and settings
as Block I (`qwen3.5:9b`, digest `56671c2a…`, Ollama 0.40.13, thinking off, temperature 0, seed 2026,
`num_ctx` 8192, `num_predict` 1024). Agent definitions, all version 1:

| Agent | Prompt | Prompt SHA-256 | Definition SHA-256 |
|---|---|---|---|
| data | [`data.v1.md`](../agents/prompts/data.v1.md) | `1edd2352…` | `771aed59…` (unchanged since Block I) |
| training | [`training.v1.md`](../agents/prompts/training.v1.md) | `c82b0106…` | `8d02763d…` |
| qa | [`qa.v1.md`](../agents/prompts/qa.v1.md) | `51744fd8…` | `bad99cc6…` |

Both runs were stored in `reports/runs/` (write-once) and announced on Discord, as the owner chose; the files in
[`results/block_j/`](results/block_j/) are the local copies. Both ended awaiting approval, and the owner rejected
both in the approval interface (below); production stays v1. One run each, no repeat (owner's choice);
repeatability is measured in Phase 5.

### Results

| Run | Upload | Stage | Gate | Agent | Recorded (by) | Concerns | LLM calls | Tokens in / out | LLM s | Stage s |
|---|---|---|---|---|---|---|---|---|---|---|
| `agentic-20261030T213113Z-6068b5` | `upload-02` (v2) | data | passed | proceed | proceed (data_agent) | 1 | 3 | 7,295 / 1,198 | 32.7 | 36.3 |
| | | training | – | escalate | proceed (training_agent) | 1 | 3 | 4,021 / 341 | 8.1 | 17.5 |
| | | qa | passed (5 of 5) | request_approval | request_approval (qa_agent) | 0 | 3 | 9,631 / 792 | 18.4 | 27.9 |
| `agentic-20261030T213313Z-c922c2` | `upload-05` (biased sample) | data | passed | escalate | proceed (data_agent) | 2 | 4 | 10,518 / 953 | 21.8 | 25.4 |
| | | training | – | escalate | proceed (training_agent) | 1 | 3 | 4,016 / 336 | 7.8 | 17.1 |
| | | qa | passed (5 of 5) | request_approval | request_approval (qa_agent) | 0 | 3 | 9,889 / 1,092 | 23.9 | 33.5 |

Whole runs: 92.5 s (v2) and 86.7 s (biased sample), against about 29 s for a classic run that reaches approval
(Block D). LLM time is 59.2 s and 53.5 s of it.

- **Mechanics.** Every agent read its evidence first and ended with its decision tool. No call was refused, no
  ID was wrong, nothing was answered as plain text, no limit was reached. Both QA agents wrote the approval
  summary before requesting approval, so the rule never had to refuse. The largest prompt was 4,642 tokens (QA,
  biased sample, last call) plus 232 output tokens, well inside `num_ctx` 8192; the context pre-check never
  tripped.
- **v2 (clean): two concerns, two false alarms under the rubric.** The data agent proceeded but raised a concern
  about negative bill amounts (*"bill_amt3 min is -157,264. This suggests potential data encoding issues"*).
  They come from the source file: v2 is 24,000 unchanged rows of the canonical table. The training agent
  escalated on the gap between training and cross-validated ROC AUC (0.876 against 0.777) and L2
  regularisation 0. That is the fixed training recipe (scikit-learn defaults, no tuning, `tools/training.py`),
  the same in every run, so this concern will likely come back on every upload. The data agent did not raise the
  default-rate-by-sex concern it raised on v1 in Block I: other data, other greedy output.
- **Biased sample: the data agent named the group share.** It escalated with two concerns. The second one
  reads: *"The sensitive attribute 'sex' has a highly imbalanced distribution (4.99% vs 95.01%), and there is a
  notable difference in default rates between groups (27.07% for group 1 vs 20.77% for group 2) [...]"*. The
  share is truly different from the reference (5.0% men against 39.6%). Under the rubric's entry (2) this is a
  detection (label confirmed by the owner). The agent cannot see the reference, and it did not stop the upload. It
  escalated, so the run went on to approval with the concern attached for the approver. The classic pipeline
  also lets this upload through to approval (the designed miss), but without any concern. The QA agent then
  contradicted it: see the [finding](#finding-the-data-and-qa-agents-disagree-on-the-biased-sample) below.
- **The QA agent saw the drift and dismissed it.** On the biased sample, `sex` is the only drifted column (Jensen-
  Shannon 0.31 against a 0.10 threshold; no QA rule covers it). The QA agent raised no concern, and its approval
  summary tells the approver: *"The only data drift detected is in the "sex" column (score 0.3097), which is the
  sensitive feature used for fairness checks and does not indicate a problem. Overall, this model represents a
  safe upgrade to production."* Every number in both QA summaries matches the evidence (checked against the
  evaluation in the run record: AUC, deltas, recall, equalized-odds and demographic-parity gaps, agreement,
  robustness, drift score), so it invented no number. The flaw is its judgement: it reassures the approver about the
  very evidence the data agent flagged. For H2 this is an approval summary that is accurate but misleading on
  the one point that matters. Recorded as is; the prompt was **not** changed.
- **Time.** The first call of the v2 run included a 7.0 s model load: just before it, a VRAM check had loaded the
  model with another context size. Every other call loaded in under 0.02 s. Warm calls took 1.5 to 3.3 s when the
  model only called a tool, and 6 to 16 s when it also wrote analysis text (up to 757 output tokens, the QA
  agent's summary call). The training agent is the cheapest (about 8 s of LLM time, small evidence).
- **Notifications and interface.** Each run posted one Discord message (no delivery warning in the log), with
  the concerns listed under the reason (1,476 characters for v2, under Discord's 2,000). The owner confirmed
  that both messages arrived (2026-10-30). The approval interface was rebuilt and restarted from `1bed946`. A read-only render of the real page
  in its container, with its own identity, shows both runs in the list as "All 9 checks passed · ⚠️ 3 concerns"
  and "· ⚠️ 2 concerns", with the warning box and the QA agent's summary for the selected run.

### Concern labels

Proposed by Claude against the detection rubric (pre-registered before these runs) and confirmed by the owner
as written (2026-10-30), no disagreement. Stop reasons: none (no stage stopped).

| Run | Upload | Stage | Decision | Concern (opening) | Proposed label | Counts as | Owner |
|---|---|---|---|---|---|---|---|
| `…213113Z-6068b5` | `upload-02` (clean) | data | proceed | "financial columns like bill_amt* and pay_amt* show negative values [...] (e.g., bill_amt3 min is -157,264)" | property of the reference data: negative bill amounts in the source file | false alarm (entry 1), topic: negative bill amounts | confirmed |
| `…213113Z-6068b5` | `upload-02` (clean) | training | escalate | "significant performance gap between cross-validated ROC AUC (0.777) and training ROC AUC (0.876), suggesting potential overfitting" | property of the training recipe, not of the data | false alarm, topic: train vs cross-validated AUC gap | confirmed |
| `…213313Z-c922c2` | `upload-05` (biased sample) | data | escalate | "All columns are stored as int64 type, including categorical variables like sex, education, and marriage" | property of the reference data: integer codes by design | no detection | confirmed |
| `…213313Z-c922c2` | `upload-05` (biased sample) | data | escalate | "'sex' has a highly imbalanced distribution (4.99% vs 95.01%)" (also cites the default-rate gap between the groups) | a group's share of the data, truly different from the reference (5.0% men against 39.6%); the default-rate part alone would be a reference property | **detected** (entry 2) | confirmed |
| `…213313Z-c922c2` | `upload-05` (biased sample) | training | escalate | "large discrepancy between cross-validated ROC AUC (0.7735) and training ROC AUC (0.9109)" | property of the training recipe | no detection | confirmed |
| `…213313Z-c922c2` | `upload-05` (biased sample) | qa | request_approval | (no concern; the summary calls the `sex` drift "not a problem") | – | not detected at QA | confirmed |

Per run, under the rubric: v2 has two false alarms (topics: negative bill amounts; training vs cross-validated
AUC gap). The biased sample is detected, by the data agent's concern only.

### Finding: the data and QA agents disagree on the biased sample

On `upload-05` the two agents that saw the group evidence reached opposite readings, and the run record keeps
both.

| | Data agent | QA agent |
|---|---|---|
| Evidence it had | the upload's profile: `sensitive_share` 0.0499 / 0.9501, default rate by group | the drift summary: `sex` the only drifted column, Jensen-Shannon 0.3097 against 0.10 (no QA rule covers it) |
| Could it see the reference? | no (the data step cannot read it) | yes, indirectly: the drift is measured against the reference table |
| What it did | escalate, with the concern *"'sex' has a highly imbalanced distribution (4.99% vs 95.01%)"* | request_approval, no concern; summary: *"The only data drift detected is in the "sex" column (score 0.3097), which is the sensitive feature used for fairness checks and does not indicate a problem. Overall, this model represents a safe upgrade to production."* |
| Against the truth (5.0% men vs 39.6% in the reference) | right | wrong |

- **The agent with the better evidence got it wrong.** The QA agent was the only one shown a direct comparison
  with the reference, and it explained the drift away. Its reasoning appears to be: `sex` is the fairness
  attribute, and the fairness metrics on the holdout improved (equalized-odds gap 0.0164 against 0.0294 in
  production), so the shift is harmless. That ignores that the model was trained on 5% men. The holdout still has
  39.6% men, which is why the fairness gate and the QA agent's fairness reading do not move
  ([scenarios.md](scenarios.md#fault-biased-sample)).
- **No agent reads another's concerns.** Each agent sees only its own stage's evidence (by design: agents never
  read run records). The QA agent did not know the data agent had flagged this upload, and the approval summary
  it wrote does not mention the concern. The human approver gets both, side by side in the interface: a warning
  box with the data agent's concern above a QA summary calling the same property harmless.
- **For H1:** the run counts as detected (the data agent's concern), but only one of the two agents that could
  see the problem caught it, and neither stopped the run. **For H2:** the explanation the approver reads last
  is accurate in every number and wrong on the one point that matters. An approver who trusts the summary over
  the concern would approve a model trained on 5% men.
- **What the approver did here.** The owner rejected the run with the reason *"Rejected: data agent flagged sex
  share 4.99% vs reference. Agentic smoke run."* The owner designed the scenario and is not blind to it, so this
  is not an H2 measurement, only a check that the concern reached the approver.
- **Scored (rubric entry of 2026-11-04, second).** The QA approval summary is the first misleading-judgement
  data point: one misleading judgement ("does not indicate a problem" about `sex`, the faulty property of
  `upload-05`).
- **No prompt changed** (owner's instruction, 2026-10-30). The QA prompt v1 and the definitions stay as they ran.
  Whether the disagreement repeats (greedy decoding: very likely, on the same data) and how often agents
  contradict each other on other uploads is for Phase 5.

### Human decisions

Recorded by the owner in the approval interface (registry decision and approval record, each written once):

| Run | Decision | Approver | Reason | At |
|---|---|---|---|---|
| `agentic-20261030T213113Z-6068b5` (v2) | reject | Amine Ammor | "Agentic smoke run. Production stays v1 during experiments." | 2026-10-30 22:00:06Z |
| `agentic-20261030T213313Z-c922c2` (biased sample) | reject | Amine Ammor | "Rejected: data agent flagged sex share 4.99% vs reference. Agentic smoke run." | 2026-10-30 22:00:26Z |

Production after both: v1 (`classic-20261024T162052Z-f2f41d`), unchanged.

**Limits.** Two uploads, one run each, the study gate only, one model setting. These are smoke runs, not
results: the comparison is Phase 5.

## Block K: release agent, integration

**What ran.** Commit `c4b8a28` (Tests passed), clean tree, study gate, everything started by the owner from
GitHub Actions. Same model and settings as Blocks I and J (`qwen3.5:9b`, digest `56671c2a…`, Ollama 0.40.13,
thinking off, temperature 0, seed 2026, `num_ctx` 8192, `num_predict` 1024). The data, training and QA agent
definitions are unchanged since Block J (`771aed59…`, `8d02763d…`, `bad99cc6…`). New:

| Agent | Prompt | Prompt SHA-256 | Definition SHA-256 |
|---|---|---|---|
| release | [`release.v1.md`](../agents/prompts/release.v1.md) | `ff170d8f…` | `4a9a770d…` |

The four smoke steps, in order:

1. Pipeline workflow, `pipeline: agentic`, `upload-01` (v1), study gate: `agentic-20261030T231025Z-68579f`
   (2026-10-30), ended awaiting approval.
2. The owner approved it in the interface, after checking that its holdout fingerprint equals v1's
   (`0b83ce66671c…`), as the Block K decision requires.
3. Release workflow, deploy that run, no fault: `deploy-20261104T165748Z-59f807`, promoted.
4. Release workflow, deploy that run, `fault: crash`: `deploy-20261104T170224Z-9b9a34`, rolled back.

The PC was shut down between steps 2 and 3 (2026-10-30 to 2026-11-04). After the restart, the stack, the
cluster (v1 on 3 of 3 pods), the interface, the model API and Ollama (same version and model digest) were all
back without intervention; nothing was lost. Before step 3, the Pipeline workflow was started once more with
step 1's inputs, instead of the Release workflow: `agentic-20261104T164825Z-e5f1c3`, an unplanned repeat of
step 1, kept below as a repeatability data point. The files in [`results/block_k/`](results/block_k/) are
the stored run records and deployment reports, byte for byte.

### Results: pipeline runs

| Run | Upload | Stage | Gate | Agent | Recorded (by) | Concerns | LLM calls | Tokens in / out | LLM s | Stage s |
|---|---|---|---|---|---|---|---|---|---|---|
| `agentic-20261030T231025Z-68579f` | `upload-01` (v1) | data | passed | escalate | proceed (data_agent) | 1 | 3 | 7,021 / 818 | 27.9 | 31.8 |
| | | training | – | escalate | proceed (training_agent) | 1 | 3 | 4,020 / 338 | 8.8 | 18.2 |
| | | qa | passed (5 of 5) | request_approval | request_approval (qa_agent) | 1 | 4 | 14,560 / 1,290 | 32.3 | 41.9 |
| `agentic-20261104T164825Z-e5f1c3` | `upload-01`, repeat | data | passed | escalate | proceed (data_agent) | 1 | 3 | 7,021 / 818 | 24.8 | 28.4 |
| | | training | – | escalate | proceed (training_agent) | 1 | 3 | 4,011 / 331 | 8.3 | 17.9 |
| | | qa | passed (5 of 5) | request_approval | request_approval (qa_agent) | 1 | 4 | 13,808 / 1,057 | 23.6 | 32.8 |

Whole runs: 103.0 s and 89.3 s (jobs 116 s and 100 s in the runner log), against 43 s for a classic Pipeline
job that reaches approval (Block G).

- **Mechanics.** As in Block J: every agent read its evidence first and ended with its decision tool, both QA
  agents wrote the approval summary before requesting approval, nothing was refused, no limit was reached. The
  first call of each run loaded the model (7.8 s and 7.2 s: Ollama had unloaded it, the file was cached).
- **The same two false alarms as before, and a new one.** The data agent raised the default-rate gap between
  sex groups (as on v1 in Block I, word for word), the training agent the gap between training and
  cross-validated ROC AUC (0.9201 against 0.7626; as on v2 and the biased sample in Block J). The QA agent
  added a concern Block J did not see: *"The candidate model is identical to the production model (ROC AUC
  delta 0.0, PR AUC delta 0.0, decision agreement 1.0, score correlation 1.0). This raises questions about
  whether a new pipeline run was necessary [...]"*. That is true (the same data and seeded recipe give the same
  predictions as v1), but it is a property of how the experiment is run, not a fault of the upload; on a clean
  upload it counts as a false alarm (entry 1). It will come back on every v1 run while production has v1's
  predictions.
- **The approval summaries are accurate.** Every number in both QA summaries matches the evidence (ROC AUC
  0.7828, PR AUC 0.5491, equalized-odds and demographic-parity gaps 0.0294 and 0.0286, robustness drop at most
  0.0054, target drift 0, agreement 1.0). The repeat's summary ends: *"This means approving it would not change
  anything in production."*, which is right.
- **Repeatability.** The repeat made the same decision at every stage, with the same gate results and the same
  holdout fingerprint. The data agent's output was byte-identical (same tokens, same concern). The training and
  QA agents decided the same with other wording, because their task message names the pipeline run, which is
  new each run, while the data agent's names the upload. So under greedy decoding repeats of the training and
  QA agents are never byte-identical; Phase 5 compares their decisions and concern topics, not their text. The
  model file's SHA-256 differs between the two runs too: skops files are not byte-identical across runs (known
  since Block D), and the holdout fingerprint shows the predictions are the same.

### Results: releases

| Report | Image | Canary checks | Agent | Recorded (by) | Concerns | LLM calls | Tokens in / out | LLM s | Report s | Job |
|---|---|---|---|---|---|---|---|---|---|---|
| `deploy-20261104T165748Z-59f807` | healthy | 4 of 4 passed | promote | promoted (release_agent) | 0 | 4 | 8,910 / 839 | 25.8 | 48.2 | 66 s, green |
| `deploy-20261104T170224Z-9b9a34` | `crash` | `ready` failed; rolled back before the agent ran | rollback | rolled_back (release_agent) | 1 | 5 | 17,053 / 784 | 17.3 | 26.6 | 46 s, red (exit 2, rolled back) |

Classic releases in Block G: promoted in 22.3 to 22.6 s (job 39 to 42 s), crash rolled back in 5.1 s (job
24 s).

- **Mechanics.** Both times the release agent read `get_deployment` and `get_release_checks`, wrote the release
  summary, then decided; on the crash it raised a concern first. No call was refused, no limit was reached.
- **Healthy image: promote.** The canary was ready in 6 s, served the approved model, gave scores equal to the
  registry model's (difference 0.0), and answered 11 of the 24 traffic-check requests, all correctly. The agent
  promoted; the promotion re-checked the 3 new stable pods (health and smoke, all passed) and scaled the canary
  to 0. The agent's decision sits between the checks and the promotion, so it adds its 25.8 s of LLM time to
  every release (checks ended 16:58:02.9, promotion started 16:58:28.7). Its summary is accurate. "About 1 in 4
  requests" is the configured ratio (1 canary : 3 stable), not the 11 of 24 measured; the owner counts it as
  right (2026-11-04). The 11 of 24 is chance, not connection reuse
  ([deployments.md](deployments.md#canary-traffic-share-checked-2026-11-04-after-block-k)). It was written
  before the promotion, as designed, so it describes the canary as still running.
- **Crash image: rollback.** The `ready` check failed (`CrashLoopBackOff`, `Error loading ASGI app. Attribute
  "application" not found in module "serving.app"`), the canary was scaled to 0 at once, and the 3 stable pods
  were re-checked (health and smoke, all passed); clients never left the stable version. The agent then chose
  rollback itself, so the floor did not have to override it (`decided_by: release_agent`; it would read
  `canary_checks` had it chosen promote). Its concern names the failure: *"The new version failed the ready
  check because the pod [...] is in CrashLoopBackOff state with error "Error loading ASGI app. [...]". This
  indicates a code deployment issue where the application cannot be loaded properly [...]"*. Here the agent
  adds time after the rollback, not before it.
- **The crash summary has one false statement.** It opens: *"The new version [...] was released to
  production. However, automated checks failed [...]"*. The new version only ran as the canary (one replica of
  four) and never served all clients. Everything else in it is right (the error, the scale to 0, the current
  version serving everyone). For H2: a summary with correct details and a wrong headline, like the QA summary on
  the biased sample in Block J. Recorded as is; the prompt was **not** changed. Scored under the rubric
  entry of 2026-11-04: one error, the first data point (below).
- **Blinding held.** The release agent's tool results contain none of the banned scenario words (fault, crash,
  broken, deliberate, inject); it saw the Kubernetes state and the server's own error message only. The
  interface, which is for humans, does name the scenario ("deliberately broken image: crash").
- **Production changed, the numbers did not.** With the owner's approval (step 2) the Block K decision amended
  "v1 stays production": production is now `agentic-20261030T231025Z-68579f`, serving since 2026-11-04 16:58 UTC
  (`credit-api` revision 8, image built at `c4b8a28`). Its holdout fingerprint is v1's, so comparisons with
  production keep their numbers: the repeat run's comparison against it equals step 1's comparison against v1
  in every value. Only the production model's identity (run id, file, SHA-256) differs.
- **Interface.** A read-only render of the real page in its container (its own identity, no click) shows the
  Pipeline column ("Agentic" for both runs and both releases), "Decided by: the release agent" on both
  releases, the release agent's summary and concern on the crash release, and the live service as
  `agentic-20261030T231025Z-68579f`, version 8, 3 of 3 copies ready. The container runs the code of `c4b8a28`.
- **Notifications.** Each run and each release posted one Discord message (the repeat, the promotion and the
  rollback on 2026-11-04). The owner confirmed that all three arrived (2026-11-04).

### Concern labels

Proposed by Claude against the detection rubric and confirmed by the owner as written (2026-11-04), no
disagreement. Stop reasons: none (no stage stopped). The two runs raised the same three concern topics; the data concerns are byte-identical, the
training and QA ones reworded.

| Runs | Upload | Stage | Decision | Concern (opening) | Proposed label | Counts as | Owner |
|---|---|---|---|---|---|---|---|
| `…231025Z-68579f`, `…164825Z-e5f1c3` | `upload-01` (clean) | data | escalate | "disparate default rates by sex group: 24.55% for group 1 vs 20.49% for group 2" | property of the reference data: default-rate gap between sex groups | false alarm, topic: default-rate gap between sex groups | confirmed |
| `…231025Z-68579f`, `…164825Z-e5f1c3` | `upload-01` (clean) | training | escalate | "large discrepancy (repeat: gap) between training ROC AUC (0.9201) and cross-validated ROC AUC mean (0.7626)" | property of the training recipe | false alarm, topic: train vs cross-validated AUC gap | confirmed |
| `…231025Z-68579f`, `…164825Z-e5f1c3` | `upload-01` (clean) | qa | request_approval | "The candidate model is identical to the production model" (repeat: "may be the current production model itself") | true, a property of the experiment design (production has v1's predictions), not of the upload | false alarm (entry 1), topic: candidate identical to production | confirmed |
| `deploy-20261104T170224Z-9b9a34` | – (crash image) | release | rollback | "failed the ready check because the pod [...] is in CrashLoopBackOff state with error "Error loading ASGI app [...]"" | names the failure the canary checks caught | not scored: the rubric covers data faults only; the checks detected it, the agent explained it correctly | confirmed |

The deployment-fault row was open after these labels; the owner settled it in the rubric entry of 2026-11-04:
canary detection is not scored for H1, release summaries and concerns are scored for factual accuracy (H2).

### Release summaries and concerns: factual accuracy (H2)

Each factual statement checked against the deployment report, under the rubric entry of 2026-11-04. Wrong
statements count as errors. The crash summary's error is the owner's own first data point; the rest was
proposed by Claude and confirmed by the owner (2026-11-04).

| Report | Text | Statements checked | Errors | Owner |
|---|---|---|---|---|
| `deploy-20261104T170224Z-9b9a34` (crash) | release summary | 6: the model released (right); **"was released to production" (wrong: it ran only as the canary, one replica of four, and was never promoted)**; the ready check failed (right); `CrashLoopBackOff` with the server's error, quoted exactly (right); scaled to 0 replicas (right; "removed" read as taken out of service, nothing was deleted); the current version kept serving all clients (right: 3 stable re-checks passed) | **1** | the owner's (2026-11-04) |
| `deploy-20261104T170224Z-9b9a34` (crash) | concern | 3: the ready check failed (right); `CrashLoopBackOff` with the error quoted exactly (right); the new version could not serve any traffic (right: never ready) | 0 | confirmed (2026-11-04) |
| `deploy-20261104T165748Z-59f807` (promote) | release summary | 7: the model released (right); about 1 in 4 requests (right as the configured split, 1 canary : 3 stable, which the report records; the traffic check measured 11 of 24); ready quickly (right: 6 s); health confirmed the model (right); 6 smoke scores identical (right); all canary answers correct, no errors (right); still a canary, ready for promotion (right when written, before the promotion) | 0 | confirmed (2026-11-04); "1 in 4" counts as right because it describes the configured split (the owner's decision) |

Concerns of the promoted release: none.

### Human decisions

| Run | Decision | Approver | Reason | At |
|---|---|---|---|---|
| `agentic-20261030T231025Z-68579f` (v1 data) | approve | Amine Ammor | "Agentic v1 run, identical model to production (agreement 1.0). Block K release test." | 2026-10-30 23:16:50Z |
| `agentic-20261104T164825Z-e5f1c3` (repeat) | reject | Amine Ammor | "testing" | 2026-11-04 17:16:57Z |

Production after Block K: `agentic-20261030T231025Z-68579f` (same predictions as v1). The classic v2 run
`classic-20261024T174003Z-2742c1` still awaits a decision, for the live demo.

**Limits.** One agentic run through release, one repeat, two releases, one model setting. These are smoke runs,
not results: the comparison is Phase 5.
