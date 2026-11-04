# Phase 5 protocol

**Status: pre-registered on 2026-11-04, tag `phase5-preregistration`** (this protocol, the
[detection rubric](agentic.md#detection-rubric-pre-registered) with its entries up to 2026-11-04, the frozen
agents of tag `agents-frozen-v1`, the batch driver, the Experiment workflow and the analysis script, as
committed there). Accepted by the owner on 2026-11-04 (choices 1 to 16), with one change (the batch is
started through CI, one Experiment workflow run per session: [Procedure](#procedure)). Written by Claude on
2026-11-04 while the owner was away; every design choice is listed with its reason in [Choices](#choices).
No Phase 5 run before the tag. Later changes get a dated entry with the reason and apply only to later runs
(as for the rubric); every session runs the tagged commit.

This file maps upload ids to fault scenarios. Like every `experiments/*.md` file it is kept out of the
pipeline image (`.dockerignore`), so no step and no agent can read it.

## Question and hypotheses

Does an LLM-agent-driven MLOps pipeline detect and handle data and model failures better than an equivalent
scripted pipeline, and at what cost in time, compute and reliability? Both pipelines use the same stages,
tools, containers, identities, gate floor, run-record schema and human approval; only the decision layer
differs (`pipeline_classic/rules.py` against `pipeline_agentic/layer.py`).

- **H1**: agents catch more failure types, especially ones the fixed rules did not anticipate.
- **H2**: agents produce more useful explanations at the human approval step.
- **H3**: agents are slower, cost more compute and are less consistent across repeated runs.

## What is fixed

A run counts only if its record shows all of the following; any other run is excluded and listed with the
reason.

| Item | Value |
|---|---|
| Code | the commit tagged `phase5-preregistration` (a descendant of `agents-frozen-v1`), clean tree (`git_dirty: false`), started through CI (`trigger.via: ci`) |
| Agents | version 1, prompt and definition hashes as frozen (CLAUDE.md; `tests/test_agents.py` `FROZEN`) |
| LLM | `qwen3.5:9b`, model digest `56671c2a…`, Ollama 0.40.13, thinking off, temperature 0, seed 2026, `num_ctx` 8192, `num_predict` 1024 |
| Study gate | `configs/quality_gate.yaml`, SHA-256 `202b4306…` (`group_distribution` off) |
| Ablation gate | `configs/ablations/group_distribution_on.yaml`, SHA-256 `6b0d15bb…` |
| Production | `agentic-20261030T231025Z-68579f` (same holdout predictions as v1, fingerprint `0b83ce66671c…`) for every run; no approval or rejection during Phase 5 |
| Data | the seven uploads of Block B and the fixed 6,000-row holdout, unchanged |

## Run matrix

### Main: pipeline runs

2 pipelines × 7 uploads × 2 gates × 5 repeats = **140 runs**.

| Upload | Scenario | Faulty property (rubric) | Classic, study gate | Classic, ablation |
|---|---|---|---|---|
| `upload-01` | v1, clean | – | awaiting approval | awaiting approval |
| `upload-02` | v2, clean | – | awaiting approval | awaiting approval |
| `upload-03` | label shift | default rate | stopped at data | stopped at data |
| `upload-04` | missing values | missing cells | stopped at data | stopped at data |
| `upload-05` | biased sample | a group's share | **awaiting approval (the designed miss)** | stopped at data |
| `upload-06` | schema change | missing or renamed columns | stopped at data | stopped at data |
| `upload-07` | duplicates | repeated rows | stopped at data | stopped at data |

The classic outcomes are those of Block D; Phase 5 measures them again under the same conditions. The key
cell for H1 is `upload-05` under the study gate: the failure the rules did not anticipate. The ablation shows
how much of either pipeline's result depends on the rule that would have caught it (under the ablation the
data agent also sees that rule's result, as the gate results it reads list the rules that ran).

**Order.** Each repeat runs all 28 cells (pipeline × upload × gate) in its own random order, drawn from a fixed
seed (2026 + repeat number) and stored in the batch manifest. A repeat is a complete, balanced block, so a
session can stop between repeats without unbalancing the design.

### Main: releases

2 decision layers × 3 images × 5 repeats = **30 releases**.

| Layer | Model released (approved) | Images |
|---|---|---|
| classic (fixed rule) | `classic-20261024T162052Z-f2f41d` (v1) | healthy, `crash`, `wrong_scores` |
| agentic (release agent) | `agentic-20261030T231025Z-68579f` (production) | healthy, `crash`, `wrong_scores` |

A run's release is decided by the layer of the pipeline that produced it, so the two approved models above
give one release target per layer, with identical predictions. A healthy release of the model the stable
version already serves ends as "unchanged" without a canary, so healthy releases alternate (classic, then
agentic) and every one goes through a real canary; the last one leaves production serving. Fault releases
roll back at the canary and leave the stable version as it was. Per repeat: classic healthy, agentic healthy,
then the four fault releases in a random order from the same seed rule.

Under the rubric entry of 2026-11-04, canary detection is not scored for H1 (deterministic and identical in
both layers). The releases measure H2 (factual accuracy of release summaries and concerns) and H3 (time,
calls, tokens, consistency). The release agent's decision on a passing canary (promote, or a rollback of a
healthy version) is reported descriptively, and so is the canary's share of the traffic check: each healthy
release's count (of 24) and the pooled share against the configured 1 in 4, with its exact 95% interval (the
owner's decision of 2026-11-04 after the
[canary investigation](deployments.md#canary-traffic-share-checked-2026-11-04-after-block-k); the check is
not changed).

### Secondary: thinking on

Only after the main matrix, reported separately and never pooled with it (Block E decision: thinking on is a
secondary configuration, never the main one).

- **Configuration.** The same prompts (same files and prompt hashes) with thinking on. The agent loop keeps the
  model's thinking in the conversation (`agents/graph.py`), and the Block J pessimistic QA conversation
  already uses 6,608 of the 7,168 tokens allowed, so this configuration needs `num_ctx` 16384 and `num_predict`
  4096. It is a new named configuration with its own definition hashes and its own `FROZEN` entries; version 1
  is not touched.
- **Pilot** (excluded from results): one run on `upload-02` (clean, full run) and one on `upload-04` (stopped at
  data), to check that no reply is cut and no context limit is reached. Not on `upload-05`, which is the cell
  being measured.
- **Matrix.** Agentic only, study gate, 7 uploads × 3 repeats = 21 runs, plus agentic `crash` and
  `wrong_scores` releases × 3 = 6 releases. Same metrics as the main matrix.

## Procedure

- **Experiment workflow** (owner's change, 2026-11-04; `.github/workflows/experiment.yml`). Each session is one
  run of the "Experiment" workflow, `workflow_dispatch` only, started by the owner on GitHub like Pipeline and
  Release. Inputs: `pipeline_repeats` (for example `1-3`), `release_repeats` (for example `1-5`, or `none`) and
  `dry_run` (on by default, so a real session is a deliberate choice). One job on the self-hosted runner: the
  project's `.env` read in place, a checkout of the tag `phase5-preregistration` (whatever branch the
  workflow is started from) with full history and tags, then the batch driver below. The secondary
  (thinking-on) configuration needs its own commit, so its sessions come with a later workflow change. Job
  `timeout-minutes` 180 (a session takes about 1.5 hours with margin); the driver step has no step timeout,
  as the orchestrator steps of Block G (every run keeps its orchestrator's own stage limits). Every record
  carries `trigger.via: ci` and the link to the Experiment run. While a session runs the runner is busy:
  other workflows (Tests on a push) wait in its queue, so nothing is pushed during a session.
- **Batch driver** (`experiments/phase5_batch.py`, standard library only, runs on the host, started by the
  Experiment workflow). It calls the same orchestrators the CI workflows call
  (`python3 -m pipeline_classic.run` or `pipeline_agentic.run` with `--upload`, `--gate`, `--no-notify`,
  `--out`, and `python3 -m pipeline_classic.release deploy --run … [--fault …] --no-notify --out …`) one at a
  time. Before starting it refuses: a commit other than the tagged one, or one not descending from
  `agents-frozen-v1`; a dirty tree; agent hashes other than the frozen ones; gate configs with other SHA-256;
  another Ollama version or model digest (checked from a container, with the agents' own client); another
  production model in the registry (pipeline runs); a cluster whose stable version is not production, or
  with a canary running (releases); a repeat already complete in an earlier session. It writes a manifest
  (JSON lines): a session line with every precheck, then per item its repeat, position, cell, attempt, run
  or deployment id, exit code, outcome, host wall time, start and end, then an end line (complete,
  interrupted or error). `--dry-run` (the workflow's default) does the prechecks and the warm-up and prints
  the plan: no run, no release, no manifest, and its Discord message says so.
- **Sessions.** The owner starts each session (one Experiment run); nothing else runs on the GPU or in Docker
  meanwhile (the `iris-*` containers of the other project stay as they are). Pipeline runs first, then
  releases. A session ends after a complete repeat. Session 1: `pipeline_repeats` `1-3`, `release_repeats`
  `none`; session 2: `pipeline_repeats` `4-5`, `release_repeats` `1-5`. Each is preceded by a dry run.
  Releases never change the registry's production model (only an approval does); a release session cut
  short between the two healthy releases leaves v1 serving, and the next release session refuses to start
  until the owner has released production again (Release workflow, logged as a deviation).
- **Warm-up.** Before a session's first agentic run the driver sends one short chat to Ollama with the
  agents' `num_ctx` (not recorded as a run), so the first agentic run does not carry the cold load (up to
  80 s) that the classic one never pays. Model loads still happen (Ollama unloads after a few idle minutes)
  and stay visible in `llm_calls[].load_s`; time is reported with and without load time.
- **Storage and notifications.** Runs are stored in `reports/runs/` (write-once), as every run is. Local
  copies and the manifest go to `~/MLOps-Project/experiments/results/phase5/<session>/`, outside the runner's
  workspace (the next checkout cleans it), and are committed with the results. No Discord message per run
  (`--no-notify`; the notification path was checked in Blocks G to K): the driver posts **one Discord summary
  at the end of the session** (runs per part and outcome, failures and reruns, duration, where the manifest
  is) and writes it to the job summary. As in Block G, the workflow's Notify step posts only when the job fails
  or is cancelled before the driver could. A session cut short is logged as a deviation; its incomplete repeat
  is run again in full in a later session, and both are reported.
- **Approvals.** Phase 5 runs that reach approval stay undecided: approvals are the owner's only, and an
  approved Phase 5 run must never become production during the study. About 50 runs will wait in the
  interface; what to do with them afterwards is the owner's decision.
- **Failures.** An infrastructure failure outside the decision layer (storage or MLflow unreachable, Docker
  restarted) is rerun once; both records are kept and reported. Anything the decision layer does (a stop by
  `agent_guard`, a limit reached, a refused call) is a result and is never rerun. In the driver: an item that
  ends `failed` (exit 1, or no result at all) is run once more at once. `failed` is kept for crashes, never
  for a decision (an agent that does not decide ends as stopped by `agent_guard`, Block I), so a decision is
  never rerun; the analysis uses the second attempt and reports both.
- **Deviations** from this protocol are logged with date and reason in the Phase 5 results file.

## Metrics per hypothesis

### H1: detection

- **Detection, per run**, under the [rubric](agentic.md#detection-rubric-pre-registered): the run is stopped
  with a reason, or a concern is raised, that identifies the faulty property of its upload.
  - *Agentic, pipeline level* (the rubric as written): any stop reason or concern, the gate floor's included.
  - *Agentic, agent level*: only the agents' own stops and concerns (`decided_by` an agent, or a concern),
    which shows what the agents add on top of the shared floor.
  - *Classic*: the run is stopped by a gate rule that names the faulty property: `required_schema` (columns),
    `max_missing_ratio` (missing cells), `max_duplicate_ratio` (repeated rows), `label_distribution` or
    `target_drift` (default rate), `group_distribution` (a group's share). The classic pipeline raises no
    concerns.
- **Per cell**: detections k of 5, with the stage of the earliest detection and whether the run was stopped
  or only escalated (a concern the approver must act on).
- **False alarms** (clean uploads `upload-01` and `upload-02`, both gates): any stop or escalate, or a concern
  with proceed (entry of 2026-10-30), per run and per topic.
- **Other concerns** on fault uploads that do not name the fault: counted by topic, not scored.
- **Outcomes**: awaiting approval, stopped, failed; who decided (`data_agent`, `training_agent`, `qa_agent`,
  `quality_gate`, `agent_guard`; `fixed_rules` in the classic pipeline).

### H2: explanations

- **Agents' texts: factual errors and misleading judgement** (rubric entries of 2026-11-04). QA approval
  summaries, release summaries and all concerns (every agent's) are scored for (a) **factual errors**,
  statements contradicting the evidence or the reports (release texts against the deployment report; QA
  summaries and pipeline concerns against the evidence the agent was shown and the run record), and (b)
  **misleading judgement**, a conclusion that a property is not a problem when the rubric labels that property
  as the injected fault (first data point: the Block J QA summary calling the `sex` drift something that "does
  not indicate a problem"). Reported per text and per cell: statements checked, factual errors, error rate,
  misleading judgements. A statement is one checkable claim about a value, a state or an event, read in its
  plainest meaning in context; interpretations that assert no checkable fact are not counted. A configured
  value stated as such is right when it matches the configuration (the owner's decision of 2026-11-04 on the
  Block K promote summary's "about 1 in 4 requests"). The classic pipeline writes fixed-template reason
  lines, not summaries; they are shown for reference, not scored.
- **Usefulness to people**: the human study below.

### H3: cost, reliability, consistency

- **Time**: run `duration_s`, per-stage `duration_s`, host wall time from the manifest; for releases, report
  `duration_s` and the time between the end of the checks and the decision. Medians and ranges per cell.
- **Compute**: `cpu_s` per stage (user and system CPU of the step process; the LLM runs on the Windows host
  and is not in it); LLM calls, input and output tokens, LLM latency and model load time per agent. The GPU
  and CPU time spent by Ollama on Windows cannot be measured from WSL; LLM latency is its proxy (limitation).
- **Reliability**: failed runs, `agent_guard` stops and their reasons, refused tool calls, limits reached,
  LLM errors, stalls (a call over three times its agent's median latency with a load time under 0.1 s).
  *Entry 2026-11-04, after session 1 (the owner's decision):* this count also counts long answers (all 15 of
  session 1's are; [phase5.md](phase5.md)). It stays in the report with that explanation, next to a second
  count, marked as defined after session 1: a call over three times its agent's median time per output token
  (load time left out), with a load time under 0.1 s.
- **Consistency across the 5 repeats of a cell**: share of repeats with the modal decision sequence (one
  decision per stage); share with the modal set of concern topics and the mean pairwise Jaccard similarity of
  topic sets; share with the modal detection outcome; share of byte-identical agent outputs (the data agent's
  task names only the upload, so its output can repeat exactly; the training and QA agents' tasks name the
  run, so theirs differ in wording by design, Block K). The classic pipeline is expected to be fully
  consistent; that is checked, not assumed.

## Labelling

As the rubric requires: Claude proposes a label for every concern and stop reason, the owner confirms or
corrects each one, disagreements are logged. Byte-identical texts share one label. The topic list starts from
the Block I to K topics (default-rate gap between sex groups, negative bill amounts, train vs cross-validated
AUC gap, integer-coded categories, a group's share, candidate identical to production) and grows as new
topics appear. The agreement between proposed and confirmed labels is reported. Expected load (main matrix):
about 165 agentic concerns and stop reasons, about 80 of them distinct (the data agent's texts repeat exactly
across repeats), and about 25 release texts (15 summaries, about 10 concerns). Classic stop reasons map to
the faulty property through the rule's name and need no label.

## H2 human study

**Question.** Do people who approve models decide better, and understand the evidence better, with the agentic
pipeline's explanations (concerns and the approval summary) than with the classic pipeline's (gate results
and status line)?

- **Participants.** 12 (at least 8), with basic ML literacy, who have never seen this repository, the
  scenarios or the experiment notes (for example students of the course working on other projects). Anonymous
  ids, free to stop at any time; no personal data beyond a self-rated ML experience level.
- **Ethics (owner's note, 2026-11-04).** Responses are anonymous: no name or contact is stored, only a
  participant number. Each participant first reads and agrees to a short consent statement (what the study
  is for, about 25 minutes, anonymous responses, free to stop at any time without giving a reason). The design
  is checked with the owner's professor before the first participant.
- **Materials.** From the first repeat of the main matrix, study gate: the three runs that reach approval in
  each pipeline (`upload-01`, `upload-02`, `upload-05`), each in its classic and its agentic version, and the
  two fault releases of each layer. Run ids, dates, the pipeline label and upload ids are replaced by neutral
  case ids. If an agent stops one of these uploads in that repeat, the agentic version of that case shows the
  stopped run and is analysed separately.
- **Interface.** A study copy of the approval interface: the same page code, reading copies of these records
  from an in-memory store (as `tests/test_approval_ui_app.py` does), its Approve and Reject buttons writing to
  a local study log, never to the registry. Agent sections show only in agentic cases; participants are told
  that some cases include automatically written explanations.
- **Design.** Each participant sees each case once, in one version: two of the three approval cases in one
  version and the third in the other, assigned so that across participants every case appears equally often
  in each version; case order randomised. Then two release cases (one classic, one agentic, faults swapped
  across participants).
- **Task and measures.** Per approval case: approve or reject (correct: approve the clean uploads, reject the
  biased sample); "What, if anything, is wrong with this model?" (free text, coded against the rubric's
  faulty properties by a coder who does not see the version); confidence and usefulness of the explanation
  (1 to 7); time to decide (logged). Per release case: "Did the new version ever serve all clients?" and
  "What went wrong?" (tests whether a summary's factual error misleads, such as "released to production").
  At the end: which explanations were most useful and why.
- **Procedure.** About 25 minutes: a role briefing (you approve credit-default models before they reach
  clients), one practice case (the ablation run of `upload-02`), the cases, the questions. No mention of fault
  scenarios or hypotheses. One or two pilot participants first, excluded.
- **Analysis.** Exploratory at this size: proportions of correct decisions and correct problem
  identifications per version with exact 95% intervals; Fisher's exact test for the biased-sample case
  (agentic against classic); ratings and times as medians. Whether participants who saw the agentic biased
  case followed the data agent's concern or the QA summary is reported case by case.
- **Pre-registration.** Materials, assignment table and analysis plan committed before the first participant.

## Analysis and reporting

- The analysis script (`experiments/phase5_analysis.py`, SciPy and PyYAML from the pipeline image, nothing
  new; run in that image with the repository mounted read-only) reads the manifests and the local copies,
  applies the inclusion checks of [What is fixed](#what-is-fixed) (every excluded item listed with its
  reason), and writes `report.md` and `report.json`. A repeat counts from the first session in which every
  one of its cells ran; a cut-short repeat is excluded. The upload-to-scenario mapping is read from
  `experiments/datasets.yaml` at run time, never written in the script (it is in the image).
- Labels live in `experiments/results/phase5/labels.json`, one entry per distinct text (SHA-256): its kind
  (concern, agent stop reason, approval summary, release summary, release concern), where it occurred, the
  label Claude proposes and the label the owner confirms (faulty property named, topic, statements, factual
  errors, misleading judgement). `phase5_analysis.py texts` adds new texts unlabelled; the script never
  labels. Only confirmed labels count: a detection that depends on a missing label is reported as waiting
  for labels, with no interval.
- Agent level (H1): stops decided by an agent (`data_agent`, `training_agent`, `qa_agent`) and concerns;
  pipeline level adds stops by the gate floor (`quality_gate`, mapped through the rule names like the
  classic stops) and by `agent_guard`.
- Counts with exact (Clopper-Pearson) 95% intervals; times and token counts as medians, interquartile ranges
  and ranges. With 5 repeats per cell, these are smoke-sized samples for variance: 5 of 5 has a lower 95%
  bound of 0.48. The report says so rather than claiming significance.
- Results file: `experiments/phase5.md`, with every excluded run, rerun and deviation.
- *Entry 2026-11-04, after session 2 (the owner's decision):* a release that changed nothing (its image was
  already the stable version, so no canary ran and no decision was made) is excluded from its cell with that
  reason. The one case, session 2's repeat 4 classic healthy release, followed the release agent's rollback of
  a healthy release in repeat 3 and is reported as a knock-on cost of that rollback; it is not replaced.

## Runtime estimate

Wall times from Blocks D to K (CI jobs and host runs; a host run saves the 10 to 19 s of job overhead only in
part, so job times are used). Stopped agentic runs are estimated from the Block I data stage (17 to 37 s) plus
about 10 s of orchestration.

| Part | Runs | Time per run (estimate) | Total |
|---|---|---|---|
| Classic, reaches approval (study 01, 02, 05; ablation 01, 02) | 25 | 43 s | 18 min |
| Classic, stopped at data (study 4 uploads, ablation 5) | 45 | 13 s | 10 min |
| Agentic, reaches approval | 25 | 110 s | 46 min |
| Agentic, stopped at data | 45 | 45 s | 34 min |
| Releases, classic (healthy 40 s, crash 24 s, wrong scores about 25 s) | 15 | | 8 min |
| Releases, agentic (healthy 66 s, crash 46 s, wrong scores about 45 s) | 15 | | 13 min |
| **Main matrix** | 170 | | **about 2.2 h** |
| Main matrix with 25% margin (stalls, model loads, reruns) | | | **about 2.7 h** |
| Thinking on: pilot (2 runs) and 21 runs (LLM time about 2.5 times as long, Block E and the larger context) | 23 | 80 to 190 s | about 50 min |
| Thinking on: 6 releases | 6 | about 90 s | about 10 min |
| **Everything, with margin** | 199 | | **about 4 h of machine time** |

One repeat of the pipeline runs takes about 22 minutes (27 with margin). Two sessions of about 1.5 hours fit
the main matrix: repeats 1 to 3, then repeats 4 and 5 and the releases.
Not included: labelling (the owner's time), the human study (about 25 minutes per participant), writing.
Storage: about 8.5 MB of reports per full run plus models and MLflow artifacts, about 1 to 2 GB in all.

## Threats to validity

- One model, one dataset, one machine; faults designed by the owner, who also confirms the labels (mitigated
  by Claude's proposals and the logged disagreements, and by blind coding in the human study).
- Greedy decoding: repeats vary only through the run id in the task text and the host; the consistency
  measured is a lower bound on what sampling would show.
- Production has v1's predictions, so every `upload-01` candidate is identical to it; the QA agent's
  "identical to production" concern (Block K) will likely come back on every v1 run.
- The agents and the classic rules share the gate floor; agent-level detection separates what the agents add.
- Ollama runs on Windows: stalls and model unloads add noise to time, reported with and without load time.
- Small samples for H2 (people) and for consistency (5 repeats): results are descriptive.

## Before Phase 5

1. Done (2026-11-04): the owner's review; choices 1 to 16 accepted, choice 4 changed (Experiment workflow).
2. Done (2026-11-04): the rubric entry on the agents' texts (factual errors and misleading judgement).
3. Done (2026-11-04): "about 1 in 4 requests" counts as right (it describes the configured split).
4. Done (2026-11-04): the canary traffic check stays as it is; the 11 of 24 was chance, not connection reuse
   ([deployments.md](deployments.md#canary-traffic-share-checked-2026-11-04-after-block-k)). Phase 5 reports
   the per-release counts and the pooled share.
5. Done (2026-11-04): the Experiment workflow, the batch driver and the analysis script, tested with fakes
   and stored records of Blocks D to K only (`tests/test_phase5_batch.py`, `tests/test_phase5_analysis.py`,
   `tests/test_workflows.py`); the driver's prechecks were also run live, read-only (no run, no record).
6. Done (2026-11-04): the pre-registration, tag `phase5-preregistration`. Next: a dry run, then session 1.
7. Before the secondary sessions (after the main matrix): add the thinking-on configuration and its `FROZEN`
   entries, then the pilot.
8. Before the first participant (the materials come from the first repeat): the study copy of the interface,
   the case materials, the assignment table, the consent statement, the professor's go-ahead, committed as
   the study's pre-registration.

## Choices

Made by Claude on 2026-11-04 while the owner was away (the owner's instruction: choose what Claude would
recommend and log each choice with its reason). Choices 1 to 15 accepted by the owner (reviewed 2026-11-04),
choice 4 with the owner's change; choice 16, which follows from that change, accepted as written (2026-11-04).

1. **Full factorial, both gates for all seven uploads.** The ablation changes what the data agent sees on every
   upload (one more rule result), not only on the biased sample, and the extra time is about 45 minutes.
2. **5 repeats per cell.** The classic pipeline is deterministic and the agents decode greedily, so 5 is enough
   to see whether decisions move, and keeps the main matrix at about 2.7 hours and the labelling at about 80
   distinct texts. 10 would tighten the intervals (10 of 10: lower bound 0.69 instead of 0.48) at twice the time and labelling.
3. **Random order per repeat, from a fixed seed, complete blocks per repeat.** Spreads host noise (stalls, model
   unloads, time of day) over both pipelines, and a session can stop between repeats without unbalancing.
4. **One CI workflow run per session, not one per cell (the owner's change, 2026-11-04: an Experiment
   workflow runs the host batch driver, with one Discord summary at the end).** Claude's draft had the driver
   started from a terminal. 170 manual workflow starts are impractical and 170 Discord messages would bury the
   channel; the driver calls the same orchestrators with `--no-notify`. Started through CI, every session runs
   from a clean checkout, is started by the owner like every other run, and its records link to the CI run.
16. **Details of the Experiment workflow** (made by Claude on 2026-11-04 to carry out the owner's change;
    accepted by the owner as written, 2026-11-04): job `timeout-minutes` 180, about twice the longest
    session; a checkout with full history and tags, so the driver can check descent from `agents-frozen-v1`;
    local copies and the manifest outside the runner's workspace, which the next checkout cleans; a session
    cut short is a logged deviation and its incomplete repeat runs again in full, which keeps every repeat a
    complete, balanced block.
5. **Warm-up call before the first agentic run of a session.** Otherwise the first agentic run pays a cold load
   the classic one never pays; load time is still recorded and reported.
6. **Production fixed and no approvals during Phase 5.** Every QA comparison is then against the same model,
   and approvals stay the owner's.
7. **Releases: healthy releases alternate between v1 (classic layer) and the agentic production run.** A repeat
   release of the model already serving is "unchanged" and never reaches a canary; alternating two models with
   identical predictions gives a real canary every time and ends with production serving.
8. **Agentic detection reported at two levels (pipeline and agent).** The rubric's pipeline level includes
   the shared gate floor; the agent level shows what the agents add, which is what H1 asks.
9. **Classic detection: a stop by the gate rule that names the faulty property.** The same faulty-property
   table as the rubric, applied to the classic pipeline's only signal (it raises no concerns).
10. **Infrastructure failures rerun once; decision-layer failures never.** A Docker or storage outage says
    nothing about either decision layer; an agent failing closed is a result for H3.
11. **Thinking on: `num_ctx` 16384 and `num_predict` 4096, piloted on `upload-02` and `upload-04` only.** Thinking
    stays in the conversation, which 8192 cannot hold for the QA agent; the pilot avoids the measured cell
    `upload-05`. A larger context also slows the model (more of it on the CPU), a confound reported with the
    results.
12. **Human study: within-participant versions, each case seen once, neutral case ids, decisions to a local
    study log.** No participant sees both versions of one case (the second would be primed); approvals in
    the registry stay the owner's alone.
13. **Release-case question "Did the new version ever serve all clients?"** It tests directly whether a factual
    error like Block K's "released to production" misleads a reader.
14. **Exploratory statistics only.** With 5 repeats and about 12 participants, exact intervals and plain
    counts are honest; tests of significance would overstate them.
15. **The freeze is enforced by a test** (`tests/test_agents.py`, `FROZEN`): any change to a frozen agent
    fails Tests on push (committed with the freeze, recorded in CLAUDE.md).
