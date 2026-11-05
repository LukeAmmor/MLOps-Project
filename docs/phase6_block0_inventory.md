# Phase 6 Block 0: inventory before the restructure (2026-11-05)

Report only: no code changed. File:line references point at tag `classic-final` (71845a0); every
file except CLAUDE.md is identical on main at the time of writing.

## 1. Tags

| Tag | Kind | Commit | On the remote |
|---|---|---|---|
| agents-frozen-v1 | annotated | 388d517 | yes |
| phase5-preregistration | annotated | 4f97469 | yes |
| classic-final | annotated, created in this block | 71845a0 (last commit before the CLAUDE.md rewrite) | pushed with this block |

`git show classic-final:CLAUDE.md` gives the full old brief; `git checkout classic-final` gives both
pipelines, the agents and the Phase 5 drivers as they ran.

## 2. pipeline_classic/ and everything that depends on it

The binary split asked for (classic decision logic to delete, shared infrastructure to move) fits
only part of the code. Five classes are used below:

- **A. Classic decision logic**: delete.
- **B. Shared infrastructure, dataset-agnostic**: move as is (imports and paths updated).
- **C. Shared, but written for the credit dataset**: not classic logic, but it cannot run on another
  dataset. Replaced or generalized in Phase 7.
- **D. Old agentic pipeline (Phase 4)**: needs the owner's decision (section 7, Q1).
- **E. Experiment drivers (Phases 2 to 5)**: delete in Block 1 (results and docs stay).

### 2.1 Modules of pipeline_classic/

| Module | What it does | Class | Proposed Block 1 action |
|---|---|---|---|
| `rules.py` (77 lines) | The fixed rules: stop when an enabled gate rule fails (`after_data_gate` :43, `after_qa_gate` :58), always proceed after training (:51), promote only if every canary check passed (`after_canary_checks` :67). | A, except `after_canary_checks` | Delete. `after_canary_checks` is the release's deterministic canary rule, which stays as is: move it into the release code (section 3). |
| `steps.py` (406 lines) | The in-container stage entry point (`python -m pipeline_classic.steps <stage>`), shared by both pipelines. | Split | B: `register` :154, `record_gate_decision` :250, `approve` :274, all `release_*` stages :283-353, `run`/`main` :371-402, `load_gate_ref` :87, `git_commit` :82, `STEP_OF` :66. C/A: `stage_data` :102, `stage_training` :116, `evaluate_candidate` :186, `stage_qa` :234 (credit-specific, and they cannot run without a decision layer): delete; Phase 7 rebuilds the steps. `record_gate_decision` stores binary-classification metrics (:262-268), to be generalized in Block L. |
| `run.py` (320 lines) | The host orchestrator (standard library only). | Split | B: the host plumbing: `ENV_FILE`, `COMPOSE`, `IMAGE`, `IMAGE_PATHS` :46-60, `git_state`, `git_user`, `trigger`, `announce`, `gate_ref`, `build_image`, `check_services`, `run_container`, `run_stage`, `store_with_recorder` :67-182. Old flow (delete; the Block K graph replaces it): `start_record`, `record_stage`, `execute` (the fixed data → training → register → qa sequence), `main`, `run` :185-312. |
| `release.py` (291 lines) | The host release orchestrator: images, release step container, deploy/rollback/status, Discord. | B | Move unchanged except the layer selection (`release_layer` :77-83 and the imports of `agents.definitions` :46 and `DECISION_LAYER` :50), see section 3. |
| `notify.py` (209 lines) | Discord messages and CI job summaries. | B | Move. Its approval hint names the old module path (`pipeline_classic.approve`, :102) and its concerns text speaks of "the agents" (:88-92): adjust in Block N with the "waiting for a decision" message. |
| `approve.py` (58 lines) | Command line for the human decision, through `tools/approval.py`. | B | Move (human-only, as before). |
| `__init__.py` | package marker | | Removed with the package. |

### 2.2 Everything that imports or names pipeline_classic

| Where | What | Proposed action |
|---|---|---|
| `pipeline_agentic/run.py:24`, `pipeline_agentic/steps.py:16` | the agentic pipeline runs the classic orchestrator and stages with its own layer | goes with D |
| `experiments/phase5_batch.py:54, 169, 269-309, 432, 497` | Phase 5 driver | E: delete |
| `.github/workflows/pipeline.yml:68-69, 82` | `pipeline_classic.run` / `pipeline_agentic.run`, notify | delete the workflow in Block 1 (nothing left to run); a new one in Block N |
| `.github/workflows/release.yml:72, 77, 85` | `pipeline_classic.release`, notify | new module path |
| `.github/workflows/tests.yml:49`, `experiment.yml:78` | notify | new path; experiment.yml is deleted (E) |
| `infra/pipeline/Dockerfile:46-48` | `COPY pipeline_classic/ agents/ pipeline_agentic/` | new paths |
| `.dockerignore:6-8` | allow-list of the same folders | new paths |
| `pipeline_classic/run.py:58-60` | `IMAGE_PATHS` (what the dirty-tree check covers) | new paths |
| `tests/test_classic_pipeline.py`, `test_agentic_pipeline.py`, `test_approval.py`, `test_notify.py`, `test_release.py`, `test_release_agent.py`, `test_agent_visibility.py`, `tests/fakes.py:88`, `tests/test_access.py:273` | imports | keep and repoint the tests of B (approval, notify, release, access); delete those of A, D, E |
| `tests/test_classic_pipeline.py:217-222`, `tests/test_storage.py:25`, `tests/test_workflows.py:81, 107` | lists of host modules, code folders and workflow commands | update |
| `pytest.ini:3`, docstrings in `tools/approval.py:2`, `tools/release.py:9-10, 921`, `serving/Dockerfile:2`, `serving/faults/*`, `tests/check_compose_isolation.py:6, 22` | comments only | update the text |

### 2.3 The rest of the code, by class

| Path | Class | Note |
|---|---|---|
| `pipeline_agentic/layer.py`, `run.py`, `steps.py` | D | The agents' decision layer over the credit stages. |
| `agents/data_agent.py`, `training_agent.py`, `qa_agent.py`, `release_agent.py`, `prompts/*.v1.md`, `evidence.py`, `decision.py` | D | Version 1 agents, frozen at tag agents-frozen-v1. `decision.py` is the old proceed / stop / escalate logic with the gate floor; `evidence.py` holds the credit-era evidence views. |
| `agents/llm.py` | B | Ollama client over plain HTTP: thinking off, temperature 0, seed, explicit num_ctx, context-overflow guard (:76). Reusable as is for Block L. |
| `agents/graph.py` | B | LangGraph tool loop with fail-closed guards (call limit, time limit, LLM errors). Reusable for RECOMMEND (structured output through tool calling). |
| `agents/definitions.py`, `agents/stage_agent.py` | split | The LLM settings (:27), the hashing of prompt and definition (:229-241) and the tool rules (validate every id, refuse a decision before the evidence was read) are reusable patterns; the four v1 agent specs are D. |
| `tools/storage.py`, `datasets.py`, `run_record.py`, `registry.py`, `approval.py`, `release.py` | B | Dataset-agnostic (exceptions listed in section 4: pipeline names, release smoke rows). |
| `tools/data.py`, `training.py`, `evaluation.py`, `quality_gate.py`, `model_file.py`, `configs/quality_gate.yaml` | C | Built for the credit table (section 4). Proposal: keep in Block 1, generalize in place in Blocks I to L (git history and tests follow), delete what is left over. |
| `configs/ablations/group_distribution_on.yaml` | E | The Phase 5 ablation. |
| `serving/app.py`, `serving/example_request.json` | C | Credit request schema; Block N makes it schema-driven. `serving/faults/` is release infrastructure (B). |
| `approval_ui/` | B with C text | The approval path and identity stay; its wording is credit-specific (section 4.10). Block M replaces it. |
| `experiments/phase5_batch.py`, `phase5_analysis.py` | E | Phase 5 drivers, named in the plan for deletion. |
| `experiments/toolcall_eval.py`, `toolcall_cases.py`, `ollama_toolcall_reliability.py`, `summarize_runs.py`, `prepare_datasets.py`, `fault_generator.py` | E (earlier phases) | Block E, D and B scripts. Not named in the plan (it says Phase 4/5): Q5. |
| `experiments/canary_routing_probe.py` | B | Release diagnostic (read-only). No change. |
| `experiments/*.md`, `results/`, `manifests/`, `datasets.yaml` | history | Kept. |
| `infra/`, `tests/access_probes.py`, `check_compose_isolation.py`, `run_*_tests.sh`, `smoke_core_services.py` | B | |

## 3. Finding: release depends on the decision layers

`tools/release.py` itself is layer-agnostic: `deploy` takes a `decide(checks, evidence)` callback
(`tools/release.py:748, 796`) and refuses a promotion after a failed check (:713). The coupling is in
the wiring:

- `pipeline_classic/release.py:77-83` picks the steps module and decision layer from the run's
  pipeline ("classic": `rules`, "agentic": the release agent through `pipeline_agentic/layer.py:49-53`).
- `pipeline_classic/steps.py:288-289, 318-326` builds the decider from the layer and refuses a layer
  other than the one the host named.

Deleting `rules.py` and `pipeline_agentic/` therefore breaks release unless the decider is rewired.
No change to the canary or its checks is needed: the smallest change is to keep the deterministic rule
(promote only if every check ran and passed: `rules.py:67-77`) as the release's own decider and drop the
release agent (Q2). The human release step stays what it is today: the owner starts the Release workflow
after approving a run. One consequence to know: the production run 68579f is an agentic run; today a
re-release of it would be decided by the release agent, afterwards by the fixed canary rule.

## 4. Hardcoded credit-dataset assumptions

### 4.1 Column names and features
- `tools/data.py:29-31`: `ID = "id"`, `TARGET = "default_next_month"`, `SENSITIVE = "sex"` (imported by `tools/training.py:40`, `tools/evaluation.py:29`, `pipeline_classic/steps.py:51-60`).
- `tools/model_file.py:22-28`: `FEATURES` (22 credit columns) and `CATEGORICAL = ["education", "marriage"]`; `:46-50` `features()` selects exactly them.
- `tools/evaluation.py:37-39`: `MONEY_COLUMNS` (limit_bal, bill_amt1-6, pay_amt1-6), `PAY_STATUS_COLUMNS` (pay_1-6), `CATEGORICAL_COLUMNS` (sex, education, marriage, target, pay_*).
- `tools/training.py:88-90`: features, categorical features and excluded columns (id, sex, target) logged as parameters.

### 4.2 Target and task type (binary classification only)
- `tools/model_file.py:53-55` and `tools/training.py:77`: `predict_proba(...)[:, 1]` (binary).
- `tools/training.py:36, 61-62`: HistGradientBoostingClassifier only; `:74` StratifiedKFold; `:75-83` ROC AUC and positive rate.
- `tools/model_file.py:35-39`: `TRUSTED_TYPES`, the skops allow-list of exactly what a fitted HistGradientBoostingClassifier needs; any other model (or a Pipeline with transformers) is refused at load time.
- `tools/evaluation.py:34-35, 70-92`: decision threshold 0.5, binary metrics (ROC AUC, PR AUC, Brier, log loss with labels [0, 1], precision, recall, F1); `:113` per-group AUC only when a group has both classes.
- `tools/quality_gate.py:23, 189-235`: QA rules read `gate["target"]`, ROC AUC (:191, :200, :223), score >= decision threshold (fairness, :208).
- `tools/evaluation.py:250-272`: target drift on a binary label (positive rates).
- `pipeline_classic/rules.py:54`: reason text quotes `cv_roc_auc_mean`.

### 4.3 Sensitive attribute (SEX)
- `tools/data.py:31, 87-90`: profile computes shares and positive rate per sex group.
- `tools/evaluation.py:94-133`: fairness across `SENSITIVE` (Fairlearn equalized odds, demographic parity at threshold 0.5); `:7` docstring "per sex group".
- `tools/training.py:25-27, 90`: sex excluded from the features by name.
- `configs/quality_gate.yaml:15, 22, 35, 45-47, 56-60`: `sensitive_feature: sex`, reference shares per sex code, allowed codes [1, 2], group_distribution rule, fairness rule.
- `tools/quality_gate.py:66-68, 153-163, 190, 205-211`: sensitive share validation and rules.

### 4.4 ID column and data types
- `tools/data.py:83-84, 91, 103`: duplicate ids, numeric profile excluding `id`, rows sorted by `id`.
- `tools/data.py:98-100`: cleaning refuses any non-integer column (the credit table is all int64); `:103` casts to int64.
- `tools/evaluation.py:221`: drift skips `id`.
- `tools/quality_gate.py:119`: schema rule requires integer columns.

### 4.5 Holdout, reference and storage paths
- `tools/data.py:35-36`: reference bucket and keys `reference/canonical.parquet`, `reference/holdout.parquet`; `:61-66` `load_reference`.
- `tools/data.py:38-41`: `incoming/{upload_id}/credit_default.parquet`, `clean/{upload_id}/credit_default.parquet`; `:43` upload-id pattern (mirrored in `pipeline_classic/run.py:55`).
- `pipeline_classic/steps.py:203-212, 228-230`: QA loads holdout and canonical tables, drift against canonical.
- `tools/registry.py:7, 101, 114`: gate decision stores "holdout" metrics (field name only).
- `infra/iam/policies/pipeline-data.json:75-85` and `pipeline-training.json:28-37`: deny `processed-data/reference/*`; `pipeline-qa.json:17-26` reads it. (The new design splits inside the pipeline, so the holdout prefix loses its purpose; the per-step bucket policies themselves stay.)
- `tests/fakes.py:61-80`: `credit_table()`, a synthetic table with the credit schema used by most unit tests.

### 4.6 MLflow
- `tools/training.py:57`: experiment `credit-default`; `infra/scripts/init_mlflow_users.py:28`: training's EDIT grant on that experiment only.

### 4.7 Quality gate YAML
- `configs/quality_gate.yaml:14-15` target and sensitive feature; `:17-22` reference positive rate and sex shares; `:26-35` exact credit column list and allowed codes; `:42-47` label and group distribution; `:49-67` QA rules (min ROC AUC, regression vs production, fairness gap, target drift, robustness drop on credit-specific perturbations).
- `tools/quality_gate.py:29-45`: the allowed rule set is fixed to these rules (unknown rules rejected), `:60-68` requires `reference.positive_rate` and `reference.sensitive_share`.
- `tools/evaluation.py:51-61, 136-153`: robustness perturbations on money columns and pay-status codes (range -2..8).
- `configs/ablations/group_distribution_on.yaml`: copy of the study gate with the group rule on.

### 4.8 FastAPI schema (serving)
- `serving/app.py:31, 36`: request model built from `FEATURES`, every field `StrictInt`; `:98` DataFrame cast to int64; `:94` `/model` returns `FEATURES`.
- `serving/app.py:59-61`: "probability of default", binary score; `:80` title "credit default model"; `:15-20` docstring.
- `serving/example_request.json:1-8`: two credit clients.
- `serving/Dockerfile:32`: copies only `tools/model_file.py`, so the schema travels with the code, not with the model.

### 4.9 Release (shared infrastructure, listed as findings only, no change proposed)
- `tools/release.py:119-145`: `SMOKE_ROWS`, six synthetic credit clients; `:218-225` scored with `FEATURES`. The smoke and traffic checks (:537-567) compare pod scores with the registry model's on these rows, so a model of another dataset cannot pass them. This is the one release part Block N cannot avoid touching (smoke rows from the schema saved with the model).
- Names only: namespace `credit-serving`, Deployments `credit-api` / `credit-api-canary` (`tools/release.py:13-16, 74-79`; `infra/k8s/namespace.yaml:7, 18`; `service.yaml:9-16`; `release-rbac.yaml:11, 18, 23, 46, 50, 61`; `setup_cluster.py:24, 42`; `infra/docker-compose.yml:17`; `.env.example:34`). Renaming would touch RBAC and the live cluster for no functional gain: proposed to leave as is.

### 4.10 Streamlit (approval interface)
- `approval_ui/text.py:50-65`: rule names and explanations ("Share of defaults", "Mix of men and women", "6,000 clients", "Fair to men and women", "Stable default rate").
- `approval_ui/text.py:138-141`: "defaulted", group change wording; `:239-243`: summary sentence built on `min_roc_auc` and `max_auc_regression`.
- `approval_ui/text.py:36-37`: pipeline labels Classic / Agentic; `approval_ui/app.py:124` and `text.py:331`: Pipeline columns.
- `approval_ui/app.py:221-222`: "Default-rate drift report"; `:357-382` "How it works" (clients, defaults, 6,000 clients, men and women, classic vs agentic).

### 4.11 Agents (D)
- `agents/prompts/training.v1.md:3-8`, `qa.v1.md:3-7`, `release.v1.md:3-10`: credit card clients, `default_next_month`.
- `agents/definitions.py:135-141, 175, 182, 212-213`: "clients" in tool descriptions and tasks.
- `agents/evidence.py:33`: run-id pattern classic|agentic.

### 4.12 Pipeline names (classic / agentic)
- `tools/run_record.py:50, 62`: `PIPELINES = {"classic", "agentic"}`, run-id pattern `(classic|agentic)-...`.
- `tools/release.py:102, 647`: same set for the deployment report's `pipeline` field.
- Stored records and reports use these values and stay readable; the new pipeline needs its own name (Block K, audit record format).

### 4.13 Workflows
- `pipeline.yml:15-30`: inputs upload id ("e.g. upload-02"), pipeline classic/agentic, gate study/ablation; `:68-73` maps them to the two orchestrators and the two gate files.
- `experiment.yml` (whole file): Phase 5 sessions, checks out tag phase5-preregistration.
- `release.yml:25-29`: fault scenarios crash / wrong_scores (release infrastructure, kept).

### 4.14 Blinding and experiment plumbing (old research design)
- `infra/docker-compose.yml:336-339, 352`: setup and unit-tests mount `experiments/` (datasets.yaml and manifests are kept out of the image).
- `.dockerignore:11, 19-25` and `infra/pipeline/Dockerfile:51`: experiments/ in the image minus results, manifests, datasets.yaml, *.md.
- Readers of datasets.yaml / manifests: `tests/test_datasets.py`, `tests/test_quality_gate.py`, `tests/test_data_tools.py`, `experiments/phase5_analysis.py`, `summarize_runs.py`, `prepare_datasets.py`, `fault_generator.py`.

### 4.15 Docs
- `README.md`: 43 lines name credit columns, the holdout, upload ids or the classic pipeline (sections "Running it" :49-131, "Classic pipeline" :203, "Agentic pipeline" :392). Rewritten after Block 1.

## 5. Workflow guard check (report only)

No job has `if: github.actor == 'LukeAmmor'`:

| Workflow | Job | Trigger | Guard |
|---|---|---|---|
| `tests.yml` | `tests` (:23) | push to main, workflow_dispatch | none |
| `pipeline.yml` | `pipeline` (:43) | workflow_dispatch | none |
| `release.yml` | `release` (:46) | workflow_dispatch | none |
| `experiment.yml` | `experiment` (:43) | workflow_dispatch | none |

Today only people with write access to the private repository can push or dispatch, and every job runs
on the self-hosted runner in WSL, next to `~/MLOps-Project/.env`. A job-level guard would be a second
barrier if a collaborator is ever added. `tests/test_workflows.py` already checks the workflows
statically, so a guard could be enforced there too.

## 6. Proposed target layout

```
pipeline/            the one pipeline (runs in the pipeline image)
  tasks.py           container entry point, from pipeline_classic/steps.py (register,
                     record_gate_decision, approve, release_*); Phase 7 adds the new steps' tasks
  graph.py           Block K: LangGraph graph, interrupt() at each DECIDE, SQLite checkpointer
  audit.py           Block K: audit record format
  profiling.py       Block I: deterministic profile, schema inference, task type
  catalog/           Block J: row_ops.py, transforms.py, models.py, metrics.py (typed parameters)
  steps/             Blocks I to L: ingest, cleaning, split, model_choice, train_eval, gate
agents/              Block L: step agents, recommend only
  llm.py             kept as is
  loop.py            from agents/graph.py
  prompts/           new prompts, versioned (ingest.v1.md, ...)
host/                host side, standard library only (from pipeline_classic/)
  containers.py      the plumbing of run.py (compose, image build, run_container, recorder, git, trigger)
  release.py, notify.py, approve.py
tools/               shared infrastructure: storage, datasets, run_record, registry, approval, release,
                     model_file; credit tools (data, training, evaluation, quality_gate) generalized in
                     place in Blocks I to L
serving/             unchanged until Block N (faults/ kept)
ui/                  Block M: Streamlit human-in-the-loop (approval_ui/ moves here then)
configs/             quality_gate.yaml (generic in Block L); ablations/ deleted
experiments/         history only: *.md, results/, manifests/, datasets.yaml, canary_routing_probe.py
docs/                restructure notes, report material
infra/, tests/, .github/workflows/ (tests.yml, release.yml; a new pipeline.yml in Block N)
```

Notes:
- Vocabulary: the new plan uses "step" for ingest ... release and "stage" for PROFILE ... RECORD,
  while the current code calls one container invocation a "stage". Hence `tasks.py` above for a
  container invocation. Stored run records keep their field names.
- The new steps fit the existing identities, so least privilege needs no new identity: ingest,
  cleaning, split → data; model choice, train and evaluate → training; quality gate → qa;
  registration → registry; release → release.
- Folders appear when their block starts; Block 1 only creates `host/`, `pipeline/tasks.py` and `docs/`.

## 7. Decisions needed before Block 1

- **Q1. Old agentic pipeline (D).** Delete `pipeline_agentic/`, the four v1 agents, their prompts,
  `evidence.py`, `decision.py` and their tests in Block 1, keeping `agents/llm.py` and `agents/graph.py`
  as the base of the new agents? Recommended: they only run on the credit stages that Block 1 removes,
  and tag agents-frozen-v1 keeps them exactly. The freeze test (`tests/test_agents.py` FROZEN) goes with
  them.
- **Q2. Release decider.** Replace the per-pipeline layer selection with the deterministic canary rule
  (moved from `rules.py`), dropping the release agent? Recommended: smallest change that keeps release
  working, and the canary, its checks and the automatic rollback stay as they are (section 3).
- **Q3. Credit-specific tools (C).** Keep `tools/data.py`, `training.py`, `evaluation.py`,
  `quality_gate.py`, `model_file.py` and `configs/quality_gate.yaml` in Block 1 and generalize them in
  place in Blocks I to L? Recommended: their tests stay green, git history follows each file, and
  serving and release need `model_file.py` until Block N.
- **Q4. Workflows.** Delete `pipeline.yml` (no orchestrator left until Block K/N) and `experiment.yml`
  in Block 1; repoint `release.yml` and `tests.yml`. Recommended.
- **Q5. Earlier experiment scripts.** Also delete the Block B, D and E scripts (`prepare_datasets.py`,
  `fault_generator.py`, `summarize_runs.py`, `toolcall_eval.py`, `toolcall_cases.py`,
  `ollama_toolcall_reliability.py`) and their tests? Recommended: they depend on the blinded upload ids
  and are kept by the tags; their docs and results stay. Data already in RustFS is not touched.
- **Q6. Blinding mounts (4.14).** Leave the `experiments/` mounts until Block L removes their last
  reader (the gate tests)? Recommended.
- **Q7 (for Block K, raised early because it shapes the layout).** Where the LangGraph graph runs:
  today the host orchestrator (standard library only) starts one container per stage. A graph that
  waits hours at interrupts needs a long-lived process with the SQLite volume, and it must still start
  each step under its own identity without getting a Docker socket. To decide at the start of Block K.
