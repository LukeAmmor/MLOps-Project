# Project brief: agentic MLOps pipeline for any tabular dataset

## What this project is
University final project (Cloud & IA course, Université Mundiapolis), to be extended into a research paper.
New direction set by the professor on Nov 5, 2026 (below). The previous direction (classic vs agentic comparison on one dataset, Phases 1 to 5) is summarized under History.

## Project goal (new direction, Nov 5, 2026)
One single agentic MLOps pipeline that works on ANY tabular dataset (CSV, binary/multiclass classification or regression), with a human approver at EVERY step. No rule-based "classic" pipeline in the code; the classic approach exists only as a conceptual contrast in the presentation (a manual pipeline must be rewritten for every new dataset).
Deliverables: final presentation on Dec 24, 2026 with a pre-recorded video of a live run (not a live demo), a report (Introduction, Méthodologie, État de l'art, Résultats et discussion, Conclusion et perspectives), and a research paper angle: human-agent collaboration in MLOps on arbitrary datasets.

### Course requirements (still graded)
1. New dataset uploaded to object storage
2. Data: quality checks, cleaning, versioning with SHA-256
3. Training: reproducible scikit-learn pipeline, logged to MLflow
4. QA: non-regression, metrics, robustness, fairness, target drift, comparison with production
5. Quality gate (declarative YAML), then mandatory human approval. No automatic path to production.
6. Release: build image, push, canary deployment on Kubernetes, rollback, deployment report

Implemented as five step services: data, training, qa, registry, release.
Security rule: each step only accesses its own tools and buckets. Only release may modify the Kubernetes cluster, and only after human approval. Enforced technically and covered by tests.
Any failure stops the pipeline and notifies. This applies to tool, gate, and release failures; agent failures use the fail-safe (human decides without a recommendation).
The pipeline is triggered by CI/CD: a GitHub Actions workflow starts a run, which pauses at each DECIDE stage and resumes from Streamlit.

## Core design rule: every step follows the same 5 stages
1. PROFILE (deterministic): pandas code computes facts (missing rates, duplicates, types, outliers, cardinality, class balance, etc.). The LLM never computes numbers.
2. RECOMMEND (agent): the agent reads the profile and returns 2 to 3 ranked options with a short reason each. Options can ONLY come from the tool catalog, with typed parameters. Output is structured (tool calling) and validated; invalid output is rejected.
3. DECIDE (human): the approver picks an option, edits its parameters, picks any other catalog option, or chats with the agent. Chat can explain and re-rank catalog options, never execute anything. A custom request that maps to no catalog tool is logged as "unsupported request" and not executed.
4. EXECUTE (deterministic): the approved tool runs with validated parameters.
5. RECORD: profile summary, agent options and reasons, human choice, followed_agent (yes/no/edited/custom), chat transcript, result. Written to the write-once audit log and logged to MLflow.
Fail-safe: if the LLM fails, times out, or returns invalid output, the step still works: show the deterministic profile and the full catalog unranked; the human decides. The pipeline never blocks on the agent.

## Pipeline steps (each one = the 5 stages above)
1. Ingest: load CSV, infer column types, store dataset in RustFS with SHA-256. Agent suggests target column, task type (classification/regression), columns to drop (IDs, constants, suspected leakage), optional sensitive attribute. Human confirms, and may retype any column (the profile keeps inferred_kind and final_kind; everything after reads final_kind) and pick the task type among the detected one and its alternatives.
2. Cleaning plan: two kinds of tools.
   - Row operations, applied to full data BEFORE the split: drop duplicates, drop rows with missing target.
   - Fitted transforms, placed inside the sklearn Pipeline and fitted on TRAIN ONLY: impute (mean, median, most_frequent, constant), clip outliers (IQR or quantiles), encode categoricals (one-hot, ordinal), scale (standard, minmax, none), drop columns.
3. Split: stratified for classification, seed 2026, test size proposed by agent (default 0.2).
4. Model choice: classification = LogisticRegression, RandomForest, HistGradientBoosting; regression = Ridge, RandomForestRegressor, HistGradientBoostingRegressor. Agent proposes options with reasons, plus class_weight for imbalance. Optional later: small preset hyperparameter search.
5. Train and evaluate: preprocessing + model saved as ONE sklearn Pipeline with skops (no leakage, serving gets the same transforms). Metrics: classification = ROC AUC (binary) or macro ROC AUC, F1 macro, balanced accuracy; regression = RMSE, MAE, R2. If a sensitive attribute was chosen: per-group metrics and gap.
6. Quality gate (generic, declarative, configs/quality_gate.yaml): main rule = model beats a Dummy baseline (most_frequent / mean) by a configurable margin; plus min rows, max missing rate after cleaning, target present. Gate is a hard floor; agent explains gate results, human approves or rejects registration.
7. Registry and release: existing registry, image build, canary release, rollback stay AS-IS (low priority, do not invest more time). Human approves release.

## Architecture
- LangGraph with interrupt() at each DECIDE stage; state persisted with langgraph-checkpoint-sqlite (APPROVED package) in a mounted volume, so a run can wait hours and resume.
- Artifacts (datasets, cleaned data, models) in RustFS; per-step least-privilege identities stay; audit records write-once via the recorder identity.
- Agents: Ollama qwen3.5:9b, thinking off, temperature 0, seed 2026, num_ctx 8192. Profiles sent to the agent must be compact summaries (cap long column lists, report top issues) to fit the context.
- Serving must be generic: FastAPI reads the input schema saved with the model and builds its request model from it. No hardcoded credit-card columns anywhere.
- Streamlit is the human-in-the-loop interface: for each step show profile, ranked options with reasons, parameter editing, chat box, decision buttons, then result. It is what appears in the video, so clarity matters.
- Discord notification when a step is waiting for a human decision.

## Scope limits
Tabular CSV only, classification and regression, max ~100k rows (fits 12 GB WSL). No time series, text, images. No Excel unless approved later.

## Demonstration datasets
1. UCI Default of Credit Card Clients (already in repo, CC BY 4.0).
2. One other classification dataset and 3. one regression dataset, public, license verified (candidates: UCI Adult, UCI Bike Sharing; verify licenses on the official pages before use). The video must show the same pipeline adapting to different datasets with no code change.

## Plan (Nov 5 to Dec 24, 2026)
Block letters restart here; the old Blocks A to K are listed under History.
Phase 6, Restructure (Nov 5 to 8)
- Block 0: tag `classic-final` (annotated) on current HEAD; confirm tags agents-frozen-v1 and phase5-preregistration exist. Inventory pipeline_classic/ and all its imports; classify each module as classic decision logic (delete) or shared infrastructure (move). List every hardcoded credit-dataset assumption with file:line (columns, target, SEX attribute, holdout paths, FastAPI schema, quality_gate.yaml, Streamlit fields, workflows). Check whether every workflow job has `if: github.actor == 'LukeAmmor'` (report only). Release/canary code = shared infrastructure, no changes proposed. Propose target folder layout. Report only, no code changes besides the tag.
- Block 1: after approval, move shared infrastructure, delete classic decision logic and Phase 4/5 experiment drivers (history preserved by tags), keep docs and results. Tests green.
Phase 7, Generic core (Nov 9 to 20)
- Block I: ingest and profiling module, schema inference, task type detection, dataset storage.
- Block J: tool catalog (row operations, fitted transforms, models, metrics) with typed parameters and unit tests.
- Block K: LangGraph graph with interrupts, SQLite checkpointer, audit record format, resume after restart.
- Block L: step agents (recommend only, structured output, validation, fail-safe), generic quality gate with Dummy baseline.
Phase 8, Interface and serving (Nov 21 to 30)
- Block M: Streamlit human-in-the-loop screens for every step, including chat.
- Block N: schema-driven FastAPI serving; reconnect registry and release; Discord "waiting for decision" notification; update GitHub Actions workflows.
Phase 9, Generality and evidence (Dec 1 to 10)
- Block O: run end to end on the 3 datasets; robustness tests with messy CSVs (missing values, mixed types, ID columns, constant columns); audit-log summary (how often the human followed the agent, when and why overridden). Optional: hyperparameter step.
Phase 10, Delivery (Dec 11 to 24)
- Record raw unedited run (kept as proof) and edited video; slides (include conceptual classic vs agentic contrast and one-line Phase 5 motivation); report; buffer.

## Status
- Phases 1 to 5 (old direction): closed, see History. Phase 6 Block 0 (inventory): done, docs/phase6_block0_inventory.md.
- Phase 6 Block 1: done (2026-11-05). Old pipelines, v1 agents, experiment scripts, Pipeline/Experiment workflows deleted (kept at tags); host side in host/, container tasks in pipeline/tasks.py, agents/llm.py + agents/loop.py kept; one fixed canary rule; owner-only guard on every workflow job. Decisions under "Decisions of the new direction".
- Tests: all green locally on 2026-11-05 (unit 299 + ui 8; access tests in every container); CI green for both Block 1 pushes (checked by the owner).
- Phase 7 Block I (ingest and profiling): done (2026-11-05), pipeline/ingest.py, pipeline/profiling.py, data-step tasks ingest and profile.
- Phase 7 Block J (tool catalog): done (2026-11-05), pipeline/catalog/ (row operations, split, fitted transforms, models and Dummy baselines, metrics, pydantic parameters); TypeCaster and OutlierClipper in tools/model_file.py, TRUSTED_TYPES extended. Choices of Blocks I and J in the "Decisions to review" list of the report (to review). Not wired into tasks yet (Blocks K and L). Left: Blocks K to O, Phases 8 to 10; promotion approval at release (Block N).
- Phase 7 Block K (graph): done (2026-11-05). Spike confirmed: LangGraph 1.2.18 + langgraph-checkpoint-sqlite 3.1.3 resume a thread from another container. pipeline/steps.py (eight steps), pipeline/flow.py (graph, checkpoints, tasks advance/check_decision), tools/audit.py, host/runs.py, host/watcher.py, host/decide.py; volume mlops-graph-state on the five steps; recorder on MLflow (pipeline-audit only). Live run agentic-20261105T193238Z-238971 (synthetic churn CSV, decisions signed "Claude Code (live test)") went through all eight steps and five identities, including a watcher stopped mid-training; its candidate is in models/candidates/ (no run record, so not in the approval interface; production unchanged). Choices in the Block K "Decisions to review" list of the report (to review).
- Phase 7 Block L (agents, generic gate): done (2026-11-05). agents/recommend.py (one recommender, prompts in agents/prompts/ with version lines, SHA-256 recorded; one tool call per step; options validated by the flow's validator; fail-safe with the reason), agents/numbers.py (number check), chat backend (flow.chat, task chat, host/chat.py), host.decide --custom, audit schema 3 (agent, chosen_rank, ranking_source), choose_target drop, configs/quality_gate.yaml + pipeline/gate.py (Phase 5 gate moved to configs/phase5/, same SHA-256). Live test runs (real Ollama, is_test): credit agentic-20261105T210332Z-28c85c and churn agentic-20261105T212900Z-cce85a (all eight steps), then verification runs agentic-20261105T214020Z-119202 (churn) and agentic-20261105T214021Z-0bf725 (credit), stopped at split. Fixes found live: null for an optional list/mapping parameter means empty; options or params written as JSON strings are read; cleaning prompt version 2 (did not fix the churn cleaning: still fail-safe). Choices in the Block L "Decisions to review" list of the report (to review).
- Tests: unit 614 + ui 8, access tests in every container; CI green through 4c9dc74 (2026-11-05).
- Block L review (2026-11-05, the owner's seven changes): done. followed_agent also against the first ranking (audit schema 4, first_ranking); checkpoint rule amended; number flags "not found in the facts, please verify", split facts with the exact rows per test share; cleaning facts with missing values by kind and the strategies allowed; chat output limit 2,048 tokens; profiler code_like flag; credit-only tools deleted, record_gate_decision generic. Live reruns (is_test): credit agentic-20261105T231427Z-3ce727 (ingest now suggests retyping EDUCATION, MARRIAGE, SEX and PAY_*; cleaning no longer clips PAY_0..PAY_6), churn agentic-20261105T231426Z-d22805 (cleaning still fail-safe), so the one retry was added (audit schema 5); churn agentic-20261105T232422Z-f8ea37 succeeded after one retry.
- Phase 8 Block M (interface): done (2026-11-06). approval_ui/ rewritten (Runs, Decision, History pages), mailbox in bucket interface (tools/mailbox.py, host/mailbox.py, relay identity pipeline-relay, watcher --interface), Block H approve/reject page removed. Live runs through the interface (is_test, real Ollama): credit agentic-20261106T000145Z-07908b (all eight steps; a refused plan, a custom request, a chat, a gate fail-safe from an Ollama timeout) and churn agentic-20261106T003405Z-916dfa (left paused at cleaning). Fixes found live: the chat keeps a plain-text answer, unanswered turns left out of the chat history; page clarity fixes. Screenshots in docs/screenshots/. Choices in the Block M "Decisions to review" list below (to review).
- Tests: unit 554 passed (165 skipped: UI and container-only), ui image 27, access tests in every container including relay and approval-ui (2026-11-06).
- Fixes after the owner's first real run (2026-11-08/09): ingest reading rules (below); agent call retried once on a timeout, recorded in agent.timed_out_attempts (the gate timeout was a Windows-side stall: 512 prompt tokens at 4.83 tok/s against a usual ~1,943, the model was not unloaded); watcher idle checks back off 20/30/45/60 s and return to fast polling on activity; interface scrolls to the top on a page change (not verified in a browser) and shows a working screen after a decision. Colors: options proposed in the Block N report, not built.
- Phase 8 Block N (serving, release, CI/CD for any dataset): done (2026-11-09). Generic FastAPI (serving/app.py builds its request from the schema baked with the model), smoke sample saved with the candidate (pipeline/smoke.py), release and promote as steps 8 and 9 of the run, Discord on pause/failure/finish, Pipeline workflow (Release now only rolls back). Live test (is_test) from the Pipeline workflow on breastcancer.csv: agentic-20261109T160702Z-b602f5, decisions signed "Claude Code (live test)" up to the registry, deploy_canary and promote_model confirmed by the owner in the interface; canary checks passed (ready, health, 6 smoke answers, traffic 4/24 on the canary, the other 20 refused by the old credit pods as expected); promoted; a real /predict built from /schema answered 200 with the outputs recorded at training, and a missing field got a 422 naming it. Not run live: a failed canary's automatic rollback (unit-tested only). Choices in the Block N list below (to review).
- Tests: unit 695 passed (165 skipped: UI and container-only), ui image 29, access tests in every container; CI green through d353eea (2026-11-09).
- Per-family serving and colors (the owner's decisions of 2026-11-09): done in code and tests (433ca59 to the colors commit), not applied to the cluster and not run live. Tests: unit 779 passed (177 skipped: UI and container-only), ui image 39, access tests in every container (2026-11-09).
- Per-family live runs (2026-11-10), after the owner's setup (credit-serving deleted, setup_cluster.py, access tests passed): three test runs started with `host.runs start-stored breastcancer.csv --by "Amine Ammor" --test`, decisions signed "Claude Code (live test)" up to the registry, deploy_canary and promote decided by the owner in the interface. New family agentic-20261110T140030Z-40efb3 (random forest): "New endpoint for family breastcancer (localhost:8080)", one pod alone passed the four checks (traffic 24/24), promoted to 3 pods. Retrain agentic-20261110T140701Z-aaf8ff (HistGradientBoosting, chosen outside the agent's ranking so the model accepts empty every field the random forest accepts; followed_agent no, with a note): canary beside 40efb3, every check passed (canary 8 of 24 requests), promoted. Failing canary agentic-20261110T142124Z-b1d7cc (`--fault wrong_scores`, random forest): ready and health passed, smoke failed, canary scaled to 0, the 3 stable pods rechecked (health, smoke), run stopped (rolled_back); the Block N automatic rollback, until now unit-tested only, ran live. Found: the smoke message said "max diff None" when an answer gives another class; skops files differ byte for byte between saves of the same model, so 40efb3 and b1d7cc share decisions and metrics but not their model SHA-256 (both fixed, see "Fixes after the per-family live runs").
- Per-family choices and the live runs reviewed by the owner (2026-11-10): accepted. Fixes after them (model step family facts, smoke wording, prediction fingerprint): done, see "Fixes after the per-family live runs".
- Phase 9 Block O (2026-11-10), in progress: leakage rule sum_of_target; robustness tests (tests/test_robustness.py: 9 messy files reach the gate, 4 refused with their reason); audit summary (tools/audit_summary.py; on 2026-11-10: 10 human decisions in 3 runs, the owner's breast cancer runs of 2026-11-08/09). Bike Sharing test run agentic-20261110T153514Z-86f853 (bike_sharing_hour.csv, SHA-256 e03de4ee4ef4; decisions signed "Claude Code (live test)"), left paused at release, nothing deployed: instant id, dteday datetime, task regression, registered (r = 0.972) and casual (r = 0.695, by sum_of_target only) flagged high. The agent's top cleaning option kept casual and registered (clipped) while its analysis said they leak and its reason said it dropped them; the second option dropped them and was chosen (followed_agent no, rank 2). HistGradientBoosting regressor: RMSE 41.2 vs baseline 186.1, R2 0.951; placement "New endpoint for family bike-sharing-hour (localhost:8081)". Credit run agentic-20261110T152918Z-371a19 (real, commit 762870c), started by Claude, waiting for the owner at ingest.
- Tests: unit 815 passed (177 skipped: UI and container-only), ui image 39, access tests in every container (2026-11-10).
- Next step: the owner decides the credit run (all steps, release included); then the rest of Block O (a third dataset run if wanted, the report's audit table once more real runs exist).

## Environment
- Windows with WSL2 Ubuntu. All work happens in ~/MLOps-Project inside Ubuntu.
- Docker Desktop with WSL integration. If `docker` stops working in Ubuntu, the integration was switched off: ask the user to re-enable it. Never edit Docker Desktop settings files.
- Kubernetes: Docker Desktop built-in cluster (kubeadm, single node), context `docker-desktop`.
- Ollama runs natively on Windows (GPU), model qwen3.5:9b. Not reachable from Ubuntu (WSL NAT). Do not enable WSL mirrored networking (known port conflicts with Docker). All pipeline code runs in containers and reaches Ollama at host.docker.internal:11434.
- Hardware: Ryzen 7 5700X, 32 GB RAM (WSL capped at 12 GB), RTX 5060 8 GB VRAM.
- Dataset: UCI Default of Credit Card Clients (30,000 rows, CC BY 4.0), at ~/data. Never committed.
- Git remote: private repo LukeAmmor/MLOps-Project. Credentials are stored. Never ask for or handle tokens or passwords.
- Containers iris-redis-api-1 and iris-redis-base-1 belong to another project. Do not touch them. Port 8000 is taken.
- Use http://localhost:5000 for MLflow, never 127.0.0.1:5000.

## Stack (fixed, ask before changing)
| Component | Tool |
|---|---|
| Object storage | RustFS 1.0.x (MinIO community edition was archived in April 2026) |
| Storage users and policies | RustFS CLI rc, pinned image, setup job only |
| Experiment tracking | MLflow with basic-auth, artifacts proxied to RustFS |
| Pipeline runtime | One pinned Python 3.13 image, five step services, per-step credentials |
| Data checks | Plain pandas (Great Expectations removed: each rule must be exactly what the code computes) |
| ML | scikit-learn |
| QA | pytest, Evidently, Fairlearn |
| Agent orchestration | LangGraph |
| LLM | Ollama, qwen3.5:9b, local only |
| Serving | FastAPI |
| CI/CD | GitHub Actions, self-hosted runner in WSL |
| Interface | Streamlit |
| Notifications | Discord webhook |

Pre-approved by the new plan, not installed yet: langgraph-checkpoint-sqlite (confirm it supports Python 3.13 and pin it against the lock before installing).

## Working rules
- Free and open source only. No paid APIs or services.
- Ask before adding any package, tool or service, before changing an approach, before using sudo, and before changing anything on the Windows side.
- Confirm each new package supports the Python version in use before installing.
- Pin versions everywhere (image tags and digests, requirements lock). Change the lock minimally; never bump unrelated packages.
- Secrets in .env (gitignored). Data, models and venvs never in git.
- All bucket listing goes through tools.storage helpers, which skip _access-probe/.
- Small clear commits, push after each block, stop and summarize after each block.
- Explain choices briefly. The owner must defend every choice in a live demo and in the paper.
- On failure, diagnose and report before trying workarounds.
- Commit and push after each finished sub-task so the work can stop safely at any time; never leave main red; unfinished work goes on a wip- branch.

## Rules for Claude Code
- Explain changes in plain words; the student must be able to defend every part live.
- Ask before adding any package or switching approach (only langgraph-checkpoint-sqlite is pre-approved). Free and open source only.
- Never read, print, or commit secrets (.env). Approvals and Windows-side changes are done by the student.
- Small commits with clear messages, one logical change each.
- Every tool in the catalog gets unit tests; every block ends with tests passing and a short report.
- Port 8000 belongs to another project: never touch it.

## Infrastructure decisions (carried over, do not revisit)
Word for word from the old brief: they describe the infrastructure that stays (storage, records, registry, release, CI, approval interface). The step services and the security rule are under Course requirements; the old direction's research and agent decisions are under History.
- Run records, approval records and registry facts are write-once on the server (If-None-Match: *, supported by RustFS 1.0.3, tested live), via tools.storage.put_new.
- Recorded facts are never rewritten. A mistake gets a correction record next to it, written with setup credentials (python -m tools.registry correct-approver), and every reader in tools/registry.py applies it, keeping the recorded value. The v1 approval of classic-20261024T162052Z-f2f41d was recorded as "Elmine Sidi Mohamed" and corrected to "Amine Ammor" (corrected by Amine Ammor, 2026-10-24).
- Production: v1 (classic-20261024T162052Z-f2f41d) stays production for all experiment runs. v2 (classic-20261024T174003Z-2742c1, study gate) is the one run kept awaiting approval, for the live demo. The other nine runs left undecided after Block H (listed in experiments/approval_ui.md) were rejected by the owner with reason "Superseded test run" (checked 2026-10-30). Approvals and rejections are run by the owner only. Amended as the Block K decision foresaw: the owner approved agentic-20261030T231025Z-68579f (upload-01, holdout fingerprint 0b83ce66671c, equal to v1's) on 2026-10-30, released 2026-11-04; it is production now (revision 8). Same predictions as v1, so every comparison with production keeps v1's numbers (checked: only the production model's identity differs).
- Release (Block F, chosen by the owner): the model is baked into the serving image and the pod refuses to start unless the file's SHA-256 equals the registry's; local registry (CNCF Distribution 3.1.2, pinned) at localhost:5001, deploy by digest; kubectl v1.36.1 (checksum pinned) only in the release image. Canary by replica ratio (3 stable : 1 canary behind one Service). Release checks go through the API server proxy (via a local kubectl proxy holding the release credentials). Release never deletes: a failed canary is scaled to 0.
- CI (Block G): Tests on every push to main and by hand; Pipeline and Release by hand only (workflow_dispatch), started by the owner on GitHub. Experiment (Phase 5 sessions) by hand only too, added 2026-11-04. [Phase 6 Block 1: Pipeline and Experiment workflows deleted; a new Pipeline workflow in Block N.] Secrets stay in ~/MLOps-Project/.env (no GitHub secrets); jobs run with KUBECONFIG=/dev/null. One Discord message per run, posted by the orchestrator; the workflow's Notify step posts only when a job fails or is cancelled before the orchestrator could.
- Time limits (Block G): every job has timeout-minutes (Tests 20, Pipeline 60, Release 30; Pipeline deleted in Phase 6 Block 1), and so does every step except the orchestrator steps, which rely on their own stage limits (30 and 15 min) below the job limit (a step timeout would end as a failed step, which Notify reads as already reported). Every wait in a session is bounded too: wait on the runner log's "Job <name> completed with result" lines inside `timeout`, never `pgrep -f`.
- Serving images are built with --provenance=false (Block G finding): BuildKit's provenance attestation carries timestamps, which gave every build a new digest, so a repeat deploy was never "unchanged".
- Approval interface (Block H, chosen by the owner 2026-10-30): Streamlit 1.66.1 in its own image target (ui = pipeline image + Streamlit and 7 deps from infra/ui/requirements.lock.txt, resolved against the pipeline lock; step images unchanged). Own storage identity approval-ui: reads run records, QA reports, deployment reports and registry facts (never model files or data); writes only the two approval.json files and models/production.json. Decisions go through tools/approval.py, the same function as pipeline_classic/approve.py [now host/approve.py]. Approver name is free text, then a confirmation step. No login, port bound to 127.0.0.1:8501. Shows only gate rules that ran, never the gate config. Run records stay unreadable to every pipeline identity; the interface (human-facing, not a step) reads them.
- Block I, chosen by the owner (2026-10-30): LangGraph 1.2.18 only (18 packages added against the lock, none changed), LLM over plain HTTP to Ollama /api/chat (no langchain-ollama).
- Block K, chosen by the owner (2026-10-30), release parts:
  - A run's release is decided by the layer of the pipeline that produced it (registry metadata): fixed rule for classic runs, release agent for agentic ones. Release workflow unchanged; the report's pipeline field records it. Manual rollback stays an operator action for both. [Superseded by Phase 6 Block 1, Q2: one fixed rule for every release.]
  - Crash scenario image: a realistic startup failure (uvicorn pointed at a nonexistent app attribute, "Error loading ASGI app..."), same behaviour; the old message named the scenario and would have reached the release agent. Block F/G reports keep the old message.
- Block K, chosen by Claude with the owner present, accepted by the owner (reviewed 2026-11-04), release parts:
  - Report "pipeline": the pipeline that produced the model released (manual rollback: the model returned to); None when no model was resolved (e.g. a refusal). Earlier reports all say classic, which they were.
  - The release step refuses to deploy (failed report, cluster untouched) when its decision layer differs from the one the host named: the Block J definition check, moved before any cluster change. [Removed in Phase 6 Block 1: no decision layers left.]
  - Discord release message: a "Decided by ..." line for every release, plus the release agent's concerns; the release summary is read in the interface, as the QA summary is. [Release agent gone in Phase 6 Block 1; the "Decided by" line stays.]
  - pipeline_classic/release.py stays the one release orchestrator for both pipelines and picks the layer. [Now host/release.py, picking no layer.]
- Canary traffic share (investigated 2026-11-04 at the owner's request, experiments/deployments.md): the 11 of 24 in the Block K promotion is chance, not keep-alive (the check opens a new connection per request, and the API server's Service proxy picks the pod per request even over a reused connection; pooled over the five releases with a canary beside 3 stable pods, 38 of 120, 95% interval 23.5% to 40.8%). Keep-alive pins a client to one pod only on the LoadBalancer path (localhost:8080). The owner's decision (2026-11-04): no change to the canary or its check; Phase 5 reports each healthy release's canary count and the pooled share against 1 in 4; per-connection balancing for clients is a documented limit (README, deployments.md).

## Decisions of the new direction
Phase 6 Block 1, the owner's answers to docs/phase6_block0_inventory.md section 7 (2026-11-05):
- Q1: pipeline_agentic/, the four v1 agents and their prompts deleted (tag agents-frozen-v1). agents/llm.py and the LangGraph loop kept (agents/loop.py, renamed from graph.py per the inventory layout).
- Q2: a fixed rule decides every release; the release agent is dropped. The fixed rule is a hard floor: any failed canary check means automatic rollback, no human needed. If all checks pass, promotion still requires the owner's approval (human in the loop at the release step). Production 68579f stays as is and is not re-released.
- Q3: the credit-specific tools (tools/data.py, training.py, evaluation.py, quality_gate.py, release smoke rows) stay and are made generic in place during Blocks I to L.
- Q4: Pipeline and Experiment workflows deleted; Tests and Release point at the new paths. Every workflow job carries `if: github.actor == 'LukeAmmor'` (a collaborator has write access and the runner is on the owner's PC); any new workflow job must include it too (tests/test_workflows.py checks every job).
- Q5: the Block B, D and E experiment scripts and the Phase 5 drivers deleted; their docs and results stay in experiments/.
- Q6: the experiments/ mounts (setup, unit-tests) stay until Block L.
- Q7, the owner's preferred direction for Block K, to evaluate then (not decided): the graph never waits in a running process; waiting = a saved SQLite checkpoint keyed by run id (thread_id); a host/ script starts each step's container under its own identity, which loads the checkpoint, runs to the next interrupt, saves and exits; Streamlit only writes the human decision (no Docker access); a small host-side watcher sees the decision and starts the next step's container, which resumes the graph; no container gets the Docker socket. Block K compares it with a long-running orchestrator calling step services over HTTP and with Kubernetes Jobs (security, complexity, what the video shows), confirms that LangGraph resumes a thread from another process with the SQLite checkpointer, recommends, and waits for approval. Already noted: one SQLite file shared by every step container exposes all graph state to every identity and needs one writer at a time.

Chosen by Claude in Block 1, reviewed by the owner (2026-11-05): the two marked "accepted" below were accepted; the others stand unless the owner says otherwise.
- Accepted: promotion approval (Q2) deferred to Block N with the other release work: it needs a paused canary, a promote command and an interface screen. Until then the fixed rule promotes when every check passes, as before; no release runs before Block N (68579f is not re-released).
- The canary rule moved from pipeline_classic/rules.py into tools/release.py (canary_rule, decided_by "fixed_rules", same logic); tools/release.deploy no longer refuses a run of another pipeline, and the report's pipeline field is the run's.
- Vocabulary: one container call is a "task" (pipeline/tasks.py, python -m pipeline.tasks <task>); "step" (ingest ... release) and "stage" (PROFILE ... RECORD) keep the plan's meaning.
- Kept tasks without a caller until Phase 7: register and record_gate_decision (the registry's write path; record_gate_decision stores binary-classification metrics, generalized in Block L); host.containers.gate_ref and tasks.load_gate_ref (the gate file's hash checked in the image).
- host/ is not copied into the pipeline image (host code never runs in a step container); the dirty-tree check covers exactly what the image copies (tests/test_host.py).
- The kept credit tool tests use tests/scenarios.py (column list and fault scenarios moved from the deleted scripts, same code), deleted with the gate rewrite in Block L.
- Accepted: configs/ablations/ deleted (Q5); configs/quality_gate.yaml unchanged, though a comment names the ablation file, so the study gate keeps the SHA-256 Phase 5 recorded. Owner's instruction for Block L: move it unchanged (same hash) to configs/phase5/quality_gate.yaml and create a separate generic gate file.

Blocks I and J reviewed by the owner (2026-11-05): the "Decisions to review" list accepted, with four changes (done):
- Kind override at the ingest step: the person may retype any column; profile columns carry inferred_kind and final_kind (schema_version 2) and the catalog validates against final_kind. ID columns are dropped unless the person retypes them (no longer "an ID can never be kept").
- Numeric codes (whole numbers, at most 50 distinct values) may be encoded, as labels inside the model.
- For regression, drop_missing_target also removes targets that are not numbers, reporting the rows removed per reason.
- Upload cap 50 MB (was 200 MB).

Block K, the owner's decision (2026-11-05): checkpoint-and-exit (Q7) approved, after a spike confirming LangGraph 1.2.18 resumes a thread from another process with langgraph-checkpoint-sqlite (stop and report on a blocker). RECOMMEND is the fail-safe path only in Block K (full catalog of the step, unranked, no LLM); agents in Block L. Checkpoint state holds only references (storage keys, hashes, decisions, small metadata). [Amended at the Block L review (2026-11-05): the rule is "references and small text, never data or model files"; the agent's raw response and the chat transcript are small text.] SQLite file on a named volume mounted by the step containers; one run processed at a time, several paused runs allowed (one thread_id per run). Decisions for now via a host/ command `decide <run_id> <option or JSON params>` (validated against the catalog; Streamlit replaces it in Block M). A host-side watcher starts the next step's container under that step's identity; no container gets the Docker socket. One audit record per DECIDE (profile summary reference, options shown, choice, followed_agent, result), write-once through the recorder identity and logged to MLflow.

Block K reviewed by the owner (2026-11-05): accepted, with two additions (done):
- MLflow default permission NO_PERMISSIONS (infra/mlflow/basic_auth.ini): explicit grants only (training EDIT on access-tests, credit-default, agentic-pipeline; registry READ on the same three; recorder EDIT on pipeline-audit). Access tests check the identity x experiment matrix; the artifact proxy refuses an identity without a grant (checked live).
- is_test on audit records (schema 2), from the run's trigger (`host.runs start --test`, every scripted test); also on the MLflow training run and the candidate's metadata. Older runs are marked by a write-once test_run.json (`host.runs mark-test`); tools.audit.load applies it and leaves test runs out by default. Block K live run agentic-20261105T193238Z-238971 marked as test.
- Block M (agreed, not built yet): Streamlit writes the person's decisions (and chat questions) to a storage prefix under its own identity (approval-ui); the watcher reads them and has them checked in the step's container, as host/decide.py does today. Streamlit gets no Docker access and no host folder.

Block L, the owner's design (2026-11-05), as built: one recommender with step-specific prompt files (versioned, SHA-256 recorded); input = compact facts, the step's catalog, earlier decisions; output through tool calling. Recommending steps: ingest, cleaning, split, model (analysis + 2 to 3 ranked options, each catalog tool + parameters + one-sentence reason). Explaining steps: train, gate, registry, release (explanation; options stay confirm or stop). Every number in the agent's text is checked against what it was given; unsupported numbers are flagged to the person and recorded. Invalid options dropped and recorded; zero valid, LLM timeout or bad output: fail-safe (full catalog, unranked) with the reason; the full catalog is always shown. followed_agent: yes, edited, no, no_recommendation, custom (unsupported request, logged, not executed). Chat backend: answers, may return a validated re-ranked or new list, never executes; transcript in the audit record. LLM settings unchanged; model name and digest, prompt hash, raw response and latency in the audit record. Generic gate: beats Dummy by a margin, min rows, max missing rate, target present, optional group gap (off).

Block L review, chosen by Claude (2026-11-05, to review):
- Profiler code_like flag: whole numbers, 2 to 12 distinct values, no bad values; an info issue for the agent.
- Split facts: exact training/test rows (and test rows per class) for test shares 0.1 to 0.5 in steps of 0.05 (SPLIT_SHARES), computed with the run's seed.
- One retry, only when every proposed option was dropped: the refusal reasons go back as a tool message; the first attempt is kept in the audit record (agent.first_attempt, recommendation.retry; schema 5).
- record_gate_decision: checks the gate result (passed, rules, gate file and hash), metrics (task_type, primary metric for model and baseline, groups) and the decision; status awaiting_approval only when the gate passed and the person chose approve_registration. record_approval refuses a test run's candidate.
- tools/evaluation.py keeps only the generic Evidently drift report (credit-only parts deleted).

Block M, as built (2026-11-06); chosen by Claude, to review:
- Mailbox: unversioned bucket interface. approval-ui writes uploads/<upload_id>/{data.csv, request.json} and decisions/<run_id>/<time>-<kind>-<hex>.json (kinds decision, custom, chat), write-once, and reads only state/; it lists nothing and lost every Block H grant. A new identity pipeline-relay (started by the watcher like a step, storage network only) publishes state/ and lists uploads/ and decisions/. The data step may read uploads/*/data.csv and checks its SHA-256 against the request.
- The watcher with --interface syncs before each action and long-polls (20 s) when idle: an idle watcher starts one relay container about every 20 s. The index is republished every sync as a heartbeat; the page warns when it is older than 90 s.
- Decisions from the interface go through host/decide.py file_decision (same check in the step's container); a decision answering an earlier pause is refused (decision_id). Custom requests logged as unsupported; chat turns kept with the pause for its audit record.
- Approver: the name from the start form is the `by` of every decision; a sidebar field lets someone else decide under their own name. The form's "test run" box sets is_test.
- Chat from the interface container: same agents/recommend.py chat; options checked against the step's options and the catalog (the data check comes when one is chosen). Changed after the live check: a plain-text answer is kept as the answer (answered_in_text, number-checked, no options), and turns without an answer are not sent back to the model.
- Before sending, the page runs the catalog check, including each cleaning-plan item against its tool; the step's container checks again with the data.
- Explaining steps (train, gate, registry, release) show Confirm and Stop, no editor. The page refreshes when the watcher publishes (every 4 s check). Theme follows the viewer's system. Upload limit 50 MB (Streamlit setting in the ui image).
- The Block H approve/reject page is removed; host.approve stays the only way to production (classic v2 2742c1 can be approved from the command line only) until the promotion screen of Block N.
- Screenshots were taken with the Chrome already installed on Windows, headless, with a throwaway profile inside WSL and a standard-library wrapper page in the session's scratchpad (nothing installed, no setting changed, nothing committed besides the images).

Ingest reading rules from the owner's first real run (Kaggle Breast Cancer Wisconsin), accepted by the owner (2026-11-08; c652aa6, 92077cd, d934284; rules in pipeline/ingest.py):
- Empty unnamed column: a column with no header name whose cells are all missing under the reading rules (blank, the missing-value words, "?") is removed and reported as a medium issue in the facts ("empty unnamed column N removed, likely trailing delimiter"; medium so the 12-issue cap on a step's facts keeps it). The raw file stays stored as received. An unnamed column with values becomes unnamed_N (position from 1), flagged, and the ingest step decides. A real column already named unnamed_N is refused as a duplicate. A file left with fewer than two columns is refused.
- Blank extras: a row with more values than the header is accepted when every extra value is blank (empty after removing spaces; stricter than the empty-column rule because an extra value has no column to belong to, so "NA" or "?" there is not blank). The rows are counted and reported as an info issue.
- Extra-values refusal: a non-blank extra value refuses the file ("line N has M values where K are expected"); pandas alone dropped it silently when the first data row was the long one. A line that cannot be split (a stray line break, a value over about 131 KB) is refused too, naming the line.
- Line numbering: the line a text editor shows, blank lines counted; for a value spanning several lines, the last line of that row.
- A refused file is an answer, not a crash: the data container returns file_refused, failed.json records it on the ingest step, and the interface says the file was not accepted, why, and to correct and upload it again.

Block N, as built (2026-11-09); chosen by Claude, to review:
- Serving API: GET /health, /ready, /model, /schema; POST /predict {"records": [...]}, 1 to 1,000 records. A number field is strict (no text, no true/false, finite only); a category field takes text or a number, read literally (1.0 becomes "1.0"). Nullable: the fields the model can fill (a model that handles missing values, or a column imputed or encoded). Known categories are listed up to 50 per column; an unseen category is accepted (the encoders handle it). A 422 names the record and the field.
- Smoke sample: computed at the train step, where the data is (the registry identity cannot read test rows), stored by the registry step. Six rows: classification takes each class in turn (seed 2026), regression takes evenly spaced rows of the sorted target. "expected" holds the model's own outputs.
- Candidate metadata gains schema, smoke and git_commit. A candidate registered earlier has no schema or smoke and cannot be released (retrain); an older stable version is checked by health only.
- Nine steps. release: deploy_canary is the go-ahead before any cluster change. promote: promote_model, or reject_promotion with a reason; no stop_run, because a canary is running. Any failed check rolls back automatically and the run ends stopped; when every check passes the canary waits for the decision.
- promote_production: an extra graph node under the registry identity (release cannot write production). A test run writes neither an approval nor production.json, so a test model can serve while the registry's production stays put.
- The watcher builds the serving image before the release step; a failed build stops the run. The direct deploy command is gone; the Release workflow only rolls back. A manual rollback may return to a test model.
- host.approve stays as the documented fallback for runs registered before Block N (classic v2 2742c1). A fault scenario is reachable only through `host.runs start-stored --test --fault`.
- While one run's canary waits for a person, another run's canary is refused and that run ends stopped.
- Discord: on whenever DISCORD_WEBHOOK_URL is set (`--no-notify` turns it off): each pause (step and the localhost link), a failure, the finish.
- Pipeline workflow: builds the images, looks up the stored dataset (name or SHA-256; an ambiguous name is refused), files a start request and exits.
- Known limit, shown by the live test: one Service hosts one model at a time, so a canary of another dataset gets 422s from the old pods, and the traffic check counts them apart. One deployment per model family was proposed in the Block N report, not built, waiting for the owner's decision.

Per-family serving, the owner's decisions on the Block N proposal (2026-11-09): option A, three endpoints prepared in advance (localhost:8080 to 8082), one per demo dataset; the same dataset with different fields is a new family on its own endpoint, and the old family stays live until the owner retires it; Promotion stays the second confirmation for a new family; generic names replace credit-api and credit-serving; interface colors option B.

Per-family serving, as built; chosen by Claude while the owner was away (2026-11-09), accepted by the owner (2026-11-10):
- Names: namespace model-serving; endpoints model-api-1 to model-api-3 (Service and stable Deployment) and model-api-N-canary. Numbered, not named after a family, because the Services exist before any family does and the release identity cannot create them.
- A recorded Block F report keeps its old name in tests/test_notify.py: recorded facts are not rewritten.
- Family identity (tools/family.py, saved as metadata["family"] by the registry step): target, task type, classes, sorted field names with kinds, their SHA-256 (signature), and accepts_empty. accepts_empty and the known categories stay outside the signature, because they change with the model and the training data. Rule on top: a new model must accept empty every field the current one accepts empty.
- A candidate registered before families existed gets the same identity computed from its schema (metadata is write-once); one with no schema has no family.
- One pointer per family: models/production/<family>.json, versioned like the old file (its version history is the family's promotions), holding the family name and identity. No storage policy change: the registry identity may already write under models/.
- The old production.json stays for models with no input schema (the host.approve fallback); a model with a schema is refused there. resolve_target no longer defaults to "the production model" (no caller since the direct deploy command went).
- A family name is proposed from the dataset's file name (lowercase, other characters become hyphens, at most 40 characters) and numbered when taken (breastcancer-2). The person confirms it with the deploy decision; it cannot be edited in the interface. A retired family that comes back keeps its name (its production pointer has the same identity).
- A candidate is compared with what each endpoint serves now, since that is what a canary stands beside. place() in tools/release.py: can replace a serving model: canary beside it. Otherwise: new family on the first free endpoint. No free endpoint: refused before the image is built, naming the families and saying to retire one. A model that refuses an empty value the current one accepts is a new family, on its own endpoint, as for other fields.
- Which family occupies an endpoint is read from the cluster (annotation mlops/family on the pods), so no new store and no new write right for the release identity.
- A new family uses the existing first-deployment path: one pod alone, the same four checks (traffic through its own Service, the pod answers all of it), Promotion to three pods. deploy_canary keeps its name for both cases.
- The placement is shown when the person decides and checked again when the deployment starts: if the endpoints changed in between, the release is refused and the run must be started again.
- Guard per family: a waiting canary blocks only its own endpoint.
- check_traffic is unchanged, and so is the rule that counts a stable's 422s apart when the schemas differ; it now covers only a stable that refuses an empty value the canary accepts.
- Endpoint scaled to 0 counts as empty, so a retired endpoint can be reused. Rollback refuses a revision that served another family.
- Retire (not in the original list, needed for "stays live until I retire it"): `host.release retire --family X --reason ...`, scales the endpoint to 0, written as a deployment report of kind retire, refused while a canary of that family waits. Nothing is deleted and the family's pointer stays.
- The family name is added to every API answer ("family", from a MODEL_FAMILY variable on the pod), because the pod name no longer carries it. Report schema 3 adds "endpoint".
- Quota raised to 14 pods, 1400m and 2688Mi requested, 14 CPU and 7Gi limits: 9 stable, 3 waiting canaries, 1 surge pod, 1 spare (the same arithmetic as before).
- Step title "Release (canary)" became "Release", since a new family has no canary. Prompts release (v3) and promote (v2) reworded for both cases.
- Release workflow: inputs action (rollback or retire, default rollback), family (free text, refused if nothing serves it) and reason. `host.release status` lists all three endpoints; `--family` narrows it. Discord announces a retire as "Family retired" and every release names its family and address.
- Colors, option B: a theme file (infra/ui/streamlit-config.toml, copied into the ui image, added to the .dockerignore allow-list) with a light and a dark side, so the page still follows the viewer's system; teal as the main color. The step bar is colored pills (a mark and a color, so a state is not told by color alone). Result cards: the test metrics with the baseline's score (they replace the metrics table), the release checks, and each step's result on the History page, green for completed, amber for stopped, red otherwise. Built as HTML with inline styles in approval_ui/view.py (st.html), every value escaped, because a Streamlit theme cannot color single elements.
- Cluster access tests are skipped only while the release token is still the old namespace's (the namespace is read from the token, so nothing can be skipped after the operator's setup).

Fixes after the per-family live runs, asked by the owner (2026-11-10):
- Model step facts: the family's production model and the fields it accepts empty, and that a model refusing one of them starts a new family; then, per catalog model, whether it keeps them all or which it would refuse (facts only, prompt unchanged). The family is the contract the model will have (target, task type, classes, fields and kinds after the cleaning plan), matched by signature against the production pointers. The training identity cannot read the registry and the host holds no storage credentials: the watcher runs the read-only task family_production in the registry container just before the model step's container and hands it the pointers (family, run, identity; no data). Without a matching pointer the facts say no family in production has these fields (the release step checks again against what each endpoint serves).
- Smoke check wording: a failed smoke check says how the answers differ ("6 of 6 answers give another class"; for a regression the count and the largest difference with the recorded and answered values) instead of "(max diff None)". The pass/fail rule is unchanged.
- Reproducibility: skops file bytes are not reproducible (its schema records Python object ids, so every save of the same model has another SHA-256); predictions are. Each candidate records a prediction fingerprint, prediction_sha256 = SHA-256 of the model's outputs on the smoke sample (tools/model_file.prediction_fingerprint: the outputs as JSON with sorted keys), computed at the train step, recomputed and checked by the registry step from the stored smoke sample, saved in the candidate's metadata and as an MLflow tag, shown next to the file hash (registry, release and promote facts, train result). Checked on the live runs: 40efb3 (model 979b2384c4b3) and b1d7cc (model fa41681b366b) both give predictions 2b89661e0f4f on the same six records; aaf8ff (another model) gives 587bffbfbdb9.

Block O, the owner's decisions (2026-11-10):
- Credit run: real (not a test), the owner decides every step in the interface (non-test decisions feed the audit summary as human decisions); Claude only starts it.
- Leakage rule sum_of_target, added after observing the UCI Bike Sharing data (to disclose in the report: a rule motivated by one of the demonstration datasets). Its documented cnt = casual + registered passes the correlation rule (|r| >= 0.95) only for registered. Rule (pipeline/profiling.py): when the target reads as numbers, two numeric columns whose sum, or difference in either order, equals the target near-exactly (within one millionth of the target's size, at least 1e-6) on at least 99% of the rows where all three have a value are both flagged high; a column that equals the target alone is left out of pairs (no false partner for a copy); pairs are screened on 5,000 seeded rows, then checked on every row. A column already flagged keeps its code and gets the pair added to its reason.

## Current infrastructure state (2026-11-10)
- Namespace model-serving with three endpoints, set up by the owner on 2026-11-10. credit-serving was deleted with its revision history, so the old credit API (68579f) is no longer a rollback target.
- localhost:8080 (model-api-1), family breastcancer: stable agentic-20261110T140701Z-aaf8ff (is_test, model 858488a14b29), revision 2, 3 pods; model-api-1-canary at 0 (b1d7cc rolled back). Revision 1 is 40efb3: `python3 -m host.release rollback --family breastcancer --reason "..."` goes back to it. localhost:8081 and 8082 free.
- Paused at release, nothing deployed: bike test run 86f853 (placement localhost:8081, computed at its pause). The credit run will be placed when it reaches release; whichever deploys first takes the free endpoint, and the other is refused at deploy time (placement checked again) and must be started again.
- Production model in the registry: agentic-20261030T231025Z-68579f (Production, above), unchanged. Test runs write no family pointer, so models/production/ holds none yet and a release's facts say "In production for this family: nothing yet" while localhost:8080 serves a test model.
- Interface: approval_ui/ on http://localhost:8501, served by `python3 -m host.watcher --interface` (the owner starts it). Promotion to production goes through the promote step; host.approve only for runs registered before Block N.
- Awaiting a decision: classic v2 2742c1 (kept for the live demo) and the 48 Phase 5 runs (left undecided).

## History (old direction, until Nov 5, 2026)
The full old brief (research design, every decision, the detection rubric, per-block status) is `git show classic-final:CLAUDE.md`. Logs and results stay in experiments/ (*.md and results/).
Tags: `agents-frozen-v1` (agents frozen, 2026-11-04), `phase5-preregistration` (Phase 5 protocol and tooling, 2026-11-04), `classic-final` (last commit of the old direction, 2026-11-05).
- Old goal: two pipelines on the UCI credit dataset, a classic one (fixed rules) and an agentic one (LLM agents), with the same tools and only the decision layer differing. Research question: does the agentic pipeline detect and handle data and model failures better, and at what cost in time, compute and reliability? H1: more failure types caught; H2: more useful explanations at approval; H3: slower, costlier, less consistent.
- Phase 1: core services (RustFS, MLflow, Ollama).
- Phase 2: Block A runtime image and per-step access; Block B study datasets under neutral upload ids, fixed 6,000-row holdout, fault scenarios (experiments/scenarios.md); Block C quality gate with enabled flags and the group_distribution ablation; Block D shared tools, classic pipeline, run records; Block E tool-calling evaluation, agent setting thinking off and temperature 0 (experiments/toolcall_eval.md).
- Phase 3: Block F serving and canary release on Kubernetes (experiments/deployments.md); Block G CI/CD and Discord (experiments/ci.md); Block H Streamlit approval interface (experiments/approval_ui.md).
- Phase 4: Blocks I to K, data, training, QA and release agents on LangGraph, with the gate as a hard floor, a pre-registered detection rubric and owner-confirmed labels (experiments/agentic.md). Prompts and definitions frozen as version 1: tag agents-frozen-v1.
- Phase 5: pre-registered comparison (tag phase5-preregistration, protocol experiments/phase5_protocol.md); main matrix of 140 pipeline runs and 30 releases in two CI sessions; log in experiments/phase5.md, report in experiments/results/phase5/analysis/report.md. Not run: the thinking-on secondary configuration and the H2 human study.
- classic-final: the last commit with both pipelines intact, tagged before the restructure (Phase 6 Block 0).
