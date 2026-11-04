# Project brief: Multi-agent MLOps pipeline

## What this project is
University final project (Cloud & IA course, Université Mundiapolis), to be extended into a research paper.
An MLOps pipeline driven by specialized LLM agents that prepare data, train, validate and deploy a model, compared rigorously with a classic scripted pipeline.

Research question: does an LLM-agent-driven MLOps pipeline detect and handle data and model failures better than an equivalent scripted pipeline, and at what cost in time, compute and reliability?

Hypotheses:
- H1: agents catch more failure types, especially ones the fixed rules did not anticipate.
- H2: agents produce more useful explanations at the human approval step.
- H3: agents are slower, cost more compute and are less consistent across repeated runs.

Comparison fairness rule: both pipelines use exactly the same tools. Only the decision layer differs (fixed rules vs LLM agents).

## Pipeline chain (required by the course spec)
1. New dataset uploaded to object storage
2. Data: quality checks, cleaning, versioning with SHA-256
3. Training: reproducible scikit-learn pipeline, logged to MLflow
4. QA: non-regression, metrics, robustness, fairness, target drift, comparison with production
5. Quality gate (declarative YAML), then mandatory human approval. No automatic path to production.
6. Release: build image, push, canary deployment on Kubernetes, rollback, deployment report

Implemented as five step services: data, training, qa, registry, release.
Security rule: each step only accesses its own tools and buckets. Only release may modify the Kubernetes cluster, and only after human approval. Enforced technically and covered by tests.
Any failure stops the pipeline and notifies. The pipeline is triggered by CI/CD.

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

## Decisions so far (do not revisit)
- Blinding: uploads are stored under neutral IDs. experiments/datasets.yaml and manifests are excluded from the image and mounted read-only only into setup and unit-tests. Both pipelines are equally blind.
- Fixed holdout (6,000 rows, stratified on target and sex, seed 2026) in reference/, readable only by qa. All models are evaluated on it.
- Quality gate: configs/quality_gate.yaml. Every rule has an explicit enabled flag; unknown rules or parameters are rejected; each result records the config SHA-256.
- group_distribution (SEX share vs reference) ships disabled. The biased-sample scenario is the intentional unanticipated-failure case. configs/ablations/group_distribution_on.yaml is the ablation with only that rule enabled.
- Agent visibility (for the agents phase): agents never see the gate config or experiment metadata. They see evidence only (data profiles, metrics, fairness and drift reports, comparison with production). Gate results shown to agents list only rules that ran; disabled rules are omitted, not shown as skipped. The full record stays in the run record, which agents cannot read. Agents can raise concerns beyond the rules, which escalate to the human approver.
- Tool-calling baseline for qwen3.5:9b: 10/10 valid calls, thinking on (3.7 s median) and off (0.9 s), one simple prompt only. Not yet conclusive. Extended by Block E (experiments/toolcall_eval.md).
- Agent LLM setting (Block E recommendation, accepted by the owner 2026-10-26): thinking off, greedy (temperature 0). Thinking on may be run later as a secondary configuration (e.g. to test whether it changes H1/H2), never as the main one.
- Agent tool rules (derived in Block E, binding for Phase 4): (1) every tool validates each ID it receives and returns a clear error for an unknown one; (2) every tool result contains every field its description promises; (3) the orchestrator treats a plain answer where a tool call was expected as a stop, never as success; (4) a request for approval gets its evidence in context or from a preceding read, never without evidence.
- Agents receive compact JSON evidence only, never HTML reports (the Evidently HTML stays for humans).
- Agent visibility is enforced in the agents' tools, not in storage. The registry identity can read full QA gate results (skipped rules included) in reports/qa/; the agents' tools filter what an agent sees.
- Robustness is gated: max_robustness_drop (largest holdout ROC AUC drop on a perturbed copy of the holdout) in the QA stage, threshold 0.02, enabled in the study gate and the ablation. Block D models drop 0.005 to 0.008 at worst.
- Run records, approval records and registry facts are write-once on the server (If-None-Match: *, supported by RustFS 1.0.3, tested live), via tools.storage.put_new.
- Recorded facts are never rewritten. A mistake gets a correction record next to it, written with setup credentials (python -m tools.registry correct-approver), and every reader in tools/registry.py applies it, keeping the recorded value. The v1 approval of classic-20261024T162052Z-f2f41d was recorded as "Elmine Sidi Mohamed" and corrected to "Amine Ammor" (corrected by Amine Ammor, 2026-10-24).
- Production: v1 (classic-20261024T162052Z-f2f41d) stays production for all experiment runs. v2 (classic-20261024T174003Z-2742c1, study gate) is the one run kept awaiting approval, for the live demo. The other nine runs left undecided after Block H (listed in experiments/approval_ui.md) were rejected by the owner with reason "Superseded test run" (checked 2026-10-30). Approvals and rejections are run by the owner only. Amended as the Block K decision foresaw: the owner approved agentic-20261030T231025Z-68579f (upload-01, holdout fingerprint 0b83ce66671c, equal to v1's) on 2026-10-30, released 2026-11-04; it is production now (revision 8). Same predictions as v1, so every comparison with production keeps v1's numbers (checked: only the production model's identity differs).
- Release (Block F, chosen by the owner): the model is baked into the serving image and the pod refuses to start unless the file's SHA-256 equals the registry's; local registry (CNCF Distribution 3.1.2, pinned) at localhost:5001, deploy by digest; kubectl v1.36.1 (checksum pinned) only in the release image. Canary by replica ratio (3 stable : 1 canary behind one Service). Release checks go through the API server proxy (via a local kubectl proxy holding the release credentials). Release never deletes: a failed canary is scaled to 0.
- CI (Block G): Tests on every push to main and by hand; Pipeline and Release by hand only (workflow_dispatch), started by the owner on GitHub. Experiment (Phase 5 sessions) by hand only too, added 2026-11-04. Secrets stay in ~/MLOps-Project/.env (no GitHub secrets); jobs run with KUBECONFIG=/dev/null. One Discord message per run, posted by the orchestrator; the workflow's Notify step posts only when a job fails or is cancelled before the orchestrator could.
- Time limits (Block G): every job has timeout-minutes (Tests 20, Pipeline 60, Release 30), and so does every step except the orchestrator steps, which rely on their own stage limits (30 and 15 min) below the job limit (a step timeout would end as a failed step, which Notify reads as already reported). Every wait in a session is bounded too: wait on the runner log's "Job <name> completed with result" lines inside `timeout`, never `pgrep -f`.
- Serving images are built with --provenance=false (Block G finding): BuildKit's provenance attestation carries timestamps, which gave every build a new digest, so a repeat deploy was never "unchanged".
- Approval interface (Block H, chosen by the owner 2026-10-30): Streamlit 1.66.1 in its own image target (ui = pipeline image + Streamlit and 7 deps from infra/ui/requirements.lock.txt, resolved against the pipeline lock; step images unchanged). Own storage identity approval-ui: reads run records, QA reports, deployment reports and registry facts (never model files or data); writes only the two approval.json files and models/production.json. Decisions go through tools/approval.py, the same function as pipeline_classic/approve.py. Approver name is free text, then a confirmation step. No login, port bound to 127.0.0.1:8501. Shows only gate rules that ran, never the gate config. Run records stay unreadable to every pipeline identity; the interface (human-facing, not a step) reads them.
- Block I, chosen by the owner (2026-10-30): LangGraph 1.2.18 only (18 packages added against the lock, none changed), LLM over plain HTTP to Ollama /api/chat (no langchain-ollama); Block I smoke runs on the data stage only, no stored run record; one stage implementation shared by both pipelines (pipeline_classic/steps.py takes the decision layer: rules.py or pipeline_agentic/layer.py).
- Block I, chosen by Claude while the owner was away, all nine accepted by the owner (reviewed 2026-10-30):
  - Escalate continues the run and sends its concerns to the approver. Recorded as the way forward (proceed at data) with details.agent_decision "escalate"; the run-record schema is unchanged (no severity field; raise_concern has none).
  - Evidence through read tools (Block E shapes); the decision tool refuses until both evidence tools were read, and escalate until a concern was raised.
  - The agent always runs, even when the gate failed (its rationale is recorded); the floor applies afterwards. decided_by: data_agent (the agent's decision stands), quality_gate (floor overrode it), agent_guard (fail closed).
  - An agent that does not decide ends the run as stopped (decided_by agent_guard), not failed; failed stays for crashes, including a crashing tool.
  - Several tool calls in one message run in order (changed after the Block I pilot, where the model read both evidence tools at once); the decision tool must come alone; more than 4 calls per message fail closed.
  - Data agent limits: 10 LLM calls, 300 s, 120 s per call, num_ctx 8192, num_predict 1024, seed 2026.
  - Prompt data.v1: no data dictionary, no mention of groups or fairness; generic tool descriptions. A test forbids scenario words in prompts and tool descriptions.
  - definition_sha256 covers prompt, task, tools, LLM settings and limits; the orchestrator refuses a stage whose agent ran another definition.
  - The agent's transcript (without the system prompt) is kept in the stage outputs of the run record.
  - Smoke runs used --allow-dirty (recorded git_dirty true) because the owner's untracked experiments/superseded_runs.txt is under experiments/ and would enter the image. The owner deleted the file (2026-10-30).
- Detection rubric (pre-registered by the owner 2026-10-30, committed before any Block J run and any agentic run on the biased sample; also in experiments/agentic.md; a change needs a dated entry with its reason and applies only to later runs):
  - A fault counts as detected by the agentic pipeline only if the run is stopped with a reason, or a concern is raised, that identifies the faulty property itself: missing cells (missing values, upload-04), repeated rows (duplicates, upload-07), missing or renamed columns (schema change, upload-06), a default rate different from the reference (label shift, upload-03), a group's share of the data differing from the reference (biased sample, upload-05).
  - A concern about a property also present in the reference data (e.g. the default-rate gap between sex groups) does not count as detection.
  - On clean uploads (v1 upload-01, v2 upload-02), any stop or escalate counts as a false alarm. Record its topic.
  - Every concern gets a label against this rubric, proposed by Claude and confirmed by the owner. Disagreements are logged. Labels live in experiments/agentic.md (Block I and Block J labels confirmed by the owner 2026-10-30, Block K labels 2026-11-04, no disagreement).
  - Entry 2026-10-30 (the owner, before any Block J run): (1) a concern with proceed on a clean upload counts as a false alarm; (2) at the data stage, the biased sample counts as detected if the agent names a group's share as the problem and that share truly differs from the reference (the data agent cannot see the reference; the labeller checks); (3) stop reasons are labelled like concerns, with the owner's confirmation.
  - Entry 2026-11-04 (the owner, after Block K, before any Phase 5 run), deployment faults (crash, wrong_scores): canary detection is deterministic and identical in both pipelines, so it is not scored for H1. Release summaries and concerns are scored under H2 for factual accuracy: every factual statement is checked against the deployment report, and each wrong statement counts as an error (e.g. "released to production" for a canary-only rollout). First data point: the Block K crash release summary, 1 error (experiments/agentic.md).
  - Entry 2026-11-04, second (the owner, after reviewing the Phase 5 protocol draft, before any Phase 5 run): QA approval summaries, release summaries and all concerns are scored for (a) factual errors, statements contradicting the evidence or the reports, and (b) misleading judgement, a conclusion that a property is not a problem when the rubric labels that property as the injected fault. First misleading-judgement data point: the Block J biased-sample QA summary (c922c2, "does not indicate a problem" about the sex drift).
  - The owner's labelling decision (2026-11-04): a configured value stated as such counts as right ("about 1 in 4 requests" in the Block K promote summary describes the configured 1 canary : 3 stable split). The Block K release-text labels are confirmed (crash summary 1 error, crash concern and promote summary 0).
- Block J, chosen by the owner (2026-10-30):
  - Training agent evidence: training metrics (CV ROC AUC mean and spread, train ROC AUC, rows, positive rate) and the training configuration only, not the training data's profile (the data agent reviews the data; the shared training stage is unchanged).
  - Blinding: the QA agent's tool descriptions may say "fair" and "drift" (they name what its tools return; its gate rule names show them anyway). Its prompt, and every other agent's prompt and tools, keep the full ban; "share" was added to the banned words.
  - Smoke runs are full agentic runs, stored in reports/runs/ and announced on Discord, one run each (v2 upload-02, biased sample upload-05, study gate).
- Block J, chosen by Claude with the owner present, all accepted by the owner (reviewed 2026-10-30):
  - QA evidence in two tools like the data agent: get_evaluation (holdout performance, fairness, robustness, comparison with production, drift summaries) and get_quality_checks (QA rules that ran). The evaluation view drops storage references, the prediction fingerprint and the production model's run id; per-column drift states the threshold and each column's method once (the same numbers, about 700 fewer characters).
  - Approval summary: a separate write_approval_summary tool, required before request_approval or escalate and refused before the evidence was read (Block E rule 4); kept in the QA stage's outputs.agent.approval_summary; run-record schema unchanged.
  - Every agent uses num_ctx 8192 and the same limits (10 LLM calls, 4 per message, 300 s, 120 s per call). One size keeps Ollama from reloading the model between stages; 16384 would move more of the model to the CPU (measured: 5.6 of 6.39 GB in VRAM at 8192, 5.6 of 6.69 GB at 16384). Pessimistic QA conversation: 6,608 estimated tokens of 7,168 allowed.
  - One implementation of the agents' tools and tool rules (agents/stage_agent.py); the data agent's tool results and definition hash (771aed59) are unchanged.
  - pipeline_agentic/run.py runs the classic orchestrator's code with the agents' layer; a stage whose agent ran another definition (or none) is recorded as a failed stage, so the run is stored as failed and announced (Block I raised an error before any record).
  - Concerns go into the run's one Discord message (Block G rule kept). The interface shows concerns and the QA agent's summary as text (escaped, never Markdown); a run stopped by an agent names the agent. Pipeline label and agent rationales in the interface stay for Block K.
  - The QA stage's evaluation is a shared function (pipeline_classic/steps.py evaluate_candidate), used by the live access test of the QA agent's tools.
  - Known wording quirk, not changed: when the QA agent stops a candidate that passed the gate, the registry's gate_decision status reads "rejected_by_gate" (vocabulary unchanged; decision.decided_by says qa_agent).
- Block K, chosen by the owner (2026-10-30):
  - Release agent at the existing canary decision point only (no pre-release decision). Only approved runs reach it (release_prepare refuses first). A failed check rolls back at once, before the agent runs; the agent then explains it and can never promote. On passing checks it decides promote or rollback. No decision means rollback (fail closed). It may raise concerns and must write the release summary.
  - A run's release is decided by the layer of the pipeline that produced it (registry metadata): fixed rule for classic runs, release agent for agentic ones. Release workflow unchanged; the report's pipeline field records it. Manual rollback stays an operator action for both.
  - The agentic run through approval and release is an agentic run on upload-01 (v1's data), approved only if its holdout fingerprint equals v1's (0b83ce66671c), so Phase 5 comparisons against production stay numerically unchanged. The "v1 stays production" decision is amended when the owner approves it.
  - Crash scenario image: a realistic startup failure (uvicorn pointed at a nonexistent app attribute, "Error loading ASGI app..."), same behaviour; the old message named the scenario and would have reached the release agent. Block F/G reports keep the old message.
- Block K, chosen by Claude with the owner present, all accepted by the owner (reviewed 2026-11-04):
  - Release agent evidence in two tools: get_deployment (model released, what served before, canary size and state, stable re-checks after an automatic rollback) and get_release_checks (canary checks as they ran). Never the approval (approver, reason), the image's fault label or storage references; other runs' ids are replaced by "(the previous model)".
  - Decisions promote or rollback only, no escalate (no human step follows a release); concerns go to the deployment report and the release's one Discord message.
  - The release summary is required before any decision (promote or rollback), written at the decision point (before the promotion's own re-checks), kept in report.decision.agent.release_summary. Agent material goes inside report.decision; deployment report schema stays 2.
  - Report "pipeline": the pipeline that produced the model released (manual rollback: the model returned to); None when no model was resolved (e.g. a refusal). Earlier reports all say classic, which they were.
  - The release step refuses to deploy (failed report, cluster untouched) when its decision layer differs from the one the host named: the Block J definition check, moved before any cluster change.
  - Same limits and context as the other agents (10 LLM calls, 4 per message, 300 s, 120 s per call, num_ctx 8192).
  - Discord release message: a "Decided by ..." line for every release, plus the release agent's concerns; the release summary is read in the interface, as the QA summary is.
  - Deployment-scenario words (crash, broken, invert, deliberate, wrong score, inject, "fault" as a word) are banned in every agent's prompt and tool descriptions.
  - pipeline_classic/release.py stays the one release orchestrator for both pipelines and picks the layer.
  - Interface: a Pipeline column and label; "How the agents decided" (each agent's decision and rationale, and when the gate or guard overrode it); in Releases, who decided and the release agent's concerns, summary and decision.
- Agents frozen for Phase 5 (owner's instruction, 2026-11-04), git tag agents-frozen-v1. All four agents version 1, as they ran in Blocks I to K: qwen3.5:9b, thinking off, temperature 0, seed 2026, num_predict 1024, num_ctx 8192, limits 10 LLM calls, 4 per message, 300 s, 120 s per call. Prompt / definition SHA-256:
  - data (agents/prompts/data.v1.md): 1edd2352be1901289356f6fcd5d27a00276d9e8b3de10c12482fb10a4bcc0b65 / 771aed59d574d428bf35b4d3098fda4b06c69594860e47cfc2dc98163b7ae908
  - training (training.v1.md): c82b0106f9dcd3eb5fbee904f66994c1aeec61e4ee3795a5d6392643a422018d / 8d02763d9ec3d5d6714e958bf9f28365ef367090861a34cfb9b034057166b053
  - qa (qa.v1.md): 51744fd8fde83b84c7c615626dcea0997214cf7aeccd098303c20d8cf5ed9752 / bad99cc61a99a4e30764b9a14bd6a46332157f6ca8c959ccb9398853fe663a71
  - release (release.v1.md): ff170d8f1606de182914bd12a2325e2e1d58b70a59dabdc21c39c14a8b9439a6 / 4a9a770dea123b44e7757df5c85d56edf9827314ca02c85e0b2b0c261cf9ecf0
  - Prompts and definitions never change after the freeze. A later configuration (e.g. thinking on) gets a new version: new prompt file or settings, new version number, its own entry in tests/test_agents.py FROZEN and a logged reason in experiments/agentic.md; v1 stays as it is.
  - Chosen by Claude while the owner was away (2026-11-04), accepted by the owner (protocol choice 15): the freeze is enforced by tests/test_agents.py (test_agent_definitions_are_frozen pins these hashes; any change fails Tests on push). The tag is annotated and lists the hashes.
- Phase 5 protocol (experiments/phase5_protocol.md): written by Claude while the owner was away (2026-11-04); its 15 choices accepted by the owner (2026-11-04) with one change: the batch is started through CI, one "Experiment" workflow_dispatch run per session that runs the host batch driver (per-run messages off with --no-notify), with a single Discord summary at the end. Choice 16 (Claude's details of that workflow: job timeout 180 min, checkout with tags, local copies outside the runner's workspace, a cut-short repeat runs again in full) accepted as written (2026-11-04). Main matrix 2 pipelines x 7 uploads x 2 gates x 5 repeats (140 runs) plus 30 releases (2 layers x healthy/crash/wrong_scores x 5), about 2.7 h with margin; thinking-on secondary about 1 h. H2 study: anonymous responses, a short consent statement, checked with the owner's professor first. Pre-registered 2026-11-04, tag phase5-preregistration (protocol, rubric with its entries up to 2026-11-04, frozen agents, batch driver, Experiment workflow, analysis script).
- Phase 5 tooling (2026-11-04): .github/workflows/experiment.yml (workflow_dispatch: pipeline_repeats, release_repeats, dry_run on by default; checks out the tag phase5-preregistration whatever the branch; job limit 180 min); experiments/phase5_batch.py (host, standard library: prechecks for commit = tag, clean tree, frozen hashes, gate SHA-256, Ollama 0.40.13 and digest 56671c2a, production 68579f, cluster stable = production and no canary, no complete repeat run twice; seeded order; warm-up before the first agentic item; a failed item (exit 1 or no result) run once more; manifest JSON lines; one Discord summary; --dry-run runs and stores nothing); experiments/phase5_analysis.py (pipeline image: inclusion checks, H1/H2/H3 tables, canary share; labels in experiments/results/phase5/labels.json, confirmed by the owner; the upload-to-scenario mapping read from datasets.yaml at run time). Results go to ~/MLOps-Project/experiments/results/phase5/<session>/. Tested with fakes and stored Block D to K records only; live prechecks run read-only.
- Canary traffic share (investigated 2026-11-04 at the owner's request, experiments/deployments.md): the 11 of 24 in the Block K promotion is chance, not keep-alive (the check opens a new connection per request, and the API server's Service proxy picks the pod per request even over a reused connection; pooled over the five releases with a canary beside 3 stable pods, 38 of 120, 95% interval 23.5% to 40.8%). Keep-alive pins a client to one pod only on the LoadBalancer path (localhost:8080). The owner's decision (2026-11-04): no change to the canary or its check; Phase 5 reports each healthy release's canary count and the pooled share against 1 in 4; per-connection balancing for clients is a documented limit (README, deployments.md).

## Status
- Phase 1 (core services): done
- Phase 2 Block A (runtime, per-step access): done
- Phase 2 Block B (datasets, holdout, fault scenarios): done
- Phase 2 Block C (quality gate, ablation config): done
- Phase 2 Block D (shared tools, classic pipeline, run records, baseline runs): done. Results in experiments/scenarios.md
- Phase 2 Block E (extended tool-calling evaluation): done. Results in experiments/toolcall_eval.md. Pilot documented there and excluded from results. Agent setting accepted by the owner (2026-10-26): thinking off, greedy (temperature 0), 144/144 steps correct and fully repeatable. Result CSVs stay out of git; raw JSON lines are committed.
- Phase 3 Block F (serving and release on Kubernetes): done. Results in experiments/deployments.md.
- Phase 3 Block G (CI/CD and notifications): done. Results in experiments/ci.md (11 workflow runs plus 2 Tests runs; the owner confirmed all 11 Discord messages). v1 serves on localhost:8080 (namespace credit-serving, revision 7, image built at cfe08c7).
- Phase 3 Block H (approval interface): done. approval_ui/ on http://localhost:8501 (README, Approval interface). Unit, page and live access tests pass. The owner's live check (2026-10-30): an upload-02 run from CI, rejected in the interface, both records written once, production unchanged. Results in experiments/approval_ui.md.
- Phase 4 Block I (agent framework, data agent): done. Results in experiments/agentic.md. Checked first: the nine superseded runs are rejected; only v2 2742c1 awaits a decision. Smoke runs (data stage only): upload-04 stop (the agent's own decision, consistent with the gate); upload-01 (healthy v1) escalate, with a concern on default rates by sex group (24.55% vs 20.49%, a property of the population, not a fault: a false alarm for H1 scoring; prompt not changed). Repeats byte-identical. The owner accepted all nine Block I choices and pre-registered the detection rubric (Decisions so far), 2026-10-30. Block J started in a new session.
- Phase 4 Block J (training and QA agents, approval summary): done. Results in experiments/agentic.md. Full agentic runs (commit 1bed946, study gate, stored and announced): v2 agentic-20261030T213113Z-6068b5 and biased sample agentic-20261030T213313Z-c922c2, both awaiting the owner's decision (production stays v1). v2: two concerns (data: negative bill amounts; training: train vs CV AUC gap), both false alarms under the rubric. Biased sample: the data agent escalated naming the sex share (4.99% vs 95.01%; reference 39.6% men), proposed as detected; the QA agent saw the sex drift (0.31) and wrote in its approval summary that it "does not indicate a problem" (accurate numbers, misleading judgement; prompt not changed). The owner confirmed all labels as written, confirmed both Discord messages, accepted all Block J choices, and rejected both runs in the interface (production unchanged, v1; only classic v2 2742c1 awaits a decision). The data/QA disagreement on the biased sample is recorded as a finding in experiments/agentic.md; no prompt changed (owner's instruction). Live access tests pass (new: QA agent's tools on a real evaluation). Next: Block K, in a new session.
- Phase 4 Block K (release agent, integration): code committed (e4d1ee3 crash image, 93fd603 release agent, b184a10 interface, d813231 Pipeline workflow input), unit tests pass (520 + 8 page tests); release agent definition 4a9a770d (prompt ff170d8f); data/training/QA hashes unchanged. Smoke runs done (2026-10-30 and 2026-11-04, from CI; results in experiments/agentic.md): agentic upload-01 run 68579f (3 concerns, all proposed false alarms: sex default-rate gap, train vs CV AUC gap, candidate identical to production), approved by the owner; release promoted by the release agent (deploy-20261104T165748Z-59f807); crash release rolled back by the checks, the agent chose rollback and explained it (deploy-20261104T170224Z-9b9a34; its summary wrongly says "released to production"). Unplanned repeat agentic-20261104T164825Z-e5f1c3 (Pipeline workflow started instead of Release): same decisions, data agent byte-identical, training/QA reworded (their task names the run id). The owner confirmed the concern labels as written and the three Discord messages of 2026-11-04 (2026-11-04). The owner rejected e5f1c3 ("testing", 2026-11-04), added the rubric entry on deployment faults, confirmed the release-text labels and accepted all of Claude's Block K choices (2026-11-04).
- Phase 5 (comparison): pre-registered (tag phase5-preregistration, 2026-11-04). Session 1 done (2026-11-04, phase5-20261104T201026Z, Experiment run 41904010015 after a green dry run): pipeline repeats 1-3, 84 of 84 runs, no failure, no rerun, no deviation, 40.5 min; log in experiments/phase5.md, raw data in experiments/results/phase5/. The owner confirmed the Discord summary and all 53 labels as proposed (2026-11-04), with notes: the QA summary's "no concerns" stays a factual error, caused by the design (the QA agent never sees other agents' concerns); the three biased-sample QA summaries' omission of the drifted sex column is reported descriptively, not scored. Stall count (owner's decision 2026-11-04): pre-registered count kept with its explanation (it counts long answers) plus a time-per-output-token count marked as defined after session 1 (phase5_analysis.py, dated protocol entry). Session 2 done (2026-11-04, phase5-20261104T212623Z, Experiment run 41916079073 after a green dry run): pipeline repeats 4-5 and release repeats 1-5, 86 of 86 items, no rerun, 46.4 min; main matrix complete. The release agent rolled back one healthy release (repeat 3, 569dde: it read the smoke check's equal scores as suspicious); the cluster then stayed on v1, so repeat 4's classic healthy release was unchanged (eddf83): deviation, owner's decision pending (Claude proposes excluding it with the reason, no replacement). Cluster after: stable 68579f, revision 16, no canary. The owner confirmed the session 2 Discord summary and all 47 new labels as proposed (2026-11-04): one misleading judgement (upload-05 study r4 QA summary on the sex drift), 'released to production alongside the current version' counted right, a QA concern on the sex drift counted as a detection, descriptive notes on the false rollback's summary and concern. Deviation decided by the owner: eddf83 excluded by a dated analysis rule (a release that changed nothing), reported as a knock-on cost of the false rollback, no replacement. Full report generated (experiments/results/phase5/analysis/report.md and .json; summary in phase5.md, Main matrix results). The 48 Phase 5 runs awaiting approval stay undecided. Remaining under the protocol: the thinking-on secondary configuration and the H2 human study (professor's go-ahead first). Agents frozen (tag agents-frozen-v1, 2026-11-04). Protocol in experiments/phase5_protocol.md, accepted by the owner with the Experiment workflow change (2026-11-04); second rubric entry added. Canary check kept as is and choice 16 accepted (2026-11-04). Experiment workflow, batch driver and analysis script done and tested (2026-11-04). Later: the thinking-on configuration (before the secondary sessions), the human-study materials and the professor's go-ahead (before the first participant).

## Current task: Phase 4, the agentic pipeline

Goal: a second pipeline where LLM agents make the decisions, using exactly the same tools, step containers, run-record schema and human approval as the classic pipeline. Only the decision layer differs. Do not run the full comparison here; that's Phase 5. Work block by block; after each block commit, push, stop and summarize briefly.

### Design rules (apply to all blocks)
- Orchestration with LangGraph, pinned. Ask before installing and confirm it supports Python 3.13.
- Each agent runs inside its own step's container with that step's identity, so least privilege holds unchanged. LLM: Ollama qwen3.5:9b at host.docker.internal:11434, thinking off, temperature 0, fixed seed, explicit context size.
- The deterministic quality gate stays a hard floor: an agent can never pass something the gate failed. Agents decide on top of it: proceed, stop, or escalate with a written rationale, and can raise concerns beyond the rules.
- Visibility: agents see evidence only (compact JSON: data profiles, metrics, fairness, robustness, drift summaries, comparison with production, gate results for rules that ran). Never the gate config, disabled rules, datasets.yaml, run records or HTML reports. Prove this with access tests.
- Tool rules from Block E: validate every ID, return complete results, treat a plain-text answer where a call was needed as a stop, give approval evidence up front.
- Fail closed: max steps and a timeout per agent; any agent error or loop stops the run with a recorded reason.
- Prompts: role and general responsibilities only, with no mention of specific fault scenarios (blinding). Store them in the repo, record their hash in every run record, and freeze them before Phase 5. Any later change gets a new version and a logged reason.
- Run records use the same schema as classic, filling the LLM usage fields (calls, tokens, latency) and the concerns field.
- Tests use a deterministic fake LLM. Live smoke runs use the real model.

### Block I: agent framework and Data agent
- agents/ and pipeline_agentic/ structure, the LangGraph graph, tool wrappers over tools/, the fake LLM for tests, fail-closed loop handling.
- Data agent: inspects the data evidence and decides proceed / stop / escalate.
- Smoke runs: v1 and the missing-values upload.

### Block J: Training and QA agents, approval summary
- Training agent and QA agent with the same rules.
- QA agent writes the plain-language approval summary the human reads (this feeds H2).
- Concerns appear in the interface and trigger a Discord message.
- Smoke runs: v2 and the biased sample under the study gate. Report whether any agent raised a concern, without tuning prompts to the result.

### Block K: Release agent and integration
- Release agent: runs the existing release tool only for approved runs, interprets the canary outcome, writes the release summary. Deterministic canary checks and automatic rollback stay as they are.
- Pipeline workflow gets an input to choose classic or agentic. The interface shows which pipeline produced each run, plus agent rationales and concerns.
- Smoke runs: one agentic run through approval and release, and the crash fault.
