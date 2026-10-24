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
- Agent visibility is enforced in the agents' tools, not in storage. The registry identity can read full QA gate results (skipped rules included) in reports/qa/; the agents' tools filter what an agent sees.
- Robustness is gated: max_robustness_drop (largest holdout ROC AUC drop on a perturbed copy of the holdout) in the QA stage, threshold 0.02, enabled in the study gate and the ablation. Block D models drop 0.005 to 0.008 at worst.
- Run records, approval records and registry facts are write-once on the server (If-None-Match: *, supported by RustFS 1.0.3, tested live), via tools.storage.put_new.
- Recorded facts are never rewritten. A mistake gets a correction record next to it, written with setup credentials (python -m tools.registry correct-approver), and every reader in tools/registry.py applies it, keeping the recorded value. The v1 approval of classic-20261024T162052Z-f2f41d was recorded as "Elmine Sidi Mohamed" and corrected to "Amine Ammor" (corrected by Amine Ammor, 2026-10-24).
- Production: v1 (classic-20261024T162052Z-f2f41d) stays production for all experiment runs. v2 stays undecided (awaiting approval). Approvals and rejections are run by the owner only.

## Status
- Phase 1 (core services): done
- Phase 2 Block A (runtime, per-step access): done
- Phase 2 Block B (datasets, holdout, fault scenarios): done
- Phase 2 Block C (quality gate, ablation config): done
- Phase 2 Block D (shared tools, classic pipeline, run records, baseline runs): done. Results in experiments/scenarios.md
- Phase 2 Block E (extended tool-calling evaluation): done. Results in experiments/toolcall_eval.md. Pilot documented there and excluded from results. Recommended agent setting (not yet decided by the owner): thinking off, greedy (temperature 0), 144/144 steps correct and fully repeatable. Result CSVs stay out of git; raw JSON lines are committed.

## Phase 2, Blocks D and E (done)

Work block by block. After each block: commit, push, stop and summarize.

### Block D: shared tools and the classic pipeline (done)
1. In tools/, reusable functions shared by both pipelines (reuse what exists):
   - cleaning and versioning with SHA-256
   - training: scikit-learn pipeline, fixed seeds, logging params, metrics, dataset hash and git commit to MLflow. Pick a simple, defensible model (logistic regression or histogram gradient boosting) and explain the choice. ROC AUC is the main metric (imbalanced classes).
   - evaluation: performance, fairness (Fairlearn), robustness on perturbed inputs, drift and target-drift reports (Evidently, HTML to the reports bucket)
   - comparison with the current production model
   - gate evaluation via tools/quality_gate.py
   - model registry in the models bucket: model plus metadata (dataset hash, git commit, metrics, author, timestamp, gate decision)
2. In pipeline_classic/, chain the steps with fixed rules through the step services. Any failure stops the pipeline.
3. Every run writes a structured run record (JSON, to reports): run id, gate config hash, dataset id and hash, per-stage start and end times, each decision and its reason, final outcome. The agentic pipeline will write the same schema, so design it carefully.
4. Unit tests for the tools.
5. Run the pipeline on v1, v2 and every fault upload, with the default gate and with the ablation config. Report which stage stopped each run and why.

### Block E: extended tool-calling evaluation (done)
Before any agent is built, a rerunnable evaluation in experiments/:
- 4 to 5 tools resembling what the agents will need (read a data profile, query metrics, compare two models, raise a concern, request approval)
- single-turn and multi-turn conversations with tool results fed back
- varied phrasings of the same request
- thinking on and off, several runs each
Record per configuration: valid structured call rate, correct tool, correct arguments, calls printed as text, median latency. Save raw results to CSV and summarize in a table.

Out of scope: agents, Kubernetes deployment, GitHub runner, Streamlit, Discord notifications.
