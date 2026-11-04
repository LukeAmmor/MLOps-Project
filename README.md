# Multi-agent MLOps pipeline

Final project for the Cloud & IA course at Université Mundiapolis, to be extended into a research paper.

An MLOps pipeline where specialised LLM agents (Data, Training, QA, Release) prepare data, train,
validate and deploy a scikit-learn model, compared against a classic scripted pipeline built from
**the same tools**. Only the decision layer differs: fixed rules vs. LLM agents.

**Research question:** does an LLM-agent-driven MLOps pipeline detect and handle data and model
failures better than an equivalent scripted pipeline, and at what cost in time, compute and reliability?

Dataset: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350) (30,000 rows, CC BY 4.0).
It is never committed; it lives in `~/data` and in the `raw-data` bucket.

## Status

- [x] Phase 1: core services (RustFS object storage, MLflow tracking), smoke tests, LLM tool-calling check
- [x] Phase 2: classic pipeline
  - [x] Block A: containerised runtime, per-step identities and least-privilege access
  - [x] Block B: datasets (canonical table, fixed holdout, v1/v2) and five fault scenarios, see [`experiments/scenarios.md`](experiments/scenarios.md)
  - [x] Block C: quality gate (`configs/quality_gate.yaml`, rules switchable, ablations in `configs/ablations/`), with the scenario mapping kept out of the pipeline image
  - [x] Block D: shared tools, classic pipeline, run records, baseline runs (results in [`experiments/scenarios.md`](experiments/scenarios.md#classic-pipeline-runs-block-d))
  - [x] Block E: tool-calling evaluation (five agent-like tools, single and multi turn, thinking on/off; results in [`experiments/toolcall_eval.md`](experiments/toolcall_eval.md))
- [x] Phase 3: completing the classic pipeline
  - [x] Block F: model API, canary release on Kubernetes with automatic and manual rollback, deployment reports (see [Release](#release-kubernetes); runs in [`experiments/deployments.md`](experiments/deployments.md))
  - [x] Block G: CI/CD on a self-hosted runner and Discord notifications (see [CI/CD](#cicd-github-actions); runs in [`experiments/ci.md`](experiments/ci.md))
  - [x] Block H: approval interface (see [Approval interface](#approval-interface); live check in [`experiments/approval_ui.md`](experiments/approval_ui.md))
- [x] Phase 4: agentic pipeline (see [Agentic pipeline](#agentic-pipeline); runs in [`experiments/agentic.md`](experiments/agentic.md))
  - [x] Block I: agent framework (LangGraph loop, fail closed, gate floor, visibility), data agent, smoke runs
  - [x] Block J: training and QA agents, approval summary, concerns in the interface and on Discord, smoke runs
  - [x] Block K: release agent, integration (Pipeline workflow input, pipeline and agents' reasons in the interface), smoke runs through approval and release

## Layout

| Path | Content |
|---|---|
| `infra/` | Compose stack, MLflow, pipeline and release images, IAM policies, bootstrap jobs, Kubernetes namespace and release identity (`k8s/`) |
| `configs/` | Declarative settings: `quality_gate.yaml` (data and QA rules, each switchable), `ablations/` (gate copies with one switch flipped) |
| `agents/` | The agents (agentic version): `definitions.py` and `prompts/` (what each agent is given, hashed into every run record), `llm.py` (Ollama client), `graph.py` (LangGraph loop), `stage_agent.py` (tools and tool rules every agent shares), `decision.py` (gate floor, fail closed), `evidence.py` (what an agent sees), `data_agent.py`, `training_agent.py`, `qa_agent.py`, `release_agent.py` |
| `pipeline_agentic/` | Agentic version: `layer.py` (the agents as decision layer), `steps.py` (the shared stages, and the release's decision stage, with that layer), `run.py` (host orchestrator) |
| `pipeline_classic/` | Scripted version: `rules.py` (the fixed decision rules), `steps.py` (stages run in the step containers, shared with the agentic version), `run.py` (host orchestrator), `approve.py` (human approval), `release.py` (release orchestrator, shared: it releases a run with its own pipeline's decision layer), `notify.py` (Discord notifications and CI job summaries) |
| `.github/workflows/` | CI/CD on the self-hosted runner: `tests.yml` (every push), `pipeline.yml` and `release.yml` (started by hand) |
| `tools/` | Tools shared by both versions: `data`, `training`, `evaluation`, `quality_gate`, `registry`, `run_record`, `approval` (the one approval path), `storage` |
| `serving/` | FastAPI model API (`app.py`), its image (one approved model baked in), and deliberately broken variants for the failing-deployment scenarios (`faults/`) |
| `approval_ui/` | Streamlit approval interface: `app.py` (the page), `data.py` (what it reads, and the decision through `tools/approval.py`), `text.py` (plain-language statuses and checks) |
| `experiments/` | Dataset design (`datasets.yaml`), dataset preparation, fault generator, manifests, comparison runs, tool-calling evaluation (`toolcall_eval.py`, results in `toolcall_eval.md`). Not in the pipeline image; mounted only into `setup` and `unit-tests` |
| `tests/` | Tests: unit tests for every tool, both pipelines and the agents (deterministic fake LLM, `fake_llm.py`), agent visibility, access/isolation, runtime compatibility, smoke tests |

## Running it

All commands run in WSL Ubuntu from the repository root.

```bash
# First time (and after pulling a phase that adds secrets): create or complete .env
python3 infra/init_env.py

# Start core services; init jobs create buckets, RustFS users and MLflow users
docker compose --env-file .env -f infra/docker-compose.yml up -d --build --wait

# Build the study datasets and fault scenarios (setup credentials; deterministic, reruns skip
# unchanged uploads). Details: experiments/scenarios.md
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
    python -m experiments.prepare_datasets > experiments/manifests/datasets.json
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
    python -m experiments.fault_generator > experiments/manifests/scenarios.json

# Run the classic pipeline on one upload (rebuilds the image from the current commit first).
# Ends awaiting approval (exit 0), stopped by a gate rule (exit 2) or failed (exit 1). Posts the
# outcome on Discord when DISCORD_WEBHOOK_URL is set (--no-notify: not this time). In CI: the
# Pipeline workflow (see CI/CD below)
python3 -m pipeline_classic.run --upload upload-01 [--gate configs/ablations/group_distribution_on.yaml] [--out DIR]

# Agentic pipeline on one upload: the same stages, containers and run record, decided by the data,
# training and QA agents (real model, Ollama on the Windows host). Same options and exit codes;
# stored and announced like a classic run, with the agents' concerns. An approved agentic run is
# released with the same release command below; its canary is decided by the release agent
python3 -m pipeline_agentic.run --upload upload-02 [--gate ...] [--out DIR] [--no-notify]

# Human approval of a run awaiting it: the only way into production. Same path in the approval
# interface (http://localhost:8501, started below)
python3 -m pipeline_classic.approve <run_id> --decision approve|reject --approver "Full Name" --reason "..."

# Approval interface (Streamlit, own identity, localhost only); restarts with Docker once started
docker compose --env-file .env -f infra/docker-compose.yml --profile ui up -d --build --wait approval-ui

# Correct the approver's name of a recorded approval (operator, setup credentials). Adds
# approval_correction.json next to the approval and its record; nothing recorded is rewritten
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup python -m tools.registry \
    correct-approver <run_id> --corrected "Name" --corrected-by "Name" --reason "..." --written-by "..."

# Tool-calling evaluation of the local LLM (Block E): no credentials, experiments/ read-only,
# JSON lines to stdout; then CSV and summary tables on the host (see experiments/toolcall_eval.md)
docker run --rm -v "$PWD/experiments":/app/experiments:ro mlops-pipeline:local \
    python -m experiments.toolcall_eval run --runs 3 --git-commit "$(git rev-parse HEAD)" \
    > experiments/results/block_e/toolcall_eval_$(date -u +%Y%m%dT%H%M%SZ).jsonl
python3 -m experiments.toolcall_eval summarize experiments/results/block_e/toolcall_eval_<stamp>.jsonl

# Kubernetes, once (operator, admin context of Docker Desktop's cluster): namespace, release
# identity and Service; writes the release token into .env. Then release an approved model.
# Ends promoted (exit 0), rolled back by the checks (2), refused (3) or failed (1); posted on
# Discord like a pipeline run. In CI: the Release workflow.
python3 infra/k8s/setup_cluster.py
python3 -m pipeline_classic.release deploy [--run <run_id>] [--fault crash|wrong_scores] [--out DIR]
python3 -m pipeline_classic.release rollback --reason "..."     # stable back to its previous revision
python3 -m pipeline_classic.release status                      # what the cluster serves
curl -s localhost:8080/predict -H 'content-type: application/json' -d @serving/example_request.json

# Run one pipeline step container (same image, each with only its own credentials)
docker compose --env-file .env -f infra/docker-compose.yml run --rm <data|training|qa|registry|release> <command>

# Stop (data kept in named volumes) / stop and DELETE all objects and MLflow runs
docker compose --env-file .env -f infra/docker-compose.yml down
docker compose --env-file .env -f infra/docker-compose.yml down -v

# Tests
tests/run_unit_tests.sh [pytest args]           # offline (no network), this tree mounted read-only (+ ui page tests)
tests/run_access_tests.sh                       # least privilege + runtime, in every step container and the ui
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt   # once, for the host smoke test
.venv/bin/python tests/smoke_core_services.py   # operator smoke test (root keys, MLflow admin)
```

| Service | URL | Login |
|---|---|---|
| RustFS S3 API | http://localhost:9000 | per-identity keys |
| Approval interface | http://localhost:8501 | none (localhost only; the approver types their name) |
| Model API (Kubernetes) | http://localhost:8080 (`/health`, `/ready`, `/model`, `POST /predict`) | none |
| Image registry | http://localhost:5001/v2/ (host only) | none |
| RustFS console | http://localhost:9001/rustfs/console/ | `RUSTFS_ACCESS_KEY` / `RUSTFS_SECRET_KEY` from `.env` |
| MLflow UI / API | http://localhost:5000 | `MLFLOW_ADMIN_USERNAME` / `MLFLOW_ADMIN_PASSWORD` from `.env` |

Use `localhost`, never `127.0.0.1:5000` (a stale Windows portproxy rule captures it).

## Access model

Every pipeline step runs in its own container from one image (`infra/pipeline/Dockerfile`,
Python 3.13.17; the release step uses the same image plus kubectl) and receives only its own
credentials. Enforcement is technical, and `tests/run_access_tests.sh` proves it against the live
servers and the live cluster.

| Identity | raw-data | processed-data | models | reports | MLflow | Kubernetes |
|---|---|---|---|---|---|---|
| `data` | read/write | read/write | – | – | – | – |
| `training` | – | read | – | – | write (own runs) | – |
| `qa` | – | read | read | write | – | – |
| `registry` | – | – | read/write | read (list `qa/` only) | read | – |
| `release` | – | – | read | write | – | `credit-serving` only (Role) |
| `recorder` | – | – | – | write `runs/` only | – | – |
| `approval-ui` | – | – | read registry facts, no model file; write `approval.json`, `production.json` | read `runs/`, `qa/`, `deployments/`; write `runs/*/approval.json` | – | – |
| `mlflow-server` | – | – | – | – | owns `mlflow-artifacts` | – |

- **Storage**: one RustFS user per identity with one policy (`infra/iam/policies/*.json`), applied by the
  `iam-init` job with the RustFS CLI (`rustfs/rc`). No identity can delete objects, create buckets or
  change versioning. Root keys are used only by RustFS and the bootstrap jobs.
- **MLflow**: built-in basic-auth (users created by `mlflow-init`), plus network isolation. Only
  `training` and `registry` join the `tracking` network, so other steps cannot even resolve `mlflow`.
- **Registry step** (added in Phase 2): writes the model registry in `models` and records the quality
  gate decision and the human approval. QA reads `models` to compare against the production model.
- **Networks**: `backend` (RustFS ↔ MLflow server, bootstrap jobs), `storage` (steps → RustFS),
  `tracking` (training, registry → MLflow).
- **Setup credentials**: operator jobs (dataset preparation, fault injection, access-test probes) run in
  the `setup` service with the RustFS root keys. It is not a pipeline step.
- **Blinding**: the upload-to-scenario mapping (`experiments/datasets.yaml`, manifests, `scenarios.md`)
  is excluded from the image by `.dockerignore`; `setup` and `unit-tests` mount `experiments/` read-only.
  No step container can read it (checked statically and inside each step).
- **Run records** (`reports/runs/`): written only by the `recorder`, a write-only identity that is not a
  step; the orchestrator hands it the finished record. Every step policy carries an explicit Deny on
  reading and writing that prefix (qa and release may write `reports/*`, registry may read it), and the
  registry may list `reports` only under `qa/`: on RustFS (as on AWS) a Deny on the `runs/` prefix alone
  still lets a listing with an empty or partial prefix (`""`, `"r"`) show run-record keys, while an
  allow-list on `s3:prefix` blocks every listing outside `qa/` (tested live). No pipeline identity, the
  recorder included, can read or list run records; `tests/test_access.py` proves all of it in every
  container. Only the approval interface, which is not a step and serves a person, reads them to show
  them (`tests/test_access_ui.py`).
- **Write-once records**: run records, approval records and registry facts are stored with a conditional
  write (`If-None-Match: *`, `tools.storage.put_new`), so the server refuses to replace an existing object,
  even for the write-only recorder, which cannot see whether the key exists (RustFS 1.0.3, tested live in
  every container). A wrong recorded value is never rewritten: the operator adds a correction next to it
  with setup credentials (the registry policy denies correction keys), and `tools/registry.py` readers
  apply it while keeping the recorded value.
- **Agent visibility is enforced in the agents' tools, not in storage**: the registry identity can read the
  full QA gate results in `reports/qa/` (skipped rules included); what an agent is shown is filtered by the
  tools it is given.
- **Kubernetes**: only `release` holds a cluster credential, a token of the `release` ServiceAccount
  (`infra/k8s/release-rbac.yaml`), written to `.env` by the operator setup and passed to that service
  alone; only its image contains kubectl. Its Role, in the `credit-serving` namespace only, lets it
  read and roll the two serving Deployments (by name), create them the first time, read pods and
  ReplicaSets, and reach pods through the API server's proxy for the checks. It cannot delete
  anything, exec into pods, read Secrets, create pods or Services, touch RBAC or the quota, or act in
  any other namespace. Every container can reach the API server, but without that token every
  request is refused (401/403). The namespace enforces restricted Pod Security and a resource quota,
  and serving pods get no service account token. Tested in every container (`tests/test_access.py`,
  `kubectl auth can-i` for each allowed and denied verb).
- **Discord webhook**: `DISCORD_WEBHOOK_URL` in `.env` is read only by the host-side notifier
  (`pipeline_classic/notify.py`); no container receives it (`tests/check_compose_isolation.py`).
- **Study reference data** (`processed-data/reference/`: canonical table and fixed holdout): written by
  setup, readable only by QA. The `data` and `training` policies carry an explicit Deny on it, so
  training can never see the holdout and no step can change it.
- **Access-test probes** (`_access-probe/`) exist only while `run_access_tests.sh` runs; the setup job
  then deletes them with every version and delete marker, so versioned buckets hold only real lineage.
  Pipeline code lists buckets only through `tools.storage.iter_objects` / `iter_object_versions`, which
  skip that prefix at the root and as a folder under a prefix (`runs/_access-probe/`, ...); `tests/test_storage.py` fails on any raw boto3 listing call in pipeline code.

## Classic pipeline

`python3 -m pipeline_classic.run` runs on the host (later the CI runner) because it starts containers; it
holds no credentials. Each stage runs in its step's container with that step's identity, exchanging JSON
on stdin/stdout, and data moves between steps only through the buckets, checked by SHA-256 on every read.
The stages are shared with the agentic pipeline: only the decision layer differs (the last column below).

| Stage | Step | Does | Fixed rule (`pipeline_classic/rules.py`) |
|---|---|---|---|
| data | data | reads the upload, profiles it, runs the data gate; if it passes, cleans it and stores the version in `processed-data/clean/` | stop if a data gate rule fails |
| training | training | trains the model on the cleaned version, logs params, metrics, dataset hash, git commit and the model file to MLflow | always proceed (judged at QA) |
| register | registry | copies the model from MLflow to `models/candidates/<run>/` after checking its hash, with metadata | – |
| qa | qa | holdout performance, fairness, robustness, comparison with production, drift reports (HTML), QA gate; reports to `reports/qa/<run>/` | request approval if the QA gate passes, else stop |
| record_gate_decision | registry | records the gate result and decision next to the candidate (also after a stop) | – |

A run ends `awaiting_approval`, `stopped` or `failed`; any failure stops it. Production changes only through
`pipeline_classic/approve.py`, run by a person: the registry refuses to approve a candidate that did not pass
the QA gate, records the approval, and points `models/production.json` (versioned: the promotion history) at
the candidate. The QA gate includes `max_robustness_drop` (added after the first Block D runs): a candidate
whose holdout ROC AUC drops by more than 0.02 on any perturbed copy of the holdout is stopped. Every run writes a run record (`tools/run_record.py`, schema shared with the agentic pipeline):
run id, trigger, git commit and image, gate path and SHA-256 with the full gate results, dataset id and hash,
each stage with its times, CPU seconds and LLM usage (zero here), every decision with its reason, concerns
(agents only), candidate, reports and outcome.

## Release (Kubernetes)

`python3 -m pipeline_classic.release` runs on the host like `run.py` and holds no credentials; the release
step container (`tools/release.py`) is the only one with a cluster credential. Release only ever starts
from a recorded human approval: it never runs as part of a pipeline run. It is shared by both pipelines:
a run is released with the decision layer of the pipeline that produced it (registry metadata), so each
run is decided by one layer end to end.

| Phase | Where | Does |
|---|---|---|
| prepare | release container | refuses unless the run (default: the registry's production model) has `approval.json` with decision approve and its model file matches the SHA-256 recorded at registration; hands over the verified file |
| build, push | host | serving image = serving code + that model file (`serving/Dockerfile`), pushed to the local registry; deployed by digest |
| canary | release container | one canary pod next to the 3 stable pods behind one Service, so about 25% of the traffic once it is ready (the first deployment has no stable version: the canary alone) |
| checks | release container | canary ready; on every canary pod, health (serves the expected model, image commit and track) and smoke predictions (its scores on 6 synthetic clients equal the registry model's); then 24 requests through the Service: all answered, some by the canary, its answers correct. Stops at the first failure |
| automatic rollback | release container | after a failed check, at once and before any decision: the canary is scaled to 0, stable untouched and re-checked. A wrong canary never serves while an agent thinks |
| decide | the run's pipeline's layer | classic run: `pipeline_classic/rules.py`, promote only if every check passed, else roll back. Agentic run: the release agent (below), promote or roll back, with a release summary. After a failed check the decision can only be rollback: `tools/release.py` refuses a promote from any layer |
| promote / roll back | release container | promote: the stable Deployment rolls to the new version one pod at a time with none down, every stable pod is checked again (if one fails: back to the previous revision), the canary is scaled to 0. Roll back chosen on passing checks: as the automatic rollback |
| report | release container | `reports/deployments/<deployment_id>/report.json`, written once: target and its approval, the pipeline that produced it, image, cluster state before and after, every phase with times, every check, the decision (for an agentic run with the release agent's concerns, review and release summary), the outcome |

- **Startup check in the pod**: the release step sets `MODEL_SHA256` in the Deployment from the registry;
  the API refuses to start unless the baked model file has that hash, then loads it with the pipeline's
  allow-list (`tools/model_file.py`). A pod can serve only the file the registry recorded and a person
  approved.
- **Failing-deployment scenarios** (`--fault`, `serving/faults/`): a real serving image plus one layer.
  `crash` exits at startup (its entry point names an app object that does not exist, a realistic
  misconfiguration): the canary never becomes ready, never receives traffic, and is rolled back with the
  pod's last log line (`Error loading ASGI app...`) from the pod status. Until Block K it printed a message
  naming the scenario, which the release agent would have read. `wrong_scores` is healthy and ready but returns 1 - p: only
  the smoke predictions catch it. The production image never contains this code.
- **Manual rollback**: `release rollback --reason ...` puts the stable Deployment back on the revision
  before the current one (`kubectl rollout undo`), after re-checking that revision's model approval and
  file, then checks every pod; Kubernetes keeps the revisions (`kubectl -n credit-serving rollout history
  deployment/credit-api`). The registry's production pointer does not move: what was approved stays
  recorded, the report says what the cluster serves.
- **Release never deletes**: a failed canary is scaled to 0 and a bad stable version is rolled back, so
  the cluster keeps every revision, as the buckets keep every version.

Release design choices:

- **Model baked into the image** (not pulled at startup): one digest names code and model together, the
  cluster holds no storage credential and keeps serving if RustFS is down, and a rollback is just an
  earlier digest. The host builds it because only the host has Docker; it never holds credentials, and
  the pod re-checks the file's hash against the registry, so the host cannot swap the model unnoticed.
  Built without BuildKit's provenance attestation, which carries build timestamps: the same model and
  commit give the same digest, so a repeat deploy is reported unchanged instead of re-run as a canary.
- **Local registry** (CNCF Distribution, pinned): makes build, push and deploy-by-digest real. Docker
  Desktop's Kubernetes pulls through the same Docker engine at `localhost:5001`; host only, delete off.
- **kubectl in the release image**, pinned and checksum-verified, as the only cluster client: every cluster
  call is a kubectl command one can rerun by hand in a demo, and it maps one to one onto the Role's verbs.
- **Canary by replica ratio** (3 stable : 1 canary behind one Service), not a service mesh or ingress
  weights: no new component, and the split is what kube-proxy does. Limits: until the checks finish (a few
  seconds), a ready but wrong canary answers about a quarter of the requests; a crashing one gets none,
  because unready pods receive no traffic. Clients are balanced per connection, not per request: a client
  that reuses one connection stays on one pod, so it gets all or none of its answers from the canary, and
  "1 in 4" holds across connections (measured 2026-11-04,
  [deployments.md](experiments/deployments.md#canary-traffic-share-checked-2026-11-04-after-block-k)). The
  traffic check is not affected: the API server's proxy picks the pod for each request.
- **Checks through the API server's proxy** (`pods/proxy`, `services/proxy`): the release container needs
  no network path into the cluster, and RBAC decides who may call the pods. The requests go through a
  local `kubectl proxy` holding the release credentials: `kubectl create --raw` posts JSON without a
  Content-Type, which FastAPI refuses (found by the second canary of v1).
- **The operator setup** (`infra/k8s/setup_cluster.py`) is the cluster's iam-init: the admin context creates
  the namespace, the quota, the release identity and the Service once. Pipeline code never uses the admin
  context. The CI runner's user also has Docker Desktop's admin kubeconfig: the workflows set
  `KUBECONFIG=/dev/null` and never call kubectl (see [CI/CD](#cicd-github-actions)).

## CI/CD (GitHub Actions)

Four workflows (`.github/workflows/`) run on one self-hosted runner in WSL, `mlops-wsl`, registered by
the owner (runner v2.338.2; it updates itself, because GitHub stops sending jobs to outdated runners).
It runs one job at a time, so jobs queue instead of sharing the stack. Keep it running in its own
terminal: `cd ~/actions-runner && ./run.sh`.

| Workflow | Trigger | Runs | Job result |
|---|---|---|---|
| Tests | every push to `main`, or by hand | `tests/run_unit_tests.sh`, then `tests/run_access_tests.sh` (every identity, live stack and cluster) | red on any failure |
| Pipeline | by hand: upload id, pipeline (`classic` or `agentic`), gate (`study` or `ablation`) | `pipeline_classic.run` or `pipeline_agentic.run` on that commit | green awaiting approval; red stopped by a decision or failed |
| Release | by hand: `deploy` (a run id or production, optional fault) or `rollback` (a reason) | `pipeline_classic.release`; the canary is decided by the run's own pipeline (fixed rule or release agent) | green promoted, unchanged or manual rollback; red rolled back by the checks, refused or failed |
| Experiment | by hand: pipeline repeats, release repeats, dry run (on by default) | one Phase 5 session: `experiments/phase5_batch.py` on the pre-registered commit (tag `phase5-preregistration`), the same orchestrators one item at a time with no message per item, then one Discord summary ([protocol](experiments/phase5_protocol.md)) | green every planned item ran; red the session could not start or stopped early |

To start one: GitHub, Actions, pick the workflow, Run workflow.

- **Human approval stays outside CI**: the Pipeline workflow stops at "awaiting approval"; the owner
  approves or rejects in the [approval interface](#approval-interface) or on the host
  (`pipeline_classic.approve`, the same path), then starts the Release workflow, which
  refuses anything without a recorded approval. No workflow step runs `approve` (`tests/test_workflows.py`).
- **Triggers**: a pipeline run is started by data, not code: the study needs exactly one controlled run
  per upload and gate, so it is started with the upload id. A push starts the tests, so every change is
  tested on this machine before the pipeline uses it. No trigger on new uploads: it would need polling or
  a GitHub token stored here.
- **Notifications** (`pipeline_classic/notify.py`, standard library only): the orchestrators post how every
  pipeline run ended (awaiting approval, with the QA rules and the approve command; stopped, with the
  failed rules; failed) and every release (promoted; rolled back automatically, with the failed check;
  manual rollback; unchanged; refused; failed), with what serves now and the link to the CI run. In CI the
  same text goes to the job summary. Manual runs on the host post too (`--no-notify` to skip, e.g. for
  batches of study runs). A workflow posts by itself only when its job fails or is cancelled before an
  orchestrator could report; if the checkout itself fails, nothing can be posted (GitHub still shows the
  failed run). Messages list only rules that ran and cannot mention anyone; a failed post is a warning
  and never changes the outcome.
- **Secrets stay in `~/MLOps-Project/.env`**: the runner's checkout reads it in place (`MLOPS_ENV_FILE`);
  nothing is copied and the repository has no GitHub secrets.
- **Records**: a run or release started by CI is recorded with `via: ci`, the GitHub user who started it
  and the link to its CI run (`trigger.ci_run` in the run record, `requested.ci_run` in the deployment
  report). Deployment reports are schema 2 from Block G on: `requested.target` names the model asked for
  (a run id or `production`); the Block F reports are schema 1.
- **Runner security**: the runner executes any workflow of this private repository as the owner's WSL
  user, who has Docker and Docker Desktop's admin kubeconfig. The workflows set `KUBECONFIG=/dev/null`
  (release uses its own namespaced token inside the release container), give the job token read-only
  access, pin `actions/checkout` by commit without keeping its credentials, and pass inputs through
  environment variables, never into script text (`tests/test_workflows.py`). The repository must stay
  private, with no other writers.
- **Time limits**: every job has `timeout-minutes` (Tests 20, Pipeline 60, Release 30, Experiment 180), and so does
  every step outside the orchestrators. The orchestrators bound their own waits (a stage: 30 min in the
  pipeline, 15 min in release; HTTP 10 to 30 s; kubectl 60 s; pod readiness 120 s) and report a stuck
  stage themselves; the job limit sits above those, and when it fires the job is cancelled and Notify
  posts it. An orchestrator step has no step limit of its own: a step timeout ends as a failed step,
  which Notify reads as already reported (`tests/test_workflows.py`).
- **Shared stack**: CI uses the running `mlops` compose stack and the same image tags as manual commands,
  and never starts or recreates services. Do not run pipeline or release commands by hand while a job runs.

## Approval interface

The human step between the automatic checks and a release, built for a viewer who is not an engineer
(`approval_ui/`, Streamlit 1.66, http://localhost:8501).

- **Runs**: every run, newest first (or only those waiting), with the pipeline that produced it (classic or
  agentic), a plain-language status (waiting for a
  decision; approved, waiting for release; approved, in production; rejected; stopped by the checks;
  failed), the reason in one line, how long it took and who started it. For the selected run: a short
  summary, the steps with their times, the **checks per rule** (measured value, limit, what it measures),
  the reports (Evidently drift reports shown in the page, evaluation and run record as JSON, links to the
  MLflow training run and the CI run) and the decision. For an agentic run, also the concerns the agents
  raised (in a warning box, with the agent and the step) and the QA agent's approval summary, both shown as
  the agents wrote them, as text (never rendered as Markdown); a run an agent stopped says which agent; and
  "How the agents decided": each agent's own decision and rationale, step by step, noting when the gate or
  the safety guard overrode it.
- **Approve / Reject**: decision, full name and reason, then a confirmation step that repeats the run, the
  decision and the name; only then is anything written. It calls `tools/approval.py`, the function the
  command line uses: the registry checks (awaiting approval, name and reason required, written once;
  on approve, `models/production.json` points at the candidate), then the approval record, validated and
  written once. A refusal (for example, someone decided in the meantime) is shown as is. After an
  approval it links to the Release workflow; it never deploys anything itself.
- **Releases**: what serves now (from the latest deployment report), a live check of the model API's
  `/health`, and every release with its outcome in words, its pipeline, who decided and its canary checks;
  for an agentic release, the release agent's concerns, release summary and decision, as text.
- **What it does not show**: the gate configuration (file, hash, switched-off rules). Only rules that ran
  are listed, as in the Discord messages; upload ids stay neutral (no scenario names).
- **Least privilege** (`infra/iam/policies/approval-ui.json`, user `approval-ui`): reads run records,
  QA reports, deployment reports and the registry's facts (never a model file, never any data); writes only
  the two `approval.json` files and `production.json`; no delete, no MLflow (not on its network), no cluster
  credential, only the `storage` network, port bound to `127.0.0.1`. `tests/test_access_ui.py` proves it
  live in its container, including that it may move the production pointer, without moving it (a
  conditional write that the existing pointer refuses, after a denied key showed the permission is checked
  first), and renders the real page from the image. `tests/check_compose_isolation.py` checks the service.
- **Image**: the `ui` target of `infra/pipeline/Dockerfile`, the pipeline image plus Streamlit and 7
  dependencies from `infra/ui/requirements.lock.txt`, resolved against the pipeline lock
  (`infra/ui/update_lock.sh`), so it runs the same code and no pipeline package moves; the step images
  never contain a web server. Usage statistics, file watcher and developer menu are off.
- **Tests**: `tests/test_approval.py` (the shared path: the command line and the interface store the same
  documents), `tests/test_approval_ui.py` (statuses, checks in words, the gate configuration never shown,
  the policy) and `tests/test_approval_ui_app.py` (the page driven headless: confirmation before any write,
  reject, go back, missing fields, a refused decision).
- **Trust**: no login. Like the command line, it is for the person at this machine: the port is bound to
  localhost, and every decision records the name typed and is kept for good.

## Agentic pipeline

Phase 4: Block I built the framework and the data agent, Block J the training and QA agents and the approval
summary, Block K the release agent and the integration (Pipeline workflow input, the pipeline and the agents'
reasons in the interface). Smoke runs of each in [`experiments/agentic.md`](experiments/agentic.md).

**Same stages, other decision layer.** `pipeline_classic/steps.py` hands every decision point to a decision
layer with the same functions: `pipeline_classic/rules.py` (fixed rules) or `pipeline_agentic/layer.py` (LLM
agents). `python -m pipeline_agentic.steps <stage>` runs a stage with the agents, in the same step container
with the same identity: the data agent with the data identity, the training agent with training's, the QA agent
with QA's, so least privilege holds unchanged. Each decision point receives the evidence an agent reads (the
fixed rules ignore it), and what an agent returns besides the decision (concerns, LLM usage, its review) goes to
the run record. The run-record schema is the same for both pipelines, and so is the orchestrator:
`pipeline_agentic/run.py` is `pipeline_classic/run.py` with the agents' layer, plus one check (every stage with a
decision must come from the agent definition this commit records, or the stage is recorded as failed). Runs are
stored, announced and approved exactly like classic ones.

| Agent | Container | Evidence (its tools) | Decides | Floor |
|---|---|---|---|---|
| Data | data | `get_data_profile` (the raw upload's profile), `get_quality_checks` (data gate, rules that ran) | proceed, escalate, stop | data gate |
| Training | training | `get_training_results` (cross-validated and training-data metrics, training parameters; never the holdout) | proceed, escalate, stop | none: no gate at training |
| QA | qa | `get_evaluation` (holdout performance, fairness, robustness, comparison with production, drift summaries; no storage references, no HTML), `get_quality_checks` (QA gate, rules that ran) | request_approval, escalate, stop; writes the approval summary | QA gate |
| Release | release | `get_deployment` (the model released, what served before, the canary's size and state, the stable re-checks after an automatic rollback), `get_release_checks` (the canary checks as they ran). Never the human approval, the image's fault label or another run's id (shown as "the previous model") | promote, rollback; writes the release summary | canary checks |

**The approval summary.** Before the QA agent asks for approval or escalates, it must call
`write_approval_summary`: a short plain-language paragraph for the approver, written after reading the evidence
(the tool refuses before that). It is kept in the run record (`outputs.agent.approval_summary` of the QA stage)
and the approval interface shows it under the run's own status text, with the agents' concerns above it, as
written (shown as text, never as Markdown). The Discord message of the run lists the concerns too (still one
message per run).

**The release agent.** It decides the release of an approved agentic run, at the canary decision point of the
shared release tool, in the release container with the release identity (the only one that may change the
cluster). Release refuses anything without a recorded human approval before any agent runs. A failed check
rolls the canary back at once (automatic rollback, unchanged); the agent then explains it, and its decision is
rollback whatever it chose (`decided_by: canary_checks` when it chose promote). On passing checks it decides
promote or rollback; an agent that does not decide rolls back (`agent_guard`). Before deciding it must write
the release summary, a plain-language paragraph for the people responsible for the service, kept in the
deployment report (`decision.agent.release_summary`) and shown in the interface's Releases tab. Its concerns go
to the report and to the release's one Discord message. No escalate: no human step follows a release. Manual
rollback stays an operator's decision, with no agent. A classic run is released with the fixed rule, an agentic
one with the release agent (the host reads the run's pipeline from the registry); `tools/release.py` refuses a
run from another pipeline, and the release step refuses a decision layer other than the one the host named.

**The agent loop** (`agents/graph.py`, LangGraph 1.2.18): `model` sends the conversation to the LLM, `act`
runs the tools it called and feeds the results back, until the agent's decision tool succeeds. The LLM is
called over plain HTTP (`agents/llm.py`, Ollama `/api/chat`, as in Block E): `qwen3.5:9b`, thinking off,
temperature 0, seed 2026, `num_ctx` 8192 for every agent (one size, so Ollama does not reload the model between
stages; already at 8192 it keeps 0.8 GB of the 6.4 GB model on the CPU), at most 1024 output tokens.

| Rule | How |
|---|---|
| Gate floor | The deterministic gate always runs. If it failed, the stage stops whatever the agent decided (`decided_by: quality_gate` when the agent did not choose stop itself). An agent can never pass what the gate failed. At release the canary checks are the floor (`canary_checks`), enforced again in `tools/release.py` for any layer. |
| Fail closed | The run stops (`decided_by: agent_guard`) with the reason recorded when an agent does not decide: a plain answer where a call was needed, more than 4 calls in one message, the LLM call limit (10) or the time limit (300 s; 120 s per call), an unreachable model, a reply cut at `num_predict`, a conversation too long for `num_ctx`. At release the same cases roll the canary back. A crashing tool is a bug: the stage fails. |
| Decisions | Each pipeline agent decides stop, escalate, or the stage's way forward (proceed at data and training, request_approval at QA); the release agent, promote or rollback. Escalate continues the run and sends its concerns to the human approver; it is recorded as the way forward with `details.agent_decision: escalate`, and the concerns in the record's `concerns`. |
| Tool rules (Block E) | One implementation for every agent (`agents/stage_agent.py`). Every tool checks the ID it receives (the upload or the run under review) and returns a clear error for another one; results hold what the descriptions promise; a decision is refused until every evidence tool has been read, an escalation until a concern has been raised, the QA agent's request_approval or escalate until it wrote the approval summary and any release decision until the release agent wrote the release summary (both refused before the evidence was read), and a decision sent together with other calls. A refused call goes back to the model, within the limits. |
| Visibility | Agents see evidence only (`agents/evidence.py`): the data profile, the training metrics and parameters, the QA evaluation without its storage references, and the gate results of the rules that ran. Disabled rules are omitted, not shown as skipped; the gate path and hash, experiment metadata, run records, other runs' ids and HTML reports never reach them. Enforced in the agents' tools, which read only what the stage hands them. `tests/test_agent_visibility.py` searches everything sent to the model, for every scenario under the study gate and the ablation (QA: those that can reach it), and the live access tests run the data agent's tools on a real upload in the data container and the QA agent's on a real evaluation in the QA container. The release agent's view is tested on releases of a healthy image and of both failing-deployment images. |
| Blind prompts | `agents/prompts/<agent>.v<N>.md`: role and general responsibilities only, no word pointing at a fault scenario, data or deployment (checked by a test). The QA agent's tool descriptions may say "fairness" and "drift", which name what its tools return and appear in its gate rule names anyway; its prompt may not (chosen by the owner, 2026-10-30). `agents/definitions.py` hashes each prompt and each full definition (prompt, task, tools, LLM settings, limits) into the run record's `decision_layer`; a stage whose agent ran another definition fails. Frozen before Phase 5: a later change gets a new version and a logged reason. |

What the run record keeps per agent stage: `llm` (calls, input and output tokens, latency) and
`outputs.agent`: definition hashes, the Ollama version and model digest that answered, the agent's decision,
rationale and concerns, every tool call (refused ones included), every LLM call (latency, model load time,
tokens) and the transcript (without the system prompt, which is in the repository).

What the deployment report keeps of the release agent: in `decision`, its concerns, LLM usage and `agent` (the
same fields as a stage's, with `release_summary`). Schema 2, unchanged.

Tests use a deterministic fake LLM (`tests/fake_llm.py`); smoke runs use the real model.

## Design choices

- **Model** (`tools/training.py`): `HistGradientBoostingClassifier`, scikit-learn defaults, early stopping off
  (no randomness in the fit: the same data always gives the same model). It ranks clients clearly better than
  logistic regression (holdout ROC AUC 0.79 vs 0.74 in Block C), uses the repayment-status codes and the
  undocumented education/marriage codes as they are (the latter as categories), and needs no scaling or
  encoding choices. No tuning: the study compares decision layers, not models. `sex` is never an input, only
  used to measure fairness; `id` is an identifier.
- **Cleaning** (`tools/data.py`) only does what needs no judgment: drop exact duplicate rows, drop rows with a
  missing value, cast to int64, sort by id; every removed row is counted. Imputing or mapping a renamed column
  would be a judgment call, so the data gate stops the upload instead.
- **skops model files**: loading a pickle can run arbitrary code, loading a skops file only builds the types
  on an explicit allow-list (`TRUSTED_TYPES`). skops output is not byte-identical across runs, so the model
  file's SHA-256 proves integrity and lineage, while reproducibility is shown by the prediction fingerprint
  (SHA-256 of the holdout scores), recorded for every run.
- **Evidence apart from rules**: `tools/evaluation.py` never reads the gate config, so its output (metrics,
  fairness, robustness, drift) can be shown to agents as is; the gate decides, the evidence informs.
- **Robustness threshold 0.02**: the Block D models lose 0.005 to 0.008 ROC AUC at worst (repayment status
  off by one for 10% of rows); 0.02 is about 2.5 times that and twice the regression the gate already refuses
  against production, so it stops a clearly fragile model without reacting to noise of that size.

- **Custom MLflow image** (`infra/mlflow/Dockerfile`): the official image lacks boto3 (S3 artifacts) and
  Flask-WTF (basic-auth). We add only those, pinned, and run as non-root. The `-full` variant would also
  bring Azure SDKs, the LLM gateway and other unpinned extras.
- **Proxied artifacts** (`--serve-artifacts`): clients send artifacts to MLflow over HTTP; only the MLflow
  server holds storage keys for `mlflow-artifacts`. Training never holds keys that can write artifacts.
- **Quality checks in plain pandas** (`tools/quality_gate.py`), not Great Expectations: each rule is a few
  lines whose definition is exactly what the code computes. Great Expectations is not in the image.
- **Python 3.13 in the pipeline image**: the newest version that every planned package declares support
  for (Evidently and LangGraph stop at 3.13; NumPy and SciPy need >= 3.12).
- **Pinning**: images by tag and digest; Python packages as direct pins (`requirements.txt`) plus a full
  lock (`requirements.lock.txt`). The pipeline lock is resolved inside its base image by
  `infra/pipeline/update_lock.sh`. The host `.venv` (Python 3.14) is only for the smoke test.
- **Local only**: library telemetry and LangSmith tracing are disabled in the pipeline image; Ollama is reached from containers
  at `http://host.docker.internal:11434`. WSL runs in NAT mode, so Ubuntu itself does not use Ollama.
