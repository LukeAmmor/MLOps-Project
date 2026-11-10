# Agentic MLOps pipeline for any tabular dataset

Final project for the Cloud & IA course at Université Mundiapolis, to be extended into a research paper.

**Direction since Nov 5, 2026:** one agentic MLOps pipeline that works on any tabular CSV (binary or
multiclass classification, regression), with a human approver at every step. Each step follows the same
five stages: PROFILE (deterministic pandas facts), RECOMMEND (an LLM agent ranks 2 to 3 options from a
typed tool catalog), DECIDE (the human picks, edits or asks the agent), EXECUTE (the approved tool runs),
RECORD (write-once audit log and MLflow). If the agent fails, the human decides from the profile and the
full catalog. The full brief is [`CLAUDE.md`](CLAUDE.md).

**Where it stands:** Phase 6 restructured the repository (Block 0 inventory:
[`docs/phase6_block0_inventory.md`](docs/phase6_block0_inventory.md); Block 1: the old pipelines removed,
the shared infrastructure moved). Phase 7 built the generic core: ingest and profiling, the tool catalog,
the LangGraph graph with a human decision at each step (Blocks I to K), and the step agents with the
generic quality gate (Block L): at each step an agent recommends 2 to 3 catalog options with reasons, or
explains the results, and the person decides from the command line (Streamlit in Block M). The shared infrastructure runs as before: storage
with per-step identities, write-once records, registry, human approval, the canary release on
Kubernetes, CI and notifications.

Demonstration dataset so far: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350)
(30,000 rows, CC BY 4.0). It is never committed; it lives in `~/data` and in the `raw-data` bucket.

## Status

- [x] Phase 6, Block 0: tag `classic-final`, inventory of the old code and its credit-dataset assumptions
- [x] Phase 6, Block 1: classic and agentic pipelines removed (kept at tags), shared infrastructure moved
  to `host/` and `pipeline/tasks.py`, one fixed canary rule for every release, workflows only for the owner
- [ ] Phase 7: generic core
  - [x] Block I: ingest any CSV, deterministic profile (column kinds the person may retype, task type,
    leakage, issues), stored by SHA-256
  - [x] Block J: tool catalog with typed parameters (row operations, split, fitted transforms, models
    and Dummy baselines, metrics)
  - [x] Block K: the pipeline as a LangGraph graph that waits for a person in a saved checkpoint, see
    [Pipeline graph](#pipeline-graph)
  - [x] Block L: step agents (recommend only, validated, fail-safe), number check, chat backend, generic quality gate
- [ ] Phase 8: interface and serving (M, N); Phase 9: generality and evidence (O); Phase 10: delivery

Old direction (classic vs agentic comparison on the credit dataset), closed on Nov 5, 2026. Its code is
at tag `classic-final` (agents as frozen for Phase 5: `agents-frozen-v1`); its logs and results stay in
`experiments/`:

- [x] Phase 1: core services (RustFS object storage, MLflow tracking), smoke tests, LLM tool-calling check
- [x] Phase 2: classic pipeline
  - [x] Block A: containerised runtime, per-step identities and least-privilege access
  - [x] Block B: datasets (canonical table, fixed holdout, v1/v2) and five fault scenarios, see [`experiments/scenarios.md`](experiments/scenarios.md)
  - [x] Block C: quality gate (`configs/quality_gate.yaml`, rules switchable, an ablation gate until Phase 6), with the scenario mapping kept out of the pipeline image
  - [x] Block D: shared tools, classic pipeline, run records, baseline runs (results in [`experiments/scenarios.md`](experiments/scenarios.md#classic-pipeline-runs-block-d))
  - [x] Block E: tool-calling evaluation (five agent-like tools, single and multi turn, thinking on/off; results in [`experiments/toolcall_eval.md`](experiments/toolcall_eval.md))
- [x] Phase 3: completing the classic pipeline
  - [x] Block F: model API, canary release on Kubernetes with automatic and manual rollback, deployment reports (see [Release](#release-kubernetes); runs in [`experiments/deployments.md`](experiments/deployments.md))
  - [x] Block G: CI/CD on a self-hosted runner and Discord notifications (see [CI/CD](#cicd-github-actions); runs in [`experiments/ci.md`](experiments/ci.md))
  - [x] Block H: approval interface (replaced by the Block M [interface](#interface); live check in [`experiments/approval_ui.md`](experiments/approval_ui.md))
- [x] Phase 4: agentic pipeline (see [Agent framework](#agent-framework); runs in [`experiments/agentic.md`](experiments/agentic.md))
  - [x] Block I: agent framework (LangGraph loop, fail closed, gate floor, visibility), data agent, smoke runs
  - [x] Block J: training and QA agents, approval summary, concerns in the interface and on Discord, smoke runs
  - [x] Block K: release agent, integration (Pipeline workflow input, pipeline and agents' reasons in the interface), smoke runs through approval and release
- [x] Phase 5: pre-registered comparison, 140 pipeline runs and 30 releases (tag `phase5-preregistration`; report in [`experiments/results/phase5/analysis/report.md`](experiments/results/phase5/analysis/report.md))

## Layout

| Path | Content |
|---|---|
| `infra/` | Compose stack, MLflow, pipeline and release images, IAM policies, bootstrap jobs, Kubernetes namespace and release identity (`k8s/`) |
| `configs/` | Declarative settings: `quality_gate.yaml` (the generic gate: beats the Dummy baseline by a margin, minimum rows, maximum missing rate, target present, optional group gap); `phase5/quality_gate.yaml` (the Phase 5 study gate, unchanged) |
| `pipeline/` | Code that runs in the step containers: `tasks.py`, the container entry point (`python -m pipeline.tasks <task>`): the data tasks (ingest, profile), the registry tasks (register, record the gate decision, approve) and the release tasks; `ingest.py` (read any CSV, refuse what cannot be taken, store the file by SHA-256), `profiling.py` (deterministic profile: column kinds, target task type, leakage, issues, compact agent summary); `catalog/`, the tool catalog (everything the pipeline may execute, with typed parameters: row operations, split, fitted transforms, models and Dummy baselines, metrics, and each step's decision options); `steps.py` (the eight steps: facts, options, checks, execution) and `flow.py` (the LangGraph graph, its SQLite checkpoints, the tasks advance and check_decision) |
| `host/` | Host side, standard library only, no credentials: `containers.py` (starts one-shot step containers, image build, recorder, who started it), `release.py` (release command), `approve.py` (human approval command), `notify.py` (Discord messages and CI job summaries); the graph's host side: `runs.py` (run folders, start, status, show, retry), `watcher.py` (starts the container that continues a run), `decide.py` (a person's decision, checked then filed; `--custom` logs a request no catalog option does), `chat.py` (a question to the agent at a pause) |
| `agents/` | `recommend.py` (the step agents: one recommender, step instructions in `prompts/`, validation, fail-safe, chat), `numbers.py` (flags numbers in an agent's text that it was not given), `llm.py` (Ollama client, the fixed LLM settings), `loop.py` (LangGraph tool loop that fails closed; kept, unused by the step agents) |
| `tools/` | Shared tools: `storage`, `datasets`, `run_record`, `audit` (one record per decision), `registry`, `approval` (the one approval path), `release`, `model_file`; credit-dataset tools made generic in place during Phase 7: `data`, `training`, `evaluation`, `quality_gate` |
| `serving/` | FastAPI model API (`app.py`), its image (one approved model baked in), and deliberately broken variants for the failing-deployment scenarios (`faults/`) |
| `approval_ui/` | Streamlit interface (Block M): `pages.py` (Runs, Decision, History), `view.py` (wording), `editor.py` (parameter editor from the catalog), `agent_chat.py`, `store.py` (the mailbox, its only storage) |
| `.github/workflows/` | CI/CD on the self-hosted runner, every job for the owner only: `tests.yml` (every push), `release.yml` (started by hand) |
| `experiments/` | History of the old direction: logs (`*.md`), results, dataset design (`datasets.yaml`), manifests, `canary_routing_probe.py`. Not in the pipeline image; mounted only into `setup` and `unit-tests` |
| `docs/` | Restructure notes and report material |
| `tests/` | Unit tests (tools, tasks, host, release, agent framework with a deterministic fake LLM, approval interface, workflows), access and isolation tests, runtime compatibility, smoke tests |

## Running it

All commands run in WSL Ubuntu from the repository root.

```bash
# First time (and after pulling a phase that adds secrets): create or complete .env
python3 infra/init_env.py

# Start core services; init jobs create buckets, RustFS users and MLflow users
docker compose --env-file .env -f infra/docker-compose.yml up -d --build --wait

# A pipeline run. The watcher moves runs forward; stop it any time, nothing is lost. It posts on
# Discord when a run waits for a person, fails or finishes, if DISCORD_WEBHOOK_URL is set
python3 -m host.watcher [--interface] [--no-notify] # in its own terminal; --once: do what can be done, exit
python3 -m host.runs start data.csv [--by "Name"]   # builds the images, files the start request
python3 -m host.runs start-stored <name or SHA-256> --by "Name"   # a dataset already stored (Pipeline workflow)
python3 -m host.runs status                         # every run and where it stands
python3 -m host.runs show <run_id>                  # the pause: facts, the agent's options, the catalog
python3 -m host.chat <run_id> "a question"          # ask the agent; it answers, may re-rank, runs nothing
python3 -m host.decide <run_id> <option> ['<JSON parameters>'] --by "Full Name"
python3 -m host.decide <run_id> --custom "a request in your own words"   # logged, never executed
python3 -m host.runs retry <run_id>                 # after a failure has been looked at

# A run's model reaches production at its promote step, in the interface. Fallback for the runs
# registered before that step existed (classic v2 and the Phase 5 runs): records the decision only
python3 -m host.approve <run_id> --decision approve|reject --approver "Full Name" --reason "..."

# Interface (Streamlit, own identity, localhost only); restarts with Docker once started. The watcher
# serves it with --interface: python3 -m host.watcher --interface
docker compose --env-file .env -f infra/docker-compose.yml --profile ui up -d --build --wait approval-ui

# Audit summary for the report (operator, setup credentials, reads only): per step, how often the person
# followed, edited or overrode the agent, had no recommendation; fail-safe, retry, custom and chat counts
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup python -m tools.audit_summary [--include-tests]

# Correct the approver's name of a recorded approval (operator, setup credentials). Adds
# approval_correction.json next to the approval and its record; nothing recorded is rewritten
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup python -m tools.registry \
    correct-approver <run_id> --corrected "Name" --corrected-by "Name" --reason "..." --written-by "..."

# Kubernetes, once (operator, admin context of Docker Desktop's cluster): namespace, release
# identity and the three Services; writes the release token into .env. A model is released inside
# its run (steps release and promote). An operator can only roll back or retire a family (also the
# Release workflow).
python3 infra/k8s/setup_cluster.py
python3 -m host.release status [--family NAME]                 # what each endpoint serves
python3 -m host.release rollback --family NAME --reason "..."  # that family's stable back to its previous revision
python3 -m host.release retire --family NAME --reason "..."    # that family's endpoint scaled to 0, free again
curl -s localhost:8080/schema                       # what a request must carry for the family on this endpoint (8080 to 8082)
curl -s localhost:8080/predict -H 'content-type: application/json' -d '{"records": [{"<field>": "<value>"}]}'

# Run one step container (same image, each with only its own credentials)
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
| Model API (Kubernetes), one family per port | http://localhost:8080, 8081, 8082 (`/health`, `/ready`, `/model`, `/schema`, `POST /predict`) | none |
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
| `release` | – | – | read | write | – | `model-serving` only (Role) |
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
- **Setup credentials**: operator jobs (access-test probe cleanup, approval corrections; the Block B dataset
  preparation and fault injection ran there too) run in the `setup` service with the RustFS root keys. It is
  not a pipeline step.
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
  container. Since Block M no identity reads them; the interface shows the audit records the watcher
  publishes to its mailbox.
- **Write-once records**: run records, approval records and registry facts are stored with a conditional
  write (`If-None-Match: *`, `tools.storage.put_new`), so the server refuses to replace an existing object,
  even for the write-only recorder, which cannot see whether the key exists (RustFS 1.0.3, tested live in
  every container). A wrong recorded value is never rewritten: the operator adds a correction next to it
  with setup credentials (the registry policy denies correction keys), and `tools/registry.py` readers
  apply it while keeping the recorded value.
- **Kubernetes**: only `release` holds a cluster credential, a token of the `release` ServiceAccount
  (`infra/k8s/release-rbac.yaml`), written to `.env` by the operator setup and passed to that service
  alone; only its image contains kubectl. Its Role, in the `model-serving` namespace only, lets it
  read and roll the two serving Deployments (by name), create them the first time, read pods and
  ReplicaSets, and reach pods through the API server's proxy for the checks. It cannot delete
  anything, exec into pods, read Secrets, create pods or Services, touch RBAC or the quota, or act in
  any other namespace. Every container can reach the API server, but without that token every
  request is refused (401/403). The namespace enforces restricted Pod Security and a resource quota,
  and serving pods get no service account token. Tested in every container (`tests/test_access.py`,
  `kubectl auth can-i` for each allowed and denied verb).
- **Discord webhook**: `DISCORD_WEBHOOK_URL` in `.env` is read only by the host-side notifier
  (`host/notify.py`); no container receives it (`tests/check_compose_isolation.py`).
- **Study reference data** (`processed-data/reference/`: canonical table and fixed holdout): written by
  setup, readable only by QA. The `data` and `training` policies carry an explicit Deny on it, so
  training can never see the holdout and no step can change it.
- **Access-test probes** (`_access-probe/`) exist only while `run_access_tests.sh` runs; the setup job
  then deletes them with every version and delete marker, so versioned buckets hold only real lineage.
  Pipeline code lists buckets only through `tools.storage.iter_objects` / `iter_object_versions`, which
  skip that prefix at the root and as a folder under a prefix (`runs/_access-probe/`, ...); `tests/test_storage.py` fails on any raw boto3 listing call in pipeline code.

## Tasks and the host side

The host (`host/`, standard library only) holds no credentials: it starts one-shot containers. Each
container call is a **task** of `pipeline/tasks.py`, run in its step's container with that step's
identity, JSON on stdin and one JSON line on stdout; data moves between steps only through the buckets,
checked by SHA-256 on every read. A task never decides anything: what to do comes in its inputs (a
person's decision, or the fixed canary rule). The pipeline image holds `pipeline/`, never `host/`.

| Task | Step | Does |
|---|---|---|
| advance | the step owning the run's next node | starts a run (data) or continues it with a decision; see [Pipeline graph](#pipeline-graph) |
| check_decision | the step the run waits at | checks a decision against the catalog and the data, changes nothing |
| ingest, profile | data | store a CSV and profile it; profile again with the person's choices (Block I) |
| register | registry | copies a model from MLflow to `models/candidates/<run>/` after checking its hash, with metadata |
| record_gate_decision | registry | records the QA gate result and decision next to the candidate (made generic in Block L) |
| approve | registry | records a person's decision on a candidate with no input schema; on approve, the old `models/production.json` points at it |
| find_dataset | data | a dataset already stored, by name or SHA-256 (the Pipeline workflow) |
| release_prepare, release_rollback, release_retire, release_failed, release_status | release | see [Release](#release-kubernetes) |

Production changes only by a person's decision: at a run's promote step, or through `host/approve.py` (`tools/approval.py`) for older candidates. The registry refuses a candidate that did not pass the QA
gate, records the approval, and moves the pointer of the model's family, `models/production/<family>.json` (versioned: that family's promotion history). A candidate with no input schema has no family and moves the old `models/production.json` instead. A test run never writes any of them.
`tests/test_host.py` checks that the host names only tasks that exist, each in its own step, and that the
image's dirty-tree check covers everything the image copies.

## Pipeline graph

The pipeline (`pipeline/flow.py`, `pipeline/steps.py`) is a LangGraph graph of nine steps, each with the
same five stages: PROFILE, RECOMMEND, DECIDE, EXECUTE, RECORD.

| Step | Identity | The person decides |
|---|---|---|
| ingest | data | the target, the task type, columns to retype, columns to leave out, an optional sensitive attribute |
| cleaning | data | the cleaning plan: row operations (before the split) and fitted transforms (inside the model) |
| split | data | the test size (stratified for classification, seed 2026) |
| model | training | the model and its parameters (the task's three models) |
| train | training | to train and evaluate (model and Dummy baseline, per-group metrics) |
| gate | qa | to approve registration, offered only when the gate passed (`configs/quality_gate.yaml`) |
| registry | registry | to register the model as a candidate (production does not change) |
| release | release | to deploy the model (the serving image is already built): as a canary beside its family, or on a new endpoint for a new family, as the step says; any failed check rolls it back automatically and ends the run |
| promote | release, then registry | whether to promote the model on its endpoint, after the agent explains its checks; refusing needs a reason and removes the new pod |

`stop_run` (with a reason) is offered at every step but promote, where a canary is running and the way out is to refuse it. At RECOMMEND the step agent reads the step's facts,
its catalog options and the run's earlier decisions (see Step agents below); the full catalog is always
shown beside its options.

**How a paused run is saved and resumed.** Nothing keeps running while a run waits for a person:

1. A run is a LangGraph thread whose id is the run id. After every stage, LangGraph saves the run's
   state (a checkpoint) in one SQLite file on the Docker volume `mlops-graph-state`. The state holds
   references and small text, never data or model files: references (bucket, key, SHA-256) to the data
   and model files, the decisions, small facts, and the agent's text (its raw response, the chat).
2. At a DECIDE stage the graph calls `interrupt()`: the checkpoint records the question (the facts and
   the options), and the container exits. The run can wait for hours, or across a reboot.
3. The person reads the pause (`host.runs show`) and decides (`host.decide`). The decision is checked
   in the step's own container (an option shown, typed parameters, fits the data). A refused decision
   is not filed: the run stays paused exactly as it was, and the refusal goes into the audit record.
4. The watcher (host side) sees the filed decision and starts the container of the step's identity.
   That container opens the SQLite file, checks the decision again, hands it to the graph, which goes
   on from the saved checkpoint: EXECUTE, RECORD, then the next steps of the same identity, up to the
   next DECIDE, where it saves and exits again. Before a step of another identity, the graph stops at
   a breakpoint; the watcher then starts that identity's container.
5. The recorder (write-only) stores each audit record once in `reports/runs/<run>/audit/` and logs it
   to MLflow (`pipeline-audit`).

Stopping the watcher, or the machine, loses nothing: on start, the watcher reads every run's real state
from the checkpoints (a container with no credentials and no network) and repairs its folders. A
container stopped in the middle of a stage leaves the checkpoint of the last finished stage, and the
next container runs that stage again (each stage is written so that running it twice is safe). One
container at a time updates the file (a lock); several paused runs share it, one thread each. No
container gets the Docker socket: only the watcher starts containers.

## History: the classic and agentic pipelines

Until Nov 5, 2026 the project compared two pipelines on the credit dataset, built from the same tools:
a classic one (fixed rules) and an agentic one (data, training, QA and release agents on LangGraph, with
the gate as a hard floor). Their code is at tag `classic-final`, the agents as frozen for the Phase 5
comparison at `agents-frozen-v1`. The logs stay in `experiments/` (Blocks B to K: `scenarios.md`,
`toolcall_eval.md`, `deployments.md`, `ci.md`, `approval_ui.md`, `agentic.md`; Phase 5: `phase5.md` and
`results/phase5/analysis/report.md`). The run records, approvals and deployment reports they wrote stay in
RustFS, write-once, and the approval interface still shows them.

## Release (Kubernetes)

A model reaches the cluster inside its run, as two steps of the graph, each after a person's decision
(`pipeline/steps.py` Release and Promote). The host holds no credentials and only builds the serving image
(`host/release.py` `prepare_image`, called by the watcher before the release step); the release step container
(`tools/release.py`) is the only one with a cluster credential. The fixed rule is a floor: any failed canary
check rolls back with no person needed; passing every check only earns the person's decision.

| Phase | Where | Does |
|---|---|---|
| prepare | release container | refuses unless a person let the candidate through the gate, its model file matches the SHA-256 recorded at registration, and it has its input schema and smoke sample; hands over the verified files |
| build, push | host | serving image = serving code + that model file + its input schema (`serving/Dockerfile`), pushed to the local registry; deployed by digest. A failed build stops the run |
| place | release container | which endpoint: a model that can replace what an endpoint serves goes beside it; any other is a new family on a free endpoint (see below). Told to the person at the release step, checked again when the deployment starts |
| canary | release container | one canary pod next to the 3 stable pods behind its family's Service, so about 25% of the traffic once it is ready (a new family has no stable version: the pod alone) |
| checks | release container | canary ready; on every canary pod, health (serves the expected model, image commit and track) and smoke predictions (its answers on the candidate's 6 sample rows equal the outputs recorded with it); then 24 requests through the Service: all answered, some by the canary, its answers correct. Stops at the first failure |
| automatic rollback | release container | after a failed check, at once and before any decision: the canary is scaled to 0, stable untouched and re-checked. A wrong canary never keeps serving |
| decide | the person, in the interface | the promote step: the agent explains the checks, the person promotes or refuses. After a failed check the decision can only be rollback: `tools/release.py` refuses a promote from whatever decides |
| promote / roll back | release container | promote: the stable Deployment rolls to the new version one pod at a time with none down, every stable pod is checked again (if one fails: back to the previous revision), the canary is scaled to 0. Roll back chosen on passing checks: as the automatic rollback |
| record | registry container | the person's decision into the registry (`approval.json`; a promotion also moves `production.json`). A test run writes neither |
| report | release container | `reports/deployments/<deployment_id>/report.json`, written once: target and its approval, the pipeline that produced it, image, cluster state before and after, every phase with times, every check, the decision and who made it (reports from before Phase 6 may hold the release agent's concerns, review and release summary), the outcome |

- **Startup check in the pod**: the release step sets `MODEL_SHA256` and `MODEL_SCHEMA_SHA256` in the
  Deployment from the registry; the API refuses to start unless the baked files have those hashes, then
  loads the model with the pipeline's allow-list (`tools/model_file.py`). A pod can serve only the files the
  registry recorded.
- **Any dataset**: the API knows no columns. It builds its request from the schema saved with the model:
  `GET /schema` lists the fields, `POST /predict` takes `{"records": [...]}` (1 to 1000) and answers
  `{"class", "probabilities"}` or `{"value"}`; a bad field gets a 422 naming the record and the field.
- **Smoke sample**: 6 rows of the test split with the model's outputs, computed at training
  (`pipeline/smoke.py`: each class in turn for a classification, evenly spaced along the target for a
  regression), stored with the candidate. These are the only rows of a dataset the release identity reads.
- **One family per endpoint**: three addresses are prepared in advance (`localhost:8080` to `8082`, Services
  `model-api-1` to `model-api-3`), each with its own stable and canary Deployments. A family is what a client
  sees: the target, the task type, the classes, the field names and kinds (`tools/family.py`, saved with the
  candidate). A new model joins a family only if that is identical and it accepts empty every field the current
  model accepts empty; otherwise it is a new family, so a canary never mixes two contracts. Which empty values
  and which categories a model knows stay out of the identity, because they depend on the model and the data. The
  family name comes from the dataset's file name, numbered if taken, and is in every answer of the API. When all
  three endpoints are taken a release is refused, before any image is built, until a family is retired.
- **Failing-deployment scenarios** (`host.runs start-stored --test --fault`, `serving/faults/`): a real serving image plus one layer.
  `crash` exits at startup (its entry point names an app object that does not exist, a realistic
  misconfiguration): the canary never becomes ready, never receives traffic, and is rolled back with the
  pod's last log line (`Error loading ASGI app...`) from the pod status. Until Block K it printed a message
  naming the scenario, which the release agent would have read. `wrong_scores` is healthy and ready but its probabilities are reversed (a value is moved): only
  the smoke predictions catch it. The production image never contains this code.
- **Manual rollback**: `release rollback --family NAME --reason ...` puts that family's stable Deployment back on the revision
  before the current one (`kubectl rollout undo`), after re-checking that revision's model approval and
  file, then checks every pod; Kubernetes keeps the revisions (`kubectl -n model-serving rollout history
  deployment/model-api-1`). A revision that served another family is refused. The registry's production
  pointer does not move: what was approved stays recorded, the report says what the cluster serves.
- **Retiring a family**: `release retire --family NAME --reason ...` scales its endpoint to 0, free for another
  family. Refused while a canary of that family waits for a person. Nothing is deleted, and the pointer stays: if
  the family comes back, it keeps its name.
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

Two workflows (`.github/workflows/`) run on one self-hosted runner in WSL, `mlops-wsl`, registered by
the owner (runner v2.338.2; it updates itself, because GitHub stops sending jobs to outdated runners).
It runs one job at a time, so jobs queue instead of sharing the stack. Keep it running in its own
terminal: `cd ~/actions-runner && ./run.sh`.

| Workflow | Trigger | Runs | Job result |
|---|---|---|---|
| Tests | every push to `main`, or by hand | `tests/run_unit_tests.sh`, then `tests/run_access_tests.sh` (every identity, live stack and cluster) | red on any failure |
| Pipeline | by hand: a stored dataset (name or SHA-256), the approver, test run or not | files the start request and exits; the watcher and the interface do the rest | red only if the run could not be requested |
| Release | by hand: rollback or retire, a family, a reason | `host.release rollback` or `retire` | green rolled back or retired; red refused or failed |

To start one: GitHub, Actions, pick the workflow, Run workflow. The Pipeline and Experiment workflows of
the old direction were removed in Phase 6 Block 1 (tag `classic-final`).

- **Owner only**: the runner is on the owner's PC and a collaborator has write access, so every job
  carries `if: github.actor == 'LukeAmmor'`: anyone else's push or manual start gives a skipped job.
  `tests/test_workflows.py` checks every job of every workflow for exactly this condition.

- **Human approval stays outside CI**: a workflow only starts a run or rolls back. Every decision is
  taken in the interface, or with `host.approve` for older runs. No workflow step runs `approve`
  (`tests/test_workflows.py`).
- **Triggers**: a push starts the tests, so every change is tested on this machine before anything uses
  it. No trigger on new uploads: it would need polling or a GitHub token stored here.
- **Notifications** (`host/notify.py`, standard library only): the orchestrators post how every
  pipeline run ended (awaiting approval, with the QA rules and the approve command; stopped, with the
  failed rules; failed) and every release (promoted; rolled back automatically, with the failed check;
  manual rollback; family retired; unchanged; refused; failed), with what serves now and the link to the CI run. In CI the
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
  private; its one other writer cannot run a job (owner only, above).
- **Time limits**: every job has `timeout-minutes` (Tests 20, Release 30), and so does every step outside
  the orchestrators. The orchestrators bound their own waits (a task: 30 min by default, 15 min in release;
  HTTP 10 to 30 s; kubectl 60 s; pod readiness 120 s) and report a stuck task themselves; the job limit sits above those, and when it fires the job is cancelled and Notify
  posts it. An orchestrator step has no step limit of its own: a step timeout ends as a failed step,
  which Notify reads as already reported (`tests/test_workflows.py`).
- **Shared stack**: CI uses the running `mlops` compose stack and the same image tags as manual commands,
  and never starts or recreates services. Do not run pipeline or release commands by hand while a job runs.

## Interface

The human in the loop at every step (Block M; `approval_ui/`, Streamlit 1.66, http://localhost:8501).
Screenshots of a live run: [`docs/screenshots/`](docs/screenshots/) (Block M), and the same pages before
and after the interface rework of 2026-11-10:
[`docs/screenshots/interface-before-after/`](docs/screenshots/interface-before-after/). Built with
Streamlit's own components and bundled charts only (no extra package, no custom CSS beyond the theme).

- **Step bar** on every page: one badge per step, done steps checked, the current one marked "now".
- **Runs**: every run with its status in words (paused at step X, running, finished, stopped, failed) and
  the step bar; a form uploads a CSV (up to 50 MB) with the approver's name, which is
  recorded in every decision of that run.
- **Decision** (one page per pause): the step's facts first as visuals (metric cards for rows, columns,
  missing share and duplicates; a missing-values bar chart; the class balance chart, or a regression
  target's spread; colored badges for column kinds and flags: identifier, code-like, leakage, outliers),
  the full tables folded in expanders (all columns, all key facts, the facts exactly as the agent read
  them); the issues found; the agent's analysis in a chat bubble; ranked option cards titled by what
  they do ("Target: default payment next month (binary) · drop ID", "Model: histogram gradient boosting ·
  classes weighted equally"), the top one marked "Recommended by the agent", with its reason; numbers the
  agent wrote that are not in its facts ("not found in the facts, please verify"); a cleaning option that
  keeps a leakage-flagged column carries a warning ("keeps leakage-flagged columns: casual, registered",
  recorded in the audit as `recommendation.leakage_flags`; a warning, not a refusal). Edit on an option
  scrolls to the editor, which says "Editing option N (agent's rank N)" and lists what changed versus the
  agent's option ("sensitive: none → SEX"). Results as cards: the test metrics with the Dummy baseline
  beside each, per-group metrics as a bar chart when a sensitive attribute is set, and the confusion
  matrix (classification, up to 20 classes; saved in the train result). The full catalog, a custom request
  and Stop sit in expanders below the options; the chat uses chat bubbles. Decisions: choose an option, edit it, pick another catalog option, a custom request (logged,
  never executed), stop the run. Explaining steps (train, gate, registry, release) offer Confirm or Stop.
  A refused decision is shown with the step container's reasons; the run stays paused. After a decision:
  a toast, then a working panel with a spinner saying what happens now and next ("Training histogram
  gradient boosting on 24,000 rows, and its Dummy baseline...", "Then the agent explains the quality gate's
  verdict"), and the page moves to the
  next pause by itself, with a toast when it is ready.
- **History**: every pause of a run told as a story: the question, what the agent proposed, what the
  person chose (followed_agent in words, chat re-rankings included), refusals, the chat and the result.
- **Mailbox, not Docker** (`tools/mailbox.py`, bucket `interface`): the interface writes uploads and
  decision items once (`uploads/`, `decisions/`) and reads the runs' state (`state/`). The watcher, run
  with `--interface`, starts the relay container (identity `pipeline-relay`, interface bucket only), which
  publishes the state and returns what arrived; the host then handles each item as the command line does:
  a decision is checked by the step's container (`host/decide.py file_decision`), a custom request is
  logged, a chat turn is kept for the audit record, an upload becomes a start request. The data step reads
  the uploaded file itself and checks its SHA-256.
- **Chat**: the interface calls Ollama directly with the same agent code as the steps
  (`agents/recommend.py chat`); options it proposes are checked against the catalog, and again with the
  data when chosen. Nothing in the chat executes anything.
- **Least privilege** (`infra/iam/policies/approval-ui.json`): reads only `interface/state/`, writes only
  `interface/uploads/` and `interface/decisions/` (write-once), lists nothing, deletes nothing; no data,
  model, report, MLflow, cluster or Docker access; port bound to `127.0.0.1`. `tests/test_access_ui.py`
  proves it live and renders the page from the image; `tests/test_access.py` covers the relay and the
  interface bucket for every identity.
- **Tests**: `tests/test_ui_runs.py`, `test_ui_pause.py`, `test_ui_history.py` (each page driven with
  AppTest against an in-process pipeline), `test_ui_end_to_end.py` (a whole run through the pages with a
  scripted LLM), `test_ui_view.py` (the wording), `test_mailbox.py` (formats, relay, the host side).
- **Production**: the Block H approve/reject page is gone; registration, release and promotion are steps of
  the run. `host.approve` stays as the fallback for runs registered before the promote step existed.

## Step agents

One recommender (`agents/recommend.py`) serves every step; what differs is its instructions, prompt
files in `agents/prompts/` (`common.md` plus one per step, each with a version line). The system prompt's
SHA-256, the model and its digest, the raw response and the latency go into the audit record.

- **Recommending steps** (ingest, cleaning, split, model): one tool call, `submit_recommendation`, with a
  short analysis and 2 to 3 options, best first, each a catalog option, its parameters and a one-sentence
  reason.
- **Explaining steps** (train, gate, registry, release): `submit_explanation`, a short explanation of the
  results; the options stay confirm or stop.
- **Validation**: each option is checked as a person's decision is (an option of this step, valid
  catalog parameters, the step's check against the data). Invalid, repeated or extra options are dropped
  and recorded with the reason. No LLM, an LLM error or timeout (120 s), output that is not the expected
  tool call, or no valid option left: the fail-safe path (the full catalog, unranked), with the reason.
  The pipeline never waits on the agent.
- **Number check** (`agents/numbers.py`): every number in the agent's text must match a number it was
  given (equal once rounded or cut to the text's decimals, or as a percentage). The others are flagged
  next to the text and recorded; the check flags, it does not block.
- **followed_agent**, against the agent's latest ranking (the last chat answer with options, else the
  recommendation): `yes` (its top option, same parameters), `no` (another ranked option exactly, or another
  tool), `edited` (the top option's tool with other parameters), `no_recommendation` (nothing ranked: an
  explaining step or the fail-safe path). `custom` marks a request that maps to no catalog option
  (`host.decide --custom`): logged with the pause's record, never executed. `chosen_rank` keeps the
  chosen option's place in the ranking. `first_ranking` repeats the comparison against the agent's first
  ranking (before any chat), so a choice the chat changed stays visible.
- **Chat** (`host.chat`, Streamlit in Block M): the question goes to the paused step's container with the
  pause's facts, catalog and the chat so far; the agent answers and may return a new or re-ranked list,
  validated the same way. It runs nothing. The transcript goes into the pause's audit record.

## Agent framework

What stays of the Phase 4 agents:

- **The agent loop** (`agents/loop.py`, LangGraph 1.2.18): `model` sends the conversation to the LLM, `act`
  runs the tools it called and feeds the results back, until a terminal tool succeeds. It fails closed,
  with the reason recorded, on a plain answer where a tool call was expected, too many calls in one message,
  the LLM call limit or the time limit, or any LLM error.
- **The LLM client** (`agents/llm.py`): Ollama `/api/chat` over plain HTTP, as evaluated in Block E:
  `qwen3.5:9b`, thinking off, temperature 0, seed 2026, at most 1024 output tokens, `num_ctx` set by the
  caller (8192). A reply cut at `num_predict` or a conversation too long for the context is an error, never
  a silent truncation.

Tests use a deterministic fake LLM (`tests/fake_llm.py`); live runs use the real model. The v1 agents (data,
training, QA, release), their prompts, evidence views and the gate-floor rules are at tag
`agents-frozen-v1`, described in [`experiments/agentic.md`](experiments/agentic.md).

## Design choices

- **Model** (`tools/training.py`): `HistGradientBoostingClassifier`, scikit-learn defaults, early stopping off
  (no randomness in the fit: the same data always gives the same model). It ranks clients clearly better than
  logistic regression (holdout ROC AUC 0.79 vs 0.74 in Block C), uses the repayment-status codes and the
  undocumented education/marriage codes as they are (the latter as categories), and needs no scaling or
  encoding choices. No tuning: the old study compared decision layers, not models. `sex` is never an input, only
  used to measure fairness; `id` is an identifier.
- **Cleaning** (`tools/data.py`) only does what needs no judgment: drop exact duplicate rows, drop rows with a
  missing value, cast to int64, sort by id; every removed row is counted. Imputing or mapping a renamed column
  would be a judgment call, so the data gate stops the upload instead.
- **skops model files**: loading a pickle can run arbitrary code, loading a skops file only builds the types
  on an explicit allow-list (`TRUSTED_TYPES`). skops output is not byte-identical across runs, so the model
  file's SHA-256 proves integrity and lineage, while reproducibility is shown by the prediction fingerprint
  (SHA-256 of the holdout scores), recorded for every run.
- **Evidence apart from rules**: `tools/evaluation.py` never reads the gate config, so its output (metrics,
  fairness, robustness, drift) can be shown to an agent or a person as is; the gate decides, the evidence
  informs.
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
