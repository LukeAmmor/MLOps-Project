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
- [ ] Agents, Kubernetes canary release, CI/CD, interface

## Layout

| Path | Content |
|---|---|
| `infra/` | Compose stack, MLflow and pipeline images, IAM policies, bootstrap jobs (later: Kubernetes manifests) |
| `configs/` | Declarative settings: `quality_gate.yaml` (data and QA rules, each switchable), `ablations/` (gate copies with one switch flipped) |
| `agents/` | Data, Training, QA and Release agents (agentic version) |
| `pipeline_classic/` | Scripted version: `rules.py` (the fixed decision rules), `steps.py` (stages run in the step containers), `run.py` (host orchestrator), `approve.py` (human approval) |
| `tools/` | Tools shared by both versions: `data`, `training`, `evaluation`, `quality_gate`, `registry`, `run_record`, `storage` |
| `serving/` | FastAPI model API and its Dockerfile |
| `ui/` | Streamlit interface |
| `experiments/` | Dataset design (`datasets.yaml`), dataset preparation, fault generator, manifests, comparison runs, tool-calling evaluation (`toolcall_eval.py`, results in `toolcall_eval.md`). Not in the pipeline image; mounted only into `setup` and `unit-tests` |
| `tests/` | Tests: unit tests for every tool and the classic pipeline, access/isolation, runtime compatibility, smoke tests |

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
# Ends awaiting approval (exit 0), stopped by a gate rule (exit 2) or failed (exit 1).
python3 -m pipeline_classic.run --upload upload-01 [--gate configs/ablations/group_distribution_on.yaml] [--out DIR]

# Human approval of a run awaiting it: the only way into production
python3 -m pipeline_classic.approve <run_id> --decision approve|reject --approver "Full Name" --reason "..."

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

# Run one pipeline step container (same image, each with only its own credentials)
docker compose --env-file .env -f infra/docker-compose.yml run --rm <data|training|qa|registry|release> <command>

# Stop (data kept in named volumes) / stop and DELETE all objects and MLflow runs
docker compose --env-file .env -f infra/docker-compose.yml down
docker compose --env-file .env -f infra/docker-compose.yml down -v

# Tests
docker compose --env-file .env -f infra/docker-compose.yml run --rm unit-tests   # offline (no network)
tests/run_access_tests.sh                       # least privilege + runtime, in every step container
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt   # once, for the host smoke test
.venv/bin/python tests/smoke_core_services.py   # operator smoke test (root keys, MLflow admin)
```

| Service | URL | Login |
|---|---|---|
| RustFS S3 API | http://localhost:9000 | per-identity keys |
| RustFS console | http://localhost:9001/rustfs/console/ | `RUSTFS_ACCESS_KEY` / `RUSTFS_SECRET_KEY` from `.env` |
| MLflow UI / API | http://localhost:5000 | `MLFLOW_ADMIN_USERNAME` / `MLFLOW_ADMIN_PASSWORD` from `.env` |

Use `localhost`, never `127.0.0.1:5000` (a stale Windows portproxy rule captures it).

## Access model

Every pipeline step runs in its own container from one image (`infra/pipeline/Dockerfile`,
Python 3.13.17) and receives only its own credentials. Enforcement is technical, and
`tests/run_access_tests.sh` proves it against the live servers.

| Identity | raw-data | processed-data | models | reports | MLflow |
|---|---|---|---|---|---|
| `data` | read/write | read/write | – | – | – |
| `training` | – | read | – | – | write (own runs) |
| `qa` | – | read | read | write | – |
| `registry` | – | – | read/write | read (list `qa/` only) | read |
| `release` | – | – | read | write | – |
| `recorder` | – | – | – | write `runs/` only | – |
| `mlflow-server` | – | – | – | – | owns `mlflow-artifacts` |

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
  allow-list on `s3:prefix` blocks every listing outside `qa/` (tested live). No identity, the recorder
  included, can read or list run records; `tests/test_access.py` proves all of it in every container.
- **Write-once records**: run records, approval records and registry facts are stored with a conditional
  write (`If-None-Match: *`, `tools.storage.put_new`), so the server refuses to replace an existing object,
  even for the write-only recorder, which cannot see whether the key exists (RustFS 1.0.3, tested live in
  every container). A wrong recorded value is never rewritten: the operator adds a correction next to it
  with setup credentials (the registry policy denies correction keys), and `tools/registry.py` readers
  apply it while keeping the recorded value.
- **Agent visibility is enforced in the agents' tools, not in storage**: the registry identity can read the
  full QA gate results in `reports/qa/` (skipped rules included); what an agent is shown is filtered by the
  tools it is given.
- **Study reference data** (`processed-data/reference/`: canonical table and fixed holdout): written by
  setup, readable only by QA. The `data` and `training` policies carry an explicit Deny on it, so
  training can never see the holdout and no step can change it.
- **Access-test probes** (`_access-probe/`) exist only while `run_access_tests.sh` runs; the setup job
  then deletes them with every version and delete marker, so versioned buckets hold only real lineage.
  Pipeline code lists buckets only through `tools.storage.iter_objects` / `iter_object_versions`, which
  skip that prefix; `tests/test_storage.py` fails on any raw boto3 listing call in pipeline code.

## Classic pipeline

`python3 -m pipeline_classic.run` runs on the host (later the CI runner) because it starts containers; it
holds no credentials. Each stage runs in its step's container with that step's identity, exchanging JSON
on stdin/stdout, and data moves between steps only through the buckets, checked by SHA-256 on every read.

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
- **Local only**: library telemetry is disabled in the pipeline image; Ollama is reached from containers
  at `http://host.docker.internal:11434`. WSL runs in NAT mode, so Ubuntu itself does not use Ollama.
