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
- [ ] Phase 2: classic pipeline
  - [x] Block A: containerised runtime, per-step identities and least-privilege access
  - [x] Block B: datasets (canonical table, fixed holdout, v1/v2) and five fault scenarios, see [`experiments/scenarios.md`](experiments/scenarios.md)
  - [x] Block C: quality gate (`configs/quality_gate.yaml`, rules switchable, ablations in `configs/ablations/`), with the scenario mapping kept out of the pipeline image
  - [ ] Block D: tools and pipeline · Block E: tool-calling evaluation
- [ ] Agents, Kubernetes canary release, CI/CD, interface

## Layout

| Path | Content |
|---|---|
| `infra/` | Compose stack, MLflow and pipeline images, IAM policies, bootstrap jobs (later: Kubernetes manifests) |
| `configs/` | Declarative settings: `quality_gate.yaml` (data and QA rules, each switchable), `ablations/` (gate copies with one switch flipped) |
| `agents/` | Data, Training, QA and Release agents (agentic version) |
| `pipeline_classic/` | Scripted version of the same pipeline |
| `tools/` | Tools shared by both versions |
| `serving/` | FastAPI model API and its Dockerfile |
| `ui/` | Streamlit interface |
| `experiments/` | Dataset design (`datasets.yaml`), dataset preparation, fault generator, manifests, comparison runs. Not in the pipeline image; mounted only into `setup` and `unit-tests` |
| `tests/` | Tests: access/isolation, runtime compatibility, smoke tests |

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
| `registry` | – | – | read/write | read | read |
| `release` | – | – | read | write | – |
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
- **Study reference data** (`processed-data/reference/`: canonical table and fixed holdout): written by
  setup, readable only by QA. The `data` and `training` policies carry an explicit Deny on it, so
  training can never see the holdout and no step can change it.
- **Access-test probes** (`_access-probe/`) exist only while `run_access_tests.sh` runs; the setup job
  then deletes them with every version and delete marker, so versioned buckets hold only real lineage.
  Pipeline code lists buckets only through `tools.storage.iter_objects` / `iter_object_versions`, which
  skip that prefix; `tests/test_storage.py` fails on any raw boto3 listing call in pipeline code.

## Design choices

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
