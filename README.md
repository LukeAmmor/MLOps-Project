# Agentic MLOps pipeline for any tabular dataset

Final project for the Cloud & IA course at Université Mundiapolis, to be extended into a research paper
on human-agent collaboration in MLOps.

You give it a CSV file. It takes it from raw data to a model serving predictions on Kubernetes, in nine
steps: ingest, cleaning, split, model, train, gate, registry, release, promote. **The same code handles
any tabular dataset** (binary or multiclass classification, regression): nothing in it names a column of
a particular dataset. At **every step a person decides**. A local LLM agent reads the facts the code
computed and proposes ranked options from a fixed catalog of tools. The person chooses, edits, asks the
agent questions, or stops the run. Only tools from the catalog ever execute, and only after the person's
decision. If the agent fails, the step still works: the person decides from the facts and the full
catalog.

The contrast this project argues for (a slide, not code): a hand-written "classic" pipeline encodes one
dataset's decisions in its code and must be rewritten for the next dataset. Here the decisions are made
per run, by a person helped by an agent, and every decision is recorded.

Contents: [Architecture](#architecture) · [The five stages of every step](#the-five-stages-of-every-step) ·
[Getting started](#getting-started) · [Running the demo](#running-the-demo) · [Datasets](#datasets) ·
[Known limits](#known-limits) · [Reference](#reference) (layout, access model, graph, release, CI/CD,
interface, agents, design choices, tests, history)

## Architecture

```mermaid
flowchart TB
  human(("Approver"))
  subgraph win["Windows"]
    ollama["Ollama · qwen3.5:9b on the GPU"]
  end
  subgraph wsl["WSL2 Ubuntu · host side: standard library, no credentials"]
    runner["GitHub Actions runner<br/>Tests · Pipeline · Release workflows"]
    watcher["host.watcher --interface<br/>starts one container per step"]
    cli["host.runs · host.decide · host.release<br/>host.preflight · host.demo_reset"]
  end
  subgraph docker["Docker · compose project mlops"]
    ui["approval-ui · Streamlit :8501"]
    relay["relay"]
    subgraph steps["step containers · one storage identity each"]
      data["data"]
      training["training"]
      qa["qa"]
      registry["registry"]
      release["release + kubectl"]
    end
    recorder["recorder · write-only"]
    state[("mlops-graph-state<br/>LangGraph checkpoints, SQLite")]
    s3[("RustFS :9000<br/>raw-data · processed-data · models<br/>reports · interface")]
    mlflow["MLflow :5000"]
    images["image registry :5001"]
  end
  subgraph k8s["Kubernetes · docker-desktop · namespace model-serving"]
    api1["model-api-1 :8080"]
    api2["model-api-2 :8081"]
    api3["model-api-3 :8082"]
  end
  discord["Discord"]

  human --> ui
  runner -->|"start request"| watcher
  cli --> watcher
  watcher -->|"docker compose run"| steps
  watcher --> relay
  watcher --> recorder
  watcher -->|"build, push serving image"| images
  watcher -->|"waiting for a decision"| discord
  ui <-->|"uploads, decisions, run state"| s3
  ui -->|"chat"| ollama
  relay <--> s3
  steps --- state
  steps --> s3
  steps -->|"RECOMMEND"| ollama
  training --> mlflow
  registry --> mlflow
  recorder -->|"audit records"| s3
  recorder --> mlflow
  release -->|"namespaced token"| k8s
  k8s -->|"pull by digest"| images
```

| Part | What it is |
|---|---|
| Step containers | One image (Python 3.13, `infra/pipeline/Dockerfile`), started once per step by the watcher, each with **only its own credentials**. Only `release` holds a Kubernetes credential (one namespace) and kubectl |
| Graph | LangGraph (`pipeline/flow.py`, `pipeline/steps.py`). At each decision the graph saves a checkpoint and the container exits: a run can wait hours, survive a reboot, and resume in another container |
| Agents | One recommender (`agents/recommend.py`), one prompt file per step (`agents/prompts/`), Ollama `qwen3.5:9b`, thinking off, temperature 0, seed 2026, context 8192. Output by tool calling, validated against the catalog |
| Storage | RustFS (S3), versioned buckets, datasets stored by SHA-256, write-once records (`If-None-Match: *`) |
| Tracking | MLflow with basic auth and proxied artifacts: training runs, and every audit record (experiment `pipeline-audit`) |
| Interface | Streamlit (`approval_ui/`), the human in the loop. It has no Docker and no host access: it reads the runs' state and writes decisions through a storage mailbox |
| Serving | FastAPI (`serving/app.py`) that builds its request model from the schema saved with the model; the model file is baked into the image and checked by SHA-256 at startup |
| Release | Canary on Kubernetes (3 stable pods : 1 canary). Any failed check rolls back automatically; promotion needs the person |
| CI/CD | GitHub Actions on a self-hosted runner in WSL: tests on every push, a Pipeline workflow that starts a run, a Release workflow for rollback and retire |
| Notifications | Discord: a run waiting for a decision, a failure, a finish, every release |

## The five stages of every step

Every step has the same five stages, so a person learns the pattern once:

```mermaid
flowchart LR
  P["1 PROFILE<br/>pandas computes the facts"] --> R["2 RECOMMEND<br/>agent ranks 2 to 3 catalog options,<br/>one reason each"]
  R --> D{"3 DECIDE<br/>the person"}
  D -->|"choose, edit, or another catalog option"| E["4 EXECUTE<br/>the approved tool, validated parameters"]
  D -->|"chat: explain, re-rank, never execute"| R
  D -->|"custom request"| U["logged as unsupported, not executed"]
  E --> C["5 RECORD<br/>write-once audit record + MLflow"]
  R -.->|"LLM error, timeout or invalid output"| F["fail-safe: full catalog, unranked"] --> D
```

1. **PROFILE** (deterministic): pandas code computes the facts: missing rates, duplicates, column kinds,
   outliers, cardinality, class balance, suspected leakage, exact split sizes, metrics. The LLM never
   computes a number.
2. **RECOMMEND** (agent): the agent reads a compact summary of the facts, the step's catalog and the
   earlier decisions, and returns an analysis and 2 to 3 ranked options, each a catalog tool with typed
   parameters and a one-sentence reason. Invalid options are dropped with the reason; every number in its
   text is checked against the facts and flagged if not found. Explaining steps (train, gate, registry,
   release, promote) get an explanation instead of options.
3. **DECIDE** (person): pick an option, edit its parameters, pick any other catalog option, chat with the
   agent (it may explain or re-rank, never execute), make a custom request (logged as unsupported, not
   executed), or stop the run.
4. **EXECUTE** (deterministic): the chosen tool runs with validated parameters, in the step's container,
   after a second check against the data.
5. **RECORD**: facts summary, the agent's options and reasons, the person's choice, `followed_agent`
   (yes, no, edited, no_recommendation, custom), the chat, the result, the prompt's SHA-256, the model
   digest and the agent's raw answer. Written once to `reports/runs/<run>/audit/` and logged to MLflow.

The nine steps:

| # | Step | Container (identity) | The person decides |
|---|---|---|---|
| 1 | ingest | data | target column, task type, columns to retype or leave out (IDs, constants, suspected leakage), an optional sensitive attribute |
| 2 | cleaning | data | the cleaning plan: row operations on the full data before the split (drop duplicates, drop rows without a target), and fitted transforms placed inside the scikit-learn Pipeline, fitted on the training rows only (impute, clip outliers, encode, scale, drop columns) |
| 3 | split | data | the test share (stratified for classification, seed 2026) |
| 4 | model | training | LogisticRegression, RandomForest or HistGradientBoosting (their regressors for regression: Ridge, RandomForestRegressor, HistGradientBoostingRegressor), class weights |
| 5 | train | training | train and evaluate: preprocessing and model saved as one skops Pipeline, Dummy baseline, metrics (ROC AUC or macro ROC AUC, F1 macro, balanced accuracy; RMSE, MAE, R²), per-group metrics, confusion matrix |
| 6 | gate | qa | approve registration, offered only if the gate passed (`configs/quality_gate.yaml`, see [Quality gate](#quality-gate)). The gate is a hard floor |
| 7 | registry | registry | register the candidate (production does not change) |
| 8 | release | release | deploy: a canary beside the model of the same family, or a new family on a free endpoint, as the step says. Any failed check rolls back automatically |
| 9 | promote | release, then registry | promote the canary to all pods, or refuse with a reason |

### Quality gate

`configs/quality_gate.yaml` is the whole configuration; its SHA-256 is recorded with every gate
result. A rule that is off is still measured and shown; it only stops counting. "Main metric" is
ROC AUC for binary classification, macro ROC AUC for multiclass, RMSE for regression.

| Rule | What is measured | Default |
|---|---|---|
| beats_baseline | main metric against a Dummy baseline (most frequent class or mean) on the test rows | ROC AUC at least baseline + 0.05; RMSE at least 10% below |
| no_worse_than_production | the family's production model (same target, task, classes and fields) scored on this run's test rows, every metric side by side; also how many of these rows it was trained on | ROC AUC at least production - 0.01; RMSE at most production x 1.05. Not applicable for a new family |
| robustness | at the train step, on the test rows (seed 2026): Gaussian noise of 0.1 x the training standard deviation on every numeric feature read as a number, and 10% of the cells blanked in each field the model accepts empty | under each perturbation the model must still beat the Dummy baseline by the beats_baseline margin; the drop against the untouched rows is shown as information |
| min_rows, max_missing_rate, target_present | rows after cleaning, missing share of the cells the model reads, target column present with no missing value and every class in both splits | 200 rows; 30% |
| group_gap | when a sensitive attribute was chosen: main metric per group (groups of 10 test rows or more) | gap at most 0.05: absolute for ROC AUC, relative (worst over best) for RMSE |
| target_drift | the target's distribution in this run's training rows against the production model's training rows (Evidently: Jensen-Shannon distance of the class shares; Wasserstein distance divided by the standard deviation for a regression); the Evidently report is stored in `reports/qa/<run>/target_drift.html` | measured and shown; off as a floor (a shifted target is often the reason to retrain); 0.1 when switched on |

The values of no_worse_than_production, robustness, group_gap and target_drift were fixed by the owner
on 2026-11-12, before any result of these rules was seen, and were not tuned on the demonstration
datasets.

**Disclosure: the robustness rule was redefined after seeing results.** Its first definition (the
worst drop of the main metric at most 0.05 ROC AUC, or at most 20% higher RMSE) was run in the Block P
live tests on 2026-11-12. On Bike Sharing, HistGradientBoosting (test RMSE 41.22, baseline 186.07)
failed it with 79.18 under noise (+92.1%) and 78.36 with blanks (+90.1%), while ridge (RMSE 142.95,
R² 0.41) passed with +0.32% and +0.45%: the relative rule favoured the weaker model. The owner then
changed the definition (same day): under each perturbation the model must still beat the Dummy
baseline by the beats_baseline margin (RMSE at most 167.47 there; HistGradientBoosting's 79.18 passes).
The perturbations themselves (noise 0.1, blanks 10%, seed 2026) did not change. On breast cancer
(test run d75439) both definitions pass.

## Getting started

Everything runs on one Windows PC: WSL2 Ubuntu for the code, Docker Desktop for the containers and
Kubernetes, Ollama on Windows for the GPU. All commands below run in WSL from the repository root.

### Prerequisites

- Windows with WSL2 Ubuntu and **Docker Desktop** with WSL integration and its built-in **Kubernetes**
  enabled (context `docker-desktop`).
- **Ollama** on Windows with the model pulled: `ollama pull qwen3.5:9b`. Containers reach it at
  `http://host.docker.internal:11434`; Ubuntu itself does not need to (WSL stays in NAT mode).
- Python 3 in WSL (the host side uses only the standard library) and `kubectl` (Docker Desktop provides it).
- Optional: a GitHub Actions self-hosted runner in `~/actions-runner` for CI, a Discord webhook URL.
- About 12 GB of RAM for WSL; datasets up to about 100,000 rows.

### First time

```bash
python3 infra/init_env.py            # creates .env with every generated secret (gitignored)
                                     # optional: add DISCORD_WEBHOOK_URL=... to .env by hand
docker compose --env-file .env -f infra/docker-compose.yml up -d --build --wait
                                     # RustFS, MLflow, image registry; jobs create buckets, users, policies
python3 infra/k8s/setup_cluster.py   # namespace model-serving, the three endpoints, the release identity
                                     # (admin context, once; writes the release token into .env)
tests/run_access_tests.sh            # proves each identity can do what it must and nothing else
```

### Every session

```bash
docker compose --env-file .env -f infra/docker-compose.yml up -d --wait                       # core services
docker compose --env-file .env -f infra/docker-compose.yml --profile ui up -d --build --wait approval-ui
python3 -m host.watcher --interface     # in its own terminal: moves runs forward, serves the interface
cd ~/actions-runner && ./run.sh         # in its own terminal, if you use CI
python3 -m host.preflight               # one OK / WARN / FAIL line per check
```

| Service | Address | Login |
|---|---|---|
| Interface | http://localhost:8501 | none (localhost only; the approver types their name) |
| Model APIs, one family per port | http://localhost:8080, 8081, 8082 (`/health`, `/ready`, `/model`, `/schema`, `POST /predict`) | none |
| MLflow | http://localhost:5000 | `MLFLOW_ADMIN_USERNAME` / `MLFLOW_ADMIN_PASSWORD` in `.env` |
| RustFS console / S3 API | http://localhost:9001/rustfs/console/ · http://localhost:9000 | root keys in `.env` / one key per identity |
| Image registry | http://localhost:5001/v2/ (host only) | none |

Use `localhost`, never `127.0.0.1:5000` (a stale Windows port proxy rule captures it). Port 8000 belongs to
another project on this machine.

## Running the demo

**Before recording.**

```bash
python3 -m host.preflight --warm                 # every check; --warm loads the model (~80 s cold)
python3 -m host.demo_reset                       # dry run: does the cluster match host/demo_state.json?
python3 -m host.demo_reset --apply --reason "demo reset before recording" --by "Amine Ammor"   # only if the dry run plans actions
```

`host/demo_state.json` names the model each endpoint serves when the video starts. The reset compares it
with the cluster. For each endpoint it plans one of: nothing (`OK`), restore the demo model (`RESTORE`),
or refuse to act (`BLOCKED`). It restores from the revisions Kubernetes keeps, even several back or after
a retire, through the release container as operator actions, each written as a deployment report. It is
refused while a canary waits for a person. **Nothing is deleted** (no audit record, run record, registry
entry, family pointer or image), and the registry is not touched. A model promoted during a rehearsal
therefore stays its family's production in the registry. **Rehearse with test runs** (the interface's
"test run" box, or `--test`): they never write a production pointer. Once the demo models are live,
`python3 -m host.demo_reset --snapshot` rewrites the state file (commit it).

**A run, start to finish.**

1. Start it, in any of three ways. Upload the CSV on the interface's Runs page with your name. Or run
   `python3 -m host.runs start data.csv --by "Your Name"` (add `--test` for a rehearsal). Or start the
   **Pipeline** workflow on GitHub with a dataset already stored (name or SHA-256).
2. The watcher runs the ingest step. Discord says the run is waiting, with the link to its page.
3. On each step's page: read the facts (cards, charts, flags), the agent's analysis and ranked options
   (the top one is marked "Recommended by the agent"). Then choose, edit (the page lists what you
   changed), chat, or stop. The page shows the next step by itself when it is ready.
4. At release the page says where the model goes: beside its family as a canary, or as a new family
   on a free endpoint. After the checks, promote or refuse.
5. Use the model: `curl -s localhost:8082/schema` lists the fields; then
   `curl -s localhost:8082/predict -H 'content-type: application/json' -d '{"records": [{...}]}'`.
6. The History page tells the run as a story: each question, what the agent proposed, what the person
   chose, and why.

With the three demo families live, all three endpoints are taken. A new run on one of the three
datasets goes as a canary beside its family. A dataset with other fields is refused until a family is
retired (`python3 -m host.release retire --family NAME --reason "..."`), then the reset brings it back.

**Other commands.**

```bash
python3 -m host.runs status                         # every run and where it stands
python3 -m host.runs show <run_id>                  # a pause on the command line: facts, options, catalog
python3 -m host.chat <run_id> "a question"          # ask the agent at a pause; it runs nothing
python3 -m host.decide <run_id> <option> ['<JSON parameters>'] --by "Full Name"
python3 -m host.decide <run_id> --custom "a request in your own words"   # logged, never executed
python3 -m host.runs retry <run_id>                 # after a failure has been looked at
python3 -m host.release status [--family NAME]      # what each endpoint serves, with its revisions
python3 -m host.release rollback --family NAME --reason "..."   # that family back one revision
python3 -m host.release retire --family NAME --reason "..."     # that family's endpoint scaled to 0
python3 -m host.release restore --endpoint N --family NAME --run RUN_ID --reason "..."   # a kept model back
# audit summary for the report: per step, how often the person followed, edited or overrode the agent
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup python -m tools.audit_summary [--include-tests]
```

## Datasets

Datasets are never committed (`*.csv` is gitignored). They live in `~/data` and, once a run has
ingested them, in the `raw-data` bucket under their SHA-256. All three are used with no code change.

| Dataset | Task | Rows × columns | License | Family / endpoint |
|---|---|---|---|---|
| Default of Credit Card Clients | binary classification (`default payment next month`) | 30,000 × 25 | CC BY 4.0 | `default-of-credit-card-clients`, localhost:8081 |
| Breast Cancer Wisconsin (Diagnostic) | binary classification (`diagnosis`) | 569 × 32 | CC BY 4.0 (UCI source); copy used: Kaggle, CC BY-NC-SA 4.0 | `breastcancer`, localhost:8080 |
| Bike Sharing, hourly (`hour.csv`) | regression (`cnt`) | 17,379 × 17 | CC BY 4.0 | `bike-sharing-hour`, localhost:8082 |

- **Default of Credit Card Clients.** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI
  Machine Learning Repository. https://doi.org/10.24432/C55S3H. Introductory paper: Yeh, I.-C., & Lien,
  C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of
  default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480.
  https://doi.org/10.1016/j.eswa.2007.12.020
- **Breast Cancer Wisconsin (Diagnostic).** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
  *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5DW2B. Introductory paper: Street, W. N., Wolberg, W. H., & Mangasarian, O. L.
  (1993). Nuclear feature extraction for breast tumor diagnosis. In R. S. Acharya & D. B. Goldgof (Eds.),
  *Biomedical Image Processing and Biomedical Visualization* (Proc. SPIE 1905, pp. 861–870).
  https://doi.org/10.1117/12.148698. **Source and copy:** the source cited is the UCI original
  (CC BY 4.0). The file used in the demo runs is Kaggle's copy of it
  (`uciml/breast-cancer-wisconsin-data`, with a header row and an empty trailing column), which Kaggle
  labels **CC BY-NC-SA 4.0** (checked 2026-11-12). It is used here for academic, non-commercial purposes
  only.
- **Bike Sharing.** Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5W894. Introductory paper: Fanaee-T, H., & Gama, J. (2014). Event labeling
  combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*(2–3),
  113–127. https://doi.org/10.1007/s13748-013-0040-3 (published online 26 November 2013; the UCI page
  lists it as 2013).

Licenses and citations checked on the UCI pages (and Crossref for the papers) on 2026-11-12.

## Known limits

**Scope**
- Tabular CSV only, up to about 100,000 rows and a 50 MB upload; binary, multiclass or regression. No
  time series, text, images or Excel files.
- Bike Sharing is hourly data, but the pipeline treats it as plain tabular regression with a random
  split. A random split of time-ordered rows is optimistic compared with predicting future hours.
- No hyperparameter search: each model runs with its catalog parameters.

**Quality assurance**
- The comparison with production and the target drift need a model of the same family in production;
  for a new family they say "not applicable". When this run's test rows overlap the production model's
  training rows (same data uploaded again), the production score is optimistic, and the rule's detail
  gives the number of rows.
- Robustness is two fixed perturbations (noise, blanks), not an adversarial test. Blanks are tried only
  in the fields the model accepts empty; a model that refuses empty values is not tested for them.
- The noise treats every numeric feature as a measurement, including a clock value. On Bike Sharing
  the large drops of HistGradientBoosting (+92% RMSE with noise, +90% with blanks, test run 0b8eb5)
  come from `hr`, the hour of day (offline breakdown: noise on hr alone +91%, blanks in hr alone +65%).
- The robustness rule as redefined is a floor, not a tolerance: a model far above its baseline can lose
  much of its accuracy under a perturbation and still pass. The drop is shown so the person sees it.
- The release compares a canary with its own recorded outputs, not with the stable model's metrics
  (that comparison is made at the gate, on the test rows).
- The leakage rule `sum_of_target` (two columns whose sum or difference equals the target) was added
  after looking at the Bike Sharing data, one of the demonstration datasets.

**Agent**
- A 9B local model makes mistakes. Examples seen in live runs: a cleaning option that kept leakage
  columns while its reason said they were dropped (now flagged as "keeps leakage-flagged columns"), and
  a chat answer that misstated which model accepts empty fields, a gate explanation saying the new model
  "performs better than the production model" when its ROC AUC was lower (0.982 against 0.986583), and
  cleaning plans that encode the target (refused by the catalog; on 2026-11-12 every option of a breast
  cancer run did, so the step fell back to the full catalog). Since then the gate facts state the
  comparison with production in words ("The candidate is worse than production model ... by ..."), which
  the gate prompt tells the agent to copy, and the cleaning facts say the target is never transformed.
  The number check catches unsupported numbers, not wrong claims in words. The person decides; the catalog and the checks are the floor.
- On the Bike Sharing ingest step the model writes its options as a JSON string with stray text after
  the list, and at temperature 0 the retry repeats the same answer word for word, so that step falls
  back to the full catalog every time (three runs on 2026-11-12). Nothing is repaired.
- Ollama on Windows sometimes stalls. An agent call that times out is retried once, then the step falls
  back to the full catalog (fail-safe).

**Runs and release**
- One run is processed at a time; several paused runs may wait.
- A run's later steps use whatever image `mlops-pipeline:local` is at that moment (images are built when
  the run starts). Do not rebuild images (`tests/run_unit_tests.sh`, or a push that starts CI) while a
  run is in progress.
- A run paused before a change to the audit record format cannot record its next step after the change
  (test run 86f853 shows it). Finish or stop paused runs before changing that code.
- Three endpoints, one family each. A fourth family is refused until one is retired.
- A canary gets about a quarter of the traffic by replica ratio, balanced per connection: a client that
  reuses one connection stays on one pod.
- A rollback or restore changes what the cluster serves, not the registry's production pointer; the
  deployment report records what the cluster serves.
- skops files are not byte-identical between saves of the same model. Reproducibility is shown by the
  prediction fingerprint (SHA-256 of the outputs on the smoke sample), not the file hash.

**Platform**
- One machine: single-node Kubernetes, one self-hosted runner (one job at a time, sharing the running
  stack), no high availability.
- The interface has no login. It is bound to localhost, and the approver's name is free text.

## Reference

### Layout

| Path | Content |
|---|---|
| `pipeline/` | Code that runs in the step containers. `tasks.py`: entry point (`python -m pipeline.tasks <task>`). `flow.py`: the LangGraph graph and its checkpoints. `steps.py`: the nine steps (facts, options, checks, execution). `ingest.py`: read any CSV, refuse what cannot be read. `profiling.py`: the deterministic profile. `gate.py`: the quality gate. `robustness.py`: the perturbations measured at the train step. `smoke.py`: the smoke sample. `catalog/`: everything the pipeline may execute, with typed parameters (row operations, split, fitted transforms, models and Dummy baselines, metrics, each step's options) |
| `agents/` | `recommend.py` (the recommender, validation, fail-safe, chat), `prompts/` (one file per step, versioned), `numbers.py` (number check), `consistency.py` (leakage-flag check), `llm.py` (Ollama client, fixed settings) |
| `tools/` | Shared libraries: `storage` (S3, write-once, listing helpers), `run_record`, `audit` (one record per decision), `audit_summary`, `registry`, `approval`, `family`, `release` (canary, rollback, retire, restore, reports), `mailbox`, `model_file` (skops allow-list, prediction fingerprint), `evaluation` (Evidently target drift, for the gate) |
| `host/` | Host side, standard library only, no credentials: `watcher.py`, `runs.py`, `decide.py`, `chat.py`, `mailbox.py`, `containers.py`, `release.py`, `approve.py`, `notify.py`, `preflight.py`, `demo_reset.py` (+ `demo_state.json`). Never copied into an image |
| `approval_ui/` | Streamlit interface: `pages.py` (Runs, Decision, History), `view.py` (wording, cards), `editor.py` (parameter editor from the catalog), `agent_chat.py`, `store.py` (the mailbox, its only storage) |
| `serving/` | FastAPI model API, its image (model baked in), deliberately broken variants for the failure scenarios (`faults/`) |
| `configs/` | `quality_gate.yaml` (the generic gate); `phase5/quality_gate.yaml` (the Phase 5 study gate, unchanged) |
| `infra/` | Compose stack, images, IAM policies, bootstrap jobs, Kubernetes setup (`k8s/`) |
| `.github/workflows/` | `tests.yml`, `pipeline.yml`, `release.yml`; every job for the owner only |
| `tests/` | Unit tests (offline), interface page tests, access tests (live, every identity), workflow checks |
| `experiments/` | History of the old direction: logs, results, and `canary_routing_probe.py` (an operator diagnostic run on the host). Not in any image |
| `docs/` | Phase 6 inventory, interface screenshots, `stale_candidates.txt` (the 50 pre-redesign candidates the owner rejects, one run id per line) |

### Access model

Each container gets only its own credentials, and `tests/run_access_tests.sh` proves it in every
container against the live servers and cluster.

| Identity | raw-data | processed-data | models | reports | interface | MLflow | Kubernetes |
|---|---|---|---|---|---|---|---|
| `data` | read, write | read, write | – | – | read uploaded files | – | – |
| `training` | – | read | – | – | – | write its runs | – |
| `qa` | – | read | read | write (not `runs/`) | – | – | – |
| `registry` | – | – | read, write | read, list `qa/` only | – | read | – |
| `release` | – | – | read | write (not `runs/`) | – | – | `model-serving` Role |
| `recorder` | – | – | – | write `runs/` only | – | write `pipeline-audit` | – |
| `relay` | – | – | – | – | publish `state/`, read requests and decisions | – | – |
| `approval-ui` | – | – | – | – | read `state/`, write `uploads/`, `decisions/` | – | – |
| `mlflow-server` | – | – | – | – | – | stores the artifacts in its own bucket `mlflow-artifacts` | – |

- **Storage**: one RustFS user and policy per identity (`infra/iam/policies/*.json`). No identity can
  delete, create buckets or change versioning. Every step policy denies `reports/runs/`; only the
  write-only recorder writes there, and no pipeline identity can read or list run records.
- **Write-once records**: audit records, run records, approvals and registry facts use a conditional write
  (`If-None-Match: *`). A mistake gets a correction record next to it (`tools.registry correct-approver`,
  setup credentials); readers apply it and keep the recorded value.
- **MLflow**: basic auth with default permission NO_PERMISSIONS and explicit grants; only training,
  registry and the recorder join its network.
- **Kubernetes**: only `release` holds a token (ServiceAccount `release`, `infra/k8s/release-rbac.yaml`). It
  may apply and scale the serving Deployments, read pods and ReplicaSets, and call pods through the API
  server's proxy. It cannot delete anything, exec, read Secrets, create Services or touch RBAC.
  Restricted Pod Security and a resource quota apply.
- **Interface**: no Docker socket, no host folder, no data, no models; it talks to the pipeline only
  through the `interface` bucket. The watcher has the relay publish the runs' state there and hand back
  the decisions.
- **Discord webhook**: read only by the host notifier; no container receives it.

### Pipeline graph: how a paused run waits and resumes

1. A run is a LangGraph thread whose id is the run id. After every stage the state is saved in one
   SQLite file on the volume `mlops-graph-state`: references (bucket, key, SHA-256), decisions, small
   facts and the agent's text, never data or model files.
2. At DECIDE the graph calls `interrupt()`, the checkpoint records the question, and the container exits.
3. The person decides in the interface. The decision goes to the mailbox and is checked in the step's
   own container. A refused decision is not filed and the run stays paused.
4. The watcher sees the filed decision and starts the container of that step's identity. The container
   resumes the graph from the checkpoint, runs EXECUTE and RECORD, and continues to the next DECIDE.
   Before a step of another identity it stops, and the watcher starts that identity's container.
5. The recorder stores each audit record once and logs it to MLflow.

Stopping the watcher or the machine loses nothing. A container stopped mid-stage leaves the last
finished stage's checkpoint, and every stage is safe to run twice. No container gets the Docker socket.

### Release on Kubernetes

| Phase | Where | Does |
|---|---|---|
| prepare | release container | refuses unless the gate passed and a person approved registration, the model file matches its SHA-256, and the schema and smoke sample exist |
| build, push | host (watcher) | serving image = serving code + model file + input schema, pushed to `localhost:5001`, deployed by digest |
| place | release container | a model that can replace what an endpoint serves goes beside it; otherwise a new family on a free endpoint. Shown to the person, checked again at deploy time |
| canary | release container | one pod next to the 3 stable pods behind the family's Service (a new family: the pod alone) |
| checks | release container | ready; health (expected model, image, track) and smoke predictions on every canary pod; 24 requests through the Service. Stops at the first failure |
| automatic rollback | release container | any failed check: canary scaled to 0, stable re-checked, run stopped, no person needed |
| promote | the person, then release and registry | promote: stable rolls one pod at a time and is re-checked; the family's production pointer moves (real runs only). Or refuse with a reason |
| report | release container | `reports/deployments/<id>/report.json`, written once: target, image, before and after, phases, checks, decision, outcome |

- **Families**: a family is the contract a client sees (target, task type, classes, field names and
  kinds; `tools/family.py`). A new model joins a family only if the contract is identical and it accepts
  empty every field the current model accepts empty; otherwise it is a new family on its own endpoint.
- **Startup check**: the pod refuses to start unless the baked model and schema have the SHA-256 the
  registry recorded.
- **Operators**: `rollback` (back one revision), `retire` (scale an endpoint to 0), `restore` (back to a
  named kept model: the demo reset). Each needs a reason, writes a deployment report and announces it.
  Release never deletes.
- **Failure scenarios**: `host.runs start-stored <dataset> --test --fault crash|wrong_scores` deploys a
  deliberately broken image to show the automatic rollback.

### CI/CD

| Workflow | Trigger | Does |
|---|---|---|
| Tests | every push to `main`, or by hand | unit tests, then access tests for every identity (live stack and cluster) |
| Pipeline | by hand: stored dataset, approver, test or not | builds the images, files a start request; the watcher and the interface do the rest |
| Release | by hand: rollback or retire, a family, a reason | `host.release rollback` or `retire` |

Every job carries `if: github.actor == 'LukeAmmor'` (the runner is on the owner's PC), sets
`KUBECONFIG=/dev/null`, has a time limit, and reads secrets from `~/MLOps-Project/.env` in place (no
GitHub secrets). No workflow approves anything: decisions are taken in the interface.
`tests/test_workflows.py` checks all of it.

### Interface

- **Runs**: every run with its status and a step bar; upload a CSV with the approver's name; a "test run"
  box for rehearsals.
- **Decision**: the facts as cards, charts and badges; the agent's analysis and ranked options, with
  flags for unsupported numbers and kept leakage columns; edit with a diff against the agent's option;
  the full catalog, a custom request, Stop; a chat with the agent. Results as cards (metrics with the
  baseline beside each, per-group metrics, confusion matrix, release checks).
- **History**: each pause told as a story.
- Screenshots: [`docs/screenshots/`](docs/screenshots/) and
  [`docs/screenshots/interface-before-after/`](docs/screenshots/interface-before-after/).

### Step agents

- **Recommending steps** (ingest, cleaning, split, model): one tool call `submit_recommendation` with an
  analysis and 2 to 3 options. **Explaining steps** (train, gate, registry, release, promote):
  `submit_explanation`.
- **Validation**: each option is checked like a person's decision. When every option is refused, or the
  answer cannot be read (plain text, malformed JSON, options that are not a list), one retry, telling the
  model what was wrong; nothing is repaired. An LLM error, a timeout (retried once), or a second answer
  that is unreadable or has no valid option leads to the fail-safe: the full catalog, unranked, with the
  reason recorded.
- **followed_agent** against the latest ranking (after chat) and against the first ranking (before chat):
  `yes`, `edited`, `no`, `no_recommendation`, `custom`.
- **Prompts** are files with a version line; their SHA-256, the model digest, the raw answer and the
  latency are in each audit record.

### Design choices

- **Catalog only**: the agent can name only catalog tools with typed parameters, so an agent mistake
  becomes a refused option, never an executed action.
- **Facts from code, words from the agent**: the profile is deterministic pandas; the agent ranks and
  explains. Every number it writes is checked against the facts.
- **Fitted transforms inside the model**: one scikit-learn Pipeline, fitted on the training rows only and
  saved as one skops file, so serving applies the same transforms and nothing leaks from the test rows.
- **Checkpoint and exit** instead of a long-running orchestrator: waiting costs nothing, no container gets
  the Docker socket, each step runs under its own identity.
- **Mailbox instead of an API**: the interface never reaches Docker or the host; it writes decisions to a
  bucket the watcher reads.
- **Model baked into the serving image**: one digest names code and model, the cluster holds no storage
  credential, and a rollback is an earlier digest.
- **skops, not pickle**: loading builds only the types on an allow-list.
- **Plain pandas for data checks**: each rule is exactly what the code computes.
- **Free and local**: open-source components only; the LLM runs on the owner's GPU; telemetry off.
- **Pinned everything**: images by tag and digest, Python packages by a full lock.

### Tests

```bash
tests/run_unit_tests.sh [pytest args]   # offline, no network, this tree mounted read-only (+ interface pages)
tests/run_access_tests.sh               # least privilege, live, in every container and the interface
```

### History

Until Nov 5, 2026 the project compared a classic pipeline (fixed rules) with an agentic one on the credit
dataset (Phases 1 to 5, pre-registered comparison of 140 runs). That code is at tag `classic-final`, the
frozen v1 agents at `agents-frozen-v1`, the Phase 5 protocol at `phase5-preregistration`. Logs and
results stay in `experiments/` (report: `experiments/results/phase5/analysis/report.md`). The full
project brief is [`CLAUDE.md`](CLAUDE.md).
