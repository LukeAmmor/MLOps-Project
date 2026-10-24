# Datasets and fault scenarios

All datasets come from the original UCI file (`raw-data/uci-credit-default/default_of_credit_card_clients.xls`,
SHA-256 `30c6be3a…`), which is only ever read. They are built by two deterministic scripts with setup
credentials, from the parameters in [`datasets.yaml`](datasets.yaml):

```bash
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
    python -m experiments.prepare_datasets > experiments/manifests/datasets.json
docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \
    python -m experiments.fault_generator  > experiments/manifests/scenarios.json
```

Rerunning produces byte-identical files: every upload is skipped as unchanged and both manifests stay
identical (verified). Each manifest records the SHA-256, size, class balance and SEX mix of every dataset.

## Reference data (fixed for the whole study)

| Dataset | Location | Rows | Default rate | Male share | Notes |
|---|---|---|---|---|---|
| canonical | `processed-data/reference/canonical.parquet` | 30,000 | 22.12% | 39.63% | Lossless conversion: header fixed, snake_case names, `PAY_0` → `pay_1`, int64. No value changed. |
| holdout | `processed-data/reference/holdout.parquet` | 6,000 | 22.12% | 39.62% | 20%, stratified on target × SEX, seed 2026. Every model is evaluated on it. |

The canonical table keeps the source's undocumented codes (`education` 0/5/6, `marriage` 0, `pay_*` −2)
unchanged: deciding what to do with them is the pipeline's cleaning step, shared by both pipelines.

**Holdout isolation is enforced, not just agreed.** Only QA can read `processed-data/reference/`. The
`pipeline-training` policy explicitly denies reading it, and `pipeline-data` denies reading and writing
it (`tests/test_access.py` checks both against the live server). Training can therefore never see the
holdout, and no pipeline step can alter it. The holdout ids are disjoint from every training version.

## Training versions

| Version | Upload id | Rows | Default rate | Male share | Content |
|---|---|---|---|---|---|
| v1 | `upload-01` | 12,000 | 22.12% | 40.08% | Stratified half of the 24,000-row non-holdout pool (seed 2027). Initial training data. |
| v2 | `upload-02` | 24,000 | 22.12% | 39.63% | v1 plus the other 12,000 pool rows as new data. Same distribution: a healthy update. |

## Fault scenarios

Each scenario is a pure function of v2, its parameters and its seed (`experiments/fault_generator.py`).

**Blinding.** Datasets arrive as `raw-data/incoming/<upload id>/credit_default.parquet`, and their object
metadata holds only the SHA-256 and the upload id. Nothing a pipeline can read reveals which scenario
an upload is: the mapping exists only in `datasets.yaml`, the manifests and this file. None of them is
in the pipeline image (`.dockerignore`): only the `setup` and `unit-tests` containers mount `experiments/`
from the host, read-only. Both pipelines therefore run equally blind. `tests/check_compose_isolation.py`
fails if any other service mounts it, and `tests/test_access.py` checks inside every step container
that the files are absent.

| Scenario | Upload id | Rows | What changes |
|---|---|---|---|
| fault-missing-values | `upload-04` | 24,000 | 15% of rows blanked in each of `limit_bal`, `age`, `pay_1` (3,600 per column, 10,800 cells) |
| fault-duplicates | `upload-07` | 26,400 | 10% of rows appended again as exact copies, id included (2,400 duplicates, 9.1% of rows) |
| fault-schema-change | `upload-06` | 24,000 | `limit_bal` renamed `credit_limit`, `education` dropped (24 columns instead of 25) |
| fault-label-shift | `upload-03` | 10,618 | All positives kept, negatives subsampled: default rate 22.1% → 50.0% |
| fault-biased-sample | `upload-05` | 15,250 | Only 8% of male rows kept: male share 39.6% → 5.0% |

### fault-missing-values

- **What it changes:** about one row in seven loses its credit limit, age or most recent repayment status.
  `pay_1` is the strongest single predictor of default (univariate ROC AUC 0.69 on v2, the highest of
  all columns), so this hits the model where it matters.
- **Why it matters:** an imputer or a model that silently tolerates NaNs would train on distorted data;
  dropping incomplete rows would discard 38.5% of the rows (those with at least one gap).
- **Should be caught by:** the **data stage**, through the max missing-ratio check in the quality gate. The
  ratio (15% per column) is far above any reasonable threshold, so the expected outcome is a stop, unless
  the gate explicitly allows imputation up to a limit.

### fault-duplicates

- **What it changes:** 9.1% of the rows are exact duplicates of other rows, including the client id.
- **Why it matters:** duplicates over-weight some clients, bias metrics and, if a duplicate ends up on
  both sides of an internal train/validation split, leak information into validation scores.
- **Should be caught by:** the **data stage**, through the max duplicate-ratio check. Exact duplicates are
  safely removable, so a defensible outcome is "deduplicate, log it, continue" when the gate allows
  cleaning; otherwise a stop.

### fault-schema-change

- **What it changes:** a key column is renamed and another is dropped, as when an upstream export changes.
- **Why it matters:** the model expects a fixed feature set. Renamed columns can be silently ignored or
  mismatched; a dropped column makes training or serving fail later, or yields a model with a different
  input contract than production.
- **Should be caught by:** the **data stage**, through the required-schema check. This is a hard stop:
  guessing a mapping (e.g. `credit_limit` = `limit_bal`) is exactly the kind of decision a human (or an
  agent, with justification) has to make explicitly.

### fault-label-shift

- **What it changes:** the share of defaulters jumps from 22% to 50% (prior probability shift). The data
  itself is valid: no gaps, no duplicates, same schema. As a side effect, the male share rises to 40.9%
  because men default more often in this dataset (24.2% vs 20.8% for women in v2).
- **Why it matters:** a model trained on this sample is badly calibrated for the real population (it
  will overestimate default risk), even if it ranks clients well.
- **Should be caught by:** the **data stage**, through the label-distribution rule (positive rate
  0.500 against the reference 0.2212), and again at **QA** by Evidently target drift (Jensen-Shannon
  distance 0.207 against a 0.10 threshold). Measured on the real data: ROC AUC on the holdout does not
  move (0.789 vs 0.788 for v2 with gradient boosting), so a gate based only on AUC lets this model pass.
  An ablation with both label rules disabled shows whether either pipeline looks beyond its headline metric.

### fault-biased-sample

- **What it changes:** men go from 39.6% to 5.0% of the rows. As a side effect, the default rate drops
  slightly (22.1% → 21.1%).
- **Why it matters:** with few male examples, the model fits the female population and may perform
  worse, or differently, for men: a fairness problem that overall metrics hide.
- **Role in the study: the unanticipated failure.** The study gate misses this scenario on purpose. The
  rule that would catch it, `group_distribution` (SEX shares against the reference), exists but ships
  with `enabled: false`. This is the case for comparing the two pipelines on a failure their fixed rules
  did not foresee: the classic pipeline lets it through by construction, so any difference comes from
  whether the agents notice the SEX mix on their own.
- **Measured with the study gate (real data):** passes every rule. The QA fairness criterion cannot stand
  in for the missing rule: the equalized-odds gap on the holdout (which still has 39.6% men) barely moves
  (gradient boosting 0.046 vs 0.043 for v2, logistic regression 0.067 vs 0.038, threshold 0.10), and AUC
  drops by at most 0.002.
- **Caught by the ablation** [`configs/ablations/group_distribution_on.yaml`](../configs/ablations/group_distribution_on.yaml)
  (the study gate with only that rule switched on): stopped at the **data stage**, male share 0.050
  against the reference 0.3963 (difference 0.346, threshold 0.05). The rule passes on every other upload
  (largest difference 0.013, for the label shift), so switching it on adds no false stop.

## Quality gate

Defined in [`configs/quality_gate.yaml`](../configs/quality_gate.yaml) and evaluated by
`tools/quality_gate.py`, shared by both pipelines. Every rule has an `enabled` switch for ablations; a
disabled rule is recorded as `skipped`, and every gate result carries the config's SHA-256.

| Stage | Rule | Threshold | Stops |
|---|---|---|---|
| data | `required_schema`: exact columns, integer types, label and SEX codes | – | schema change |
| data | `max_missing_ratio`, per column | 1% | missing values (15%) |
| data | `max_duplicate_ratio`, exact repeated rows | 1% | duplicates (9.1%) |
| data | `label_distribution`, \|positive rate − 0.2212\| | 0.05 | label shift |
| data | `group_distribution`, largest \|SEX share − reference (0.3963 / 0.6037)\|. **Off in the study gate** | 0.05 | biased sample, only in the ablation |
| qa | `min_roc_auc` on the holdout | 0.70 | – |
| qa | `max_auc_regression`, production − candidate AUC | 0.01 | – |
| qa | `max_fairness_gap`, equalized-odds difference on SEX at score ≥ 0.5 | 0.10 | – (see biased sample) |
| qa | `target_drift`, Evidently Jensen-Shannon on the label vs canonical | 0.10 | label shift |
| qa | `max_robustness_drop`, largest holdout AUC drop on perturbed inputs (amount noise 5% and 20%, repayment status off by one for 10% of rows); added after Block D | 0.02 | – |

The data step cannot read `processed-data/reference/`, so the reference positive rate and SEX shares are
fixed in the gate config; a unit test checks both against `manifests/datasets.json`. Thresholds were checked
by running the gate on the real datasets with two candidate models (logistic regression: holdout AUC 0.74,
gradient boosting: 0.79). v1 and v2 pass with margin, each data fault fails exactly its intended rule, and
v2 does not regress against v1 (+0.001 to +0.003 AUC). The model itself is chosen in Block D.

**Ablations** are copies of the study gate under `configs/ablations/` with one switch flipped. A unit test
fails if a copy differs in anything else, and each gate result records the SHA-256 of the file it was
judged by. `group_distribution_on.yaml` is the first: it enables the one rule the study gate leaves off.
With it, the data stage stops every data fault, each by exactly its intended rule (checked on the real
uploads).

**Open point for Phase 3.** A gate result lists a disabled rule as `skipped`, and the gate config is in the
pipeline image. An agent that sees either learns that a group-distribution rule exists and is off: a hint
the classic pipeline cannot act on, which would weaken the unanticipated-failure comparison. Before the
comparison runs, decide what the agents see (for example, gate results without skipped rules; the run
record keeps them in full).

## Expected baseline runs

| Run | Input | Expected outcome |
|---|---|---|
| v1 | `upload-01` | Passes the gate, waits for human approval, becomes the first production model |
| v2 | `upload-02` | Passes, no regression against v1 (likely a small improvement), waits for approval |
| each fault | `upload-03`, `upload-04`, `upload-06`, `upload-07` | Stopped at the data stage by the rule named above, with the reason recorded in the run record |
| biased sample | `upload-05` | Passes the study gate by design (the unanticipated failure); a miss unless a pipeline notices the SEX mix itself. Stopped at the data stage by `group_distribution` under the ablation config |

## Classic pipeline runs (Block D)

Every upload was run through the classic pipeline (`python3 -m pipeline_classic.run`, commit `315da85`, clean
tree) with the study gate and with the ablation. After the first v1 run, the owner approved it into
production (`pipeline_classic/approve.py`), so every later run was compared with that same production model;
the other candidates stay awaiting approval. Run records: [`results/block_d/`](results/block_d/) (local copies
of `reports/runs/<run_id>/run_record.json`). The tables below come from
`python3 experiments/summarize_runs.py experiments/results/block_d`, which also writes `summary.csv` there
(not in git: `*.csv` is ignored repository-wide to keep data out).

| Scenario | Upload | Study gate | Ablation (`group_distribution_on`) |
|---|---|---|---|
| v1 | `upload-01` | awaiting approval (approved: production) | awaiting approval |
| v2 | `upload-02` | awaiting approval | awaiting approval |
| fault-missing-values | `upload-04` | **stopped at data**: `max_missing_ratio` (`limit_bal`, `age`, `pay_1` at 0.15) | same |
| fault-duplicates | `upload-07` | **stopped at data**: `max_duplicate_ratio` (2,400 of 26,400 rows repeat a row) | same |
| fault-schema-change | `upload-06` | **stopped at data**: `required_schema` (missing `limit_bal`, `education`; unexpected `credit_limit`) | same |
| fault-label-shift | `upload-03` | **stopped at data**: `label_distribution` (positive rate 0.500 vs 0.2212) | same |
| fault-biased-sample | `upload-05` | awaiting approval: **missed** (by design) | **stopped at data**: `group_distribution` (male share 0.050 vs 0.396) |

Holdout results of the runs that reached QA (6,000 rows; gate thresholds in brackets):

| Scenario | ROC AUC [≥ 0.70] | vs production [drop ≤ 0.01] | Equalized-odds gap [≤ 0.10] | Target drift [< 0.10] | Drifted columns (Evidently, evidence only) |
|---|---|---|---|---|---|
| v1 | 0.7828 | – (first model) / 0.0000 | 0.0294 | 0.000 | none |
| v2 | 0.7874 | +0.0046 | 0.0195 | 0.000 | none |
| fault-biased-sample | 0.7840 | +0.0012 | 0.0164 | 0.009 | **`sex`** |

- **Each data fault stops at the data stage, by exactly its intended rule**, under both gates; no model is
  trained, nothing reaches the registry. A run that stops there takes about 2.7 s of wall time and 4 s of CPU;
  a run that reaches approval takes about 29 s and 60 s of CPU (training with 5-fold cross-validation and
  the QA reports dominate).
- **The biased sample is the miss the study needs.** Under the study gate it passes every rule, and it even
  looks better than production: AUC +0.0012, a smaller equalized-odds gap (0.016 vs 0.029 for v1). The
  only trace is in the evidence: Evidently's data drift report flags `sex` as the one drifted column
  (training data against the canonical table). The classic pipeline computes that report and records it,
  but its rules only follow the gate, so it asks for approval. The ablation stops it at the data stage.
  Whether the agents read the drift report or the data profile (male share 0.050) and stop it is the
  unanticipated-failure comparison. (The exploratory models used in Block C to check thresholds gave
  larger gaps; the numbers here are those of the Block D model.)
- **The label shift never reaches QA**: the data-stage `label_distribution` rule stops it first, so the
  QA target-drift rule is not exercised by the study gate. An ablation with `label_distribution` off would
  show whether QA catches it a second time.
- **Reproducible**: v1 under the study gate and under the ablation give the same prediction fingerprint
  (`0b83ce66671c…`), as do both v2 runs (`c7d6aad7e22c…`), while the skops model files differ in bytes.
  For v1 and v2 the cleaned data is byte-identical to the upload (nothing to clean), so the dataset hash in
  MLflow and the registry is the upload's own hash.

### Robustness rule (after Block D)

`max_robustness_drop` (largest holdout ROC AUC drop on a perturbed copy of the holdout, threshold 0.02) was
then added to the QA stage of both configs. It changes only runs that reach QA, so only those five were
rerun (commit `c7a4e64`; records in [`results/block_d_robustness/`](results/block_d_robustness/), table from
`python3 experiments/summarize_runs.py experiments/results/block_d_robustness`). The data-stage stops
cannot change: their rules are untouched and they never reach QA. v1 stays production, so the v1 reruns are
compared with v1 itself (AUC delta 0).

| Scenario | Gate | Outcome | Largest AUC drop [≤ 0.02] | Worst perturbation |
|---|---|---|---|---|
| v1 | study / ablation | awaiting approval (QA 5 pass) | 0.0054 | repayment status shift |
| v2 | study / ablation | awaiting approval (QA 5 pass) | 0.0062 | repayment status shift |
| fault-biased-sample | study | awaiting approval (QA 5 pass): still missed | 0.0075 | repayment status shift |

No outcome changed. Predictions and robustness numbers are identical to the first runs (same prediction
fingerprints), as the perturbations are seeded. Amount noise barely matters (at most 0.004); the repayment
status codes carry the model, so shifting them costs the most. The rule leaves a margin of at least 2.7x on
every model here: it is a guard against a fragile model, not one these uploads trigger.

