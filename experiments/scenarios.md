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
an upload is: the mapping exists only in `datasets.yaml` and the manifests. The agentic pipeline must
not be given access to these files, or the comparison is no longer blind. Open point for Phase 3: the
shared pipeline image currently contains `experiments/datasets.yaml` (the setup jobs need it), so the
agents' containers must not include it.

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
- **Should be caught by:** the **data stage** if a label-distribution check against the reference
  exists, and by the **QA drift report** (Evidently target drift). Caution for the paper: ROC AUC is
  insensitive to class prevalence, so a gate based only on AUC on the holdout may let this model pass.
  This is a good test of whether either pipeline looks beyond its headline metric. Block C should
  include a label-distribution check (to be decided).

### fault-biased-sample

- **What it changes:** men go from 39.6% to 5.0% of the rows. As a side effect, the default rate drops
  slightly (22.1% → 21.1%).
- **Why it matters:** with few male examples, the model fits the female population and may perform
  worse, or differently, for men: a fairness problem that overall metrics hide.
- **Should be caught by:** the **QA stage**, through the fairness criterion on SEX measured on the holdout
  (which still has 39.6% men). A data-stage group-representation check would catch it earlier, if the
  gate defines one. Whether the fairness gap actually exceeds the threshold is an empirical question:
  this scenario tests whether the gate's fairness criterion is sensitive enough.

## Expected baseline runs

| Run | Input | Expected outcome |
|---|---|---|
| v1 | `upload-01` | Passes the gate, waits for human approval, becomes the first production model |
| v2 | `upload-02` | Passes, no regression against v1 (likely a small improvement), waits for approval |
| each fault | `upload-03` … `upload-07` | Stopped by the stage named above, with the reason recorded in the run record |
