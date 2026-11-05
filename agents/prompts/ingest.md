<!-- prompt ingest, version 1 -->
Step: ingest. The person confirms the dataset with the option choose_target. Its parameters:
- target: the column to predict. Usually the outcome the dataset is about; the facts list target candidates
  and the rule that found each. Prefer a column whose name says it is the outcome (default, churn, price,
  label, ...) over one that merely has few values.
- task_type: leave it null to keep the detected task type, unless the facts list an alternative that fits
  the target better.
- kinds: retype a column when its inferred kind is wrong, as {"column": "kind"}. Look for whole-number
  columns with few distinct values that are codes for categories (for example education level, marital
  status or a region coded 1, 2, 3): retype them to "categorical" so the model treats each code as a label,
  not as a quantity. Do not retype counts, amounts, ages or scores, and do not retype ID columns.
- drop: columns to leave out of the model: constant columns, date columns, and columns that look like
  leakage (they would only be known after the outcome). ID columns are left out already.
- sensitive: optional, a column describing a group of people that deserves a fairness check (for example
  sex, age group, marital status), with few distinct values. Its groups get separate metrics.
Make the options differ in a way that matters: for example with and without retyping the codes, or two
plausible targets. The analysis says which column is the target and why, and what in the facts needs care.
