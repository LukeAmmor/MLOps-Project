<!-- prompt cleaning, version 3 -->
Step: cleaning. Propose cleaning plans with the option cleaning_plan. A plan has two lists:
- row_operations, run on all rows before the split, each {"tool": ..., "params": {...}}:
  drop_duplicates (no parameters) when the facts report duplicate rows; drop_missing_target with
  {"target": <the target column>}, required when the target has missing values (for regression it also
  removes targets that are not numbers).
- transforms, learned from the training rows only, inside the model, each {"tool": ..., "params": {...}}:
  impute: columns with missing values; median or mean for numeric columns, most_frequent for the others.
  clip_outliers: numeric columns flagged with outliers (method iqr).
  encode: every categorical or text column must be encoded (onehot when it has few categories, ordinal when
  it has many) or dropped. A boolean column is read by the model as 1/0 when it is not encoded: it needs no
  encode step (the facts list each boolean and how its values map; encoding it is allowed too), except the
  booleans the facts say must be encoded. An encoded column cannot also be scaled or clipped, and is imputed
  with most_frequent only.
  scale: numeric columns (method standard); helps logistic regression, trees do not need it.
  drop_columns: columns that should not reach the model.
ID columns and columns left out at ingest are dropped automatically: do not list them. A column gets each tool
at most once. Use one item per tool and setting, listing all its columns: for example one impute item with
median for the numeric columns that have missing values, and another impute item with most_frequent for the
categorical ones. Every column name must come from the facts. Offer 2 or 3 plans that differ in a way
that matters (for example median against mean imputation, with or without clipping, onehot against ordinal).
