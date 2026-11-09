"""The smoke sample saved with a candidate: a few rows of the test split and the outputs the
model must give for them, computed where the data is (the train step). The registry step stores
it next to the model; the release step reads only this, never the run's data, and a canary pod
passes its smoke check only if it answers these records exactly as the model did.

Six rows, chosen the same way every time: a classification takes each class in turn (seeded), so
every class is checked as far as six rows allow; a regression takes evenly spaced rows of the
sorted target, from the smallest value to the largest."""
import numpy as np
import pandas as pd

from tools.model_file import predict_outputs, records_frame

RECORDS = 6
SEED = 2026


def positions(target: pd.Series, task_type: str, size: int = RECORDS) -> list[int]:
    """The rows of the sample, as positions in the test table, in table order."""
    size = min(size, len(target))
    if task_type == "regression":
        order = np.argsort(target.to_numpy(), kind="stable")
        return sorted({int(order[i]) for i in np.linspace(0, len(order) - 1, size).round().astype(int)})
    rng = np.random.default_rng(SEED)
    labels = target.to_numpy()
    queues = [list(rng.permutation(np.flatnonzero(labels == c))) for c in sorted(set(labels))]
    picked: list[int] = []
    while len(picked) < size:
        for queue in queues:
            if queue and len(picked) < size:
                picked.append(int(queue.pop()))
    return sorted(picked)


def records_of(cast, table: pd.DataFrame) -> list[dict]:
    """Rows as a request would carry them: numbers, text, null for a missing value (read by
    the model's first step, TypeCaster, so a value it would refuse never reaches a request)."""
    numeric = set(cast.numeric)
    return [{name: None if pd.isna(value) else float(value) if name in numeric else str(value)
             for name, value in row.items()} for row in cast.transform(table).to_dict("records")]


def build(pipe, X_test: pd.DataFrame, y_test: pd.Series, schema: dict) -> dict:
    records = records_of(pipe.named_steps["cast"], X_test.iloc[positions(y_test, schema["task_type"])])
    return {"schema_version": 1, "records": records,
            "expected": predict_outputs(pipe, records_frame(records, schema), schema)}
