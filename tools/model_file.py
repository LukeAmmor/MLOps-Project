"""The model file contract, shared by training, the registry, QA, release and the
serving image (serving/app.py): which columns a model reads, how a model file is
written, and which files may be loaded.

No storage or MLflow import, so the serving image carries only what predicting
needs (NumPy, pandas, scikit-learn, skops) and loads a model exactly as the
pipeline does.

Model files use skops instead of pickle: loading a pickle can run arbitrary code,
loading a skops file only builds allow-listed types (TRUSTED_TYPES). skops output is
not byte-identical across runs (member names come from object ids), so reproducibility
is shown with prediction_fingerprint, a hash of the model's scores.
"""
import hashlib

import numpy as np
import pandas as pd
import skops.io as sio

# Every column of the canonical table except id (an identifier), sex (the sensitive
# feature, used only to measure fairness) and the target. See tools/training.py.
FEATURES = [
    "limit_bal", "education", "marriage", "age",
    "pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
    "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6",
    "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
]
CATEGORICAL = ["education", "marriage"]

MODEL_FORMAT = "skops"

# Types a model file may contain beyond skops' default trust (scikit-learn estimators,
# NumPy and builtins). Exactly what a fitted HistGradientBoostingClassifier needs;
# anything else makes load_model refuse the file.
TRUSTED_TYPES = frozenset({
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
})


class UntrustedModelError(ValueError):
    """A model file contains types outside TRUSTED_TYPES."""


def features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns {missing}")
    return df[FEATURES]


def predict_scores(model, df: pd.DataFrame) -> np.ndarray:
    """Predicted probability of default for each row."""
    return model.predict_proba(features(df))[:, 1]


def prediction_fingerprint(scores) -> str:
    """SHA-256 of the scores as float64: equal fingerprints = the models behave identically."""
    return hashlib.sha256(np.ascontiguousarray(scores, dtype="<f8").tobytes()).hexdigest()


def dump_model(model) -> bytes:
    return sio.dumps(model)


def load_model(data: bytes):
    untrusted = set(sio.get_untrusted_types(data=data))
    unexpected = untrusted - TRUSTED_TYPES
    if unexpected:
        raise UntrustedModelError(f"model file contains untrusted types: {sorted(unexpected)}")
    return sio.loads(data, trusted=sorted(untrusted))
