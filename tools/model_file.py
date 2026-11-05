"""The model file contract, shared by training, the registry, QA, release and the
serving image (serving/app.py): which columns a model reads, how a model file is
written, and which files may be loaded.

No storage or MLflow import, so the serving image carries only what predicting
needs (NumPy, pandas, scikit-learn, skops) and loads a model exactly as the
pipeline does. The two model steps of the tool catalog that scikit-learn does not
provide (TypeCaster, OutlierClipper; pipeline/catalog/) live here for the same reason:
a model file names them, so the serving image must be able to build them.

Model files use skops instead of pickle: loading a pickle can run arbitrary code,
loading a skops file only builds allow-listed types (TRUSTED_TYPES). skops output is
not byte-identical across runs (member names come from object ids), so reproducibility
is shown with prediction_fingerprint, a hash of the model's scores.
"""
import hashlib

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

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
# NumPy and builtins); anything else makes load_model refuse the file. Exactly what the
# fitted models need: the first three for the credit model of tools/training.py (until
# Block L), the others for every catalog model (pipeline/catalog/; the test
# test_catalog.py::test_every_catalog_model_round_trips collects them): the trees of the
# forests, the dtype the encoders store, and the two catalog steps defined below.
TRUSTED_TYPES = frozenset({
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "tools.model_file.OutlierClipper",
    "tools.model_file.TypeCaster",
})


class UntrustedModelError(ValueError):
    """A model file contains types outside TRUSTED_TYPES."""


# --- model steps of the tool catalog (pipeline/catalog/transforms.py) --------------------------

class TypeCaster(TransformerMixin, BaseEstimator):
    """First step of every catalog model: keeps the feature columns, in order, and reads the
    numeric ones as floats (text that is not a finite number becomes missing, then imputed)
    and the others as text. Nothing is learned in fit. It is also the model's input schema:
    numeric and categorical name the columns a request must carry."""

    def __init__(self, numeric=(), categorical=()):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X, y=None):
        self.n_features_in_ = len(self.numeric) + len(self.categorical)
        return self

    def transform(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        missing = [c for c in [*self.numeric, *self.categorical] if c not in frame.columns]
        if missing:
            raise ValueError(f"missing feature columns {missing}")
        out = pd.DataFrame(index=frame.index)
        for column in self.numeric:
            numbers = pd.to_numeric(frame[column], errors="coerce").astype("float64")
            out[column] = numbers.where(np.isfinite(numbers))
        for column in self.categorical:
            values = frame[column]
            out[column] = pd.Series([v if isinstance(v, str) else (np.nan if pd.isna(v) else str(v))
                                     for v in values], index=frame.index, dtype=object)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*self.numeric, *self.categorical], dtype=object)


class OutlierClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clips each numeric column to bounds learned in fit (on the training rows only):
    method "iqr": [Q1 - factor x IQR, Q3 + factor x IQR]; method "quantiles": the
    lower_quantile and upper_quantile values. Missing values stay missing."""

    def __init__(self, method="iqr", factor=1.5, lower_quantile=0.01, upper_quantile=0.99):
        self.method = method
        self.factor = factor
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        values = np.asarray(X, dtype="float64")
        if self.method == "iqr":
            q1, q3 = np.nanquantile(values, [0.25, 0.75], axis=0)
            self.lower_, self.upper_ = q1 - self.factor * (q3 - q1), q3 + self.factor * (q3 - q1)
        elif self.method == "quantiles":
            self.lower_, self.upper_ = np.nanquantile(values, [self.lower_quantile, self.upper_quantile], axis=0)
        else:
            raise ValueError(f"unknown clipping method {self.method!r}")
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.lower_, self.upper_)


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
