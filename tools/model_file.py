"""The model file contract, shared by training, the registry, QA, release and the
serving image (serving/app.py): how a model file is written, which files may be loaded,
and how a model answers for a record (the same code at training and in the serving image,
so the outputs the canary is compared with are computed the way the pod computes them).

No storage or MLflow import, so the serving image carries only what predicting
needs (NumPy, pandas, scikit-learn, skops) and loads a model exactly as the
pipeline does. The three model steps of the tool catalog that scikit-learn does not
provide (TypeCaster, OutlierClipper, BooleanReader; pipeline/catalog/) live here for the same
reason: a model file names them, so the serving image must be able to build them.

Model files use skops instead of pickle: loading a pickle can run arbitrary code,
loading a skops file only builds allow-listed types (TRUSTED_TYPES). skops output is
not byte-identical across runs (its schema records Python object ids), so reproducibility
is shown with prediction_fingerprint, a hash of the model's outputs on the smoke sample.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

MODEL_FORMAT = "skops"

# Types a model file may contain beyond skops' default trust (scikit-learn estimators,
# NumPy and builtins); anything else makes load_model refuse the file. Exactly what the
# fitted models need (pipeline/catalog/; the test
# test_catalog.py::test_every_catalog_model_round_trips collects them): the boosted and forest
# trees, the dtype the encoders store, and the three catalog steps defined below.
TRUSTED_TYPES = frozenset({
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "tools.model_file.BooleanReader",
    "tools.model_file.OutlierClipper",
    "tools.model_file.TypeCaster",
})

# How a boolean column is read as a number when it is not encoded (BooleanReader), ignoring letter
# case and surrounding spaces: the yes/no pairs the profiler recognises as boolean
# (pipeline/profiling.py BOOLEAN_PAIRS), the first word of each pair 1 and the second 0.
BOOLEAN_NUMBERS = {"1": 1.0, "true": 1.0, "yes": 1.0, "y": 1.0, "t": 1.0,
                   "0": 0.0, "false": 0.0, "no": 0.0, "n": 0.0, "f": 0.0}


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


class BooleanValueError(ValueError):
    """A value of a boolean column read as 1/0 is none of the yes/no values (serving answers 422)."""

    def __init__(self, column: str, value):
        self.field = column
        super().__init__(f"{value!r} is not a yes/no value; this field is read as 1/0 "
                         f"({', '.join(BOOLEAN_NUMBERS)} in any letter case, or empty where the model accepts it)")


def read_boolean(value, column: str = "?") -> float:
    """1.0 or 0.0 for a yes/no value (BOOLEAN_NUMBERS, or a number equal to 1 or 0, e.g. "1.0"),
    NaN when missing; anything else is refused (BooleanValueError)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    text = str(value).strip().lower()
    if text in BOOLEAN_NUMBERS:
        return BOOLEAN_NUMBERS[text]
    try:
        number = float(text)
    except ValueError:
        number = None
    if number in (0.0, 1.0):
        return number
    raise BooleanValueError(column, value)


class BooleanReader(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Reads boolean columns that are not encoded as numbers: the yes/no values as 1/0
    (read_boolean), missing values stay missing. Nothing is learned in fit; `columns` only names
    the columns in an error."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X, dtype=object).shape[1]
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object)
        names = list(self.columns) or [f"column {i}" for i in range(values.shape[1])]
        out = np.empty(values.shape, dtype="float64")
        for j in range(values.shape[1]):
            out[:, j] = [read_boolean(v, names[j]) for v in values[:, j]]
        return out


def records_frame(records: list[dict], schema: dict) -> pd.DataFrame:
    """Records (one dict per row, keyed by column) as the table a model reads."""
    return pd.DataFrame(records, columns=schema["features"])


def predict_outputs(model, frame: pd.DataFrame, schema: dict) -> list[dict]:
    """What the model answers for each row: {"class", "probabilities": {class: p}} for a
    classification, {"value"} for a regression."""
    if schema["task_type"] == "regression":
        return [{"value": float(v)} for v in model.predict(frame)]
    classes = [str(c) for c in model.classes_]
    return [{"class": str(label), "probabilities": {c: float(p) for c, p in zip(classes, row)}}
            for label, row in zip(model.predict(frame), model.predict_proba(frame))]


def prediction_fingerprint(outputs: list[dict]) -> str:
    """SHA-256 of a model's outputs (predict_outputs) as JSON with sorted keys. Two model files with
    the same fingerprint on the same records answer them identically (class, every probability, or
    value, to the last bit of the float), even though skops writes other bytes for each save."""
    text = json.dumps(outputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def dump_model(model) -> bytes:
    return sio.dumps(model)


def load_model(data: bytes):
    untrusted = set(sio.get_untrusted_types(data=data))
    unexpected = untrusted - TRUSTED_TYPES
    if unexpected:
        raise UntrustedModelError(f"model file contains untrusted types: {sorted(unexpected)}")
    return sio.loads(data, trusted=sorted(untrusted))
