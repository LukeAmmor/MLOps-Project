"""Training tools shared by both pipelines: a reproducible scikit-learn model,
safe model files, and MLflow logging.

    model, metrics, params = train(df)           # fixed seed, no NaN accepted
    data = dump_model(model)                     # skops bytes; SHA-256 identifies the file
    model = load_model(data)                     # only allow-listed types can be loaded
    log_to_mlflow(run_name=..., model_bytes=data, params=params, metrics=metrics, tags=...)

Model: HistGradientBoostingClassifier with scikit-learn's default settings, no tuning.
  - ROC AUC is the main metric, and on the study data it ranks clients clearly better
    than logistic regression (holdout AUC 0.79 vs 0.74, measured in Block C).
  - The strongest predictors are the repayment-status codes pay_1..pay_6 (-2..8), whose
    effect is not linear; trees use them as they are, while logistic regression would
    need hand-made encodings and scaling, i.e. more choices to defend.
  - education and marriage are nominal codes, including undocumented ones (0, 5, 6);
    they are passed as categorical features, so no code has to be remapped.
  - Defaults, early stopping off: with early stopping off and fewer than 200,000 rows
    the fit uses no randomness at all, so the same data always gives the same model.
    Tuning would be one more decision both pipelines must share; the study compares
    decision layers, not models.
  - No class weights: they would distort the predicted probabilities (the gate's
    fairness rule and the threshold metrics use score >= 0.5). AUC does not depend on
    a threshold, so class imbalance does not bias it.

Features: every column except id (an identifier), sex and the target. Sex is the
sensitive feature: it is never a model input, only used to measure fairness (QA).
Leaving it out does not remove proxy effects, which is why fairness is still measured.

Model files use skops instead of pickle: loading a pickle can run arbitrary code,
loading a skops file only builds allow-listed types (TRUSTED_TYPES). skops output is
not byte-identical across runs (member names come from object ids), so reproducibility
is shown with prediction_fingerprint, a hash of the model's scores.
"""
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from tools.data import ID, SENSITIVE, TARGET

FEATURES = [
    "limit_bal", "education", "marriage", "age",
    "pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
    "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6",
    "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
]
CATEGORICAL = ["education", "marriage"]
SEED = 2028          # distinct from the holdout (2026) and version (2027) seeds
CV_FOLDS = 5

EXPERIMENT = "credit-default"   # MLflow experiment; training may write, registry may read
MODEL_ARTIFACT = "model/model.skops"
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


def build_model(seed: int = SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(categorical_features=CATEGORICAL, early_stopping=False, random_state=seed)


def features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns {missing}")
    return df[FEATURES]


def train(df: pd.DataFrame, seed: int = SEED) -> tuple[HistGradientBoostingClassifier, dict, dict]:
    """(fitted model, training metrics, parameters to log) on a cleaned dataset.

    Metrics come from the training data only (stratified cross-validation and the
    fit itself): the holdout belongs to QA and training cannot read it.
    """
    X, y = features(df), df[TARGET]
    if X.isna().any().any() or y.isna().any():
        raise ValueError("training data has missing values: clean it first (tools/data.py)")
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    cv_auc = cross_val_score(build_model(seed), X, y, cv=folds, scoring="roc_auc")
    model = build_model(seed).fit(X, y)
    train_scores = model.predict_proba(X)[:, 1]
    metrics = {
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "train_roc_auc": round(float(roc_auc_score(y, train_scores)), 4),
        "train_rows": len(df),
        "train_positive_rate": round(float(y.mean()), 4),
    }
    hyper = model.get_params()
    params = {
        "model": type(model).__name__,
        "features": ",".join(FEATURES),
        "categorical_features": ",".join(CATEGORICAL),
        "excluded_columns": ",".join([ID, SENSITIVE, TARGET]),
        "seed": seed,
        "cv_folds": CV_FOLDS,
        **{k: hyper[k] for k in ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
                                 "l2_regularization", "max_bins", "early_stopping")},
    }
    return model, metrics, params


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


def log_to_mlflow(*, run_name: str, model_bytes: bytes, params: dict, metrics: dict, tags: dict[str, str]) -> dict:
    """One MLflow run in EXPERIMENT: parameters, metrics, tags (dataset hash, git commit,
    model hash...) and the model file. MLflow proxies the file to its artifact bucket."""
    import mlflow

    experiment = mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        path = Path(tmp) / Path(MODEL_ARTIFACT).name
        path.write_bytes(model_bytes)
        mlflow.log_artifact(str(path), artifact_path=str(Path(MODEL_ARTIFACT).parent))
    return {"experiment": EXPERIMENT, "experiment_id": experiment.experiment_id,
            "run_id": run.info.run_id, "artifact": MODEL_ARTIFACT}
