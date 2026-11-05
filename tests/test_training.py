"""Unit tests (no network) for the training tools (tools/training.py) and the
registry's MLflow reads, against a throwaway local MLflow store."""
import json
import os

import numpy as np
import pytest
import skops.io as sio
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from tests.scenarios import CANONICAL_COLUMNS
from tests.fakes import credit_table
from tools import training
from tools.data import ID, SENSITIVE, TARGET


@pytest.fixture(scope="module")
def df():
    return credit_table(3000)


@pytest.fixture(scope="module")
def trained(df):
    return training.train(df)


def test_features_are_every_column_but_id_sex_and_target():
    assert set(training.FEATURES) == set(CANONICAL_COLUMNS) - {ID, SENSITIVE, TARGET}
    assert set(training.CATEGORICAL) <= set(training.FEATURES)


def test_training_learns_and_reports_training_only_metrics(trained, df):
    model, metrics, params = trained
    assert metrics["train_rows"] == len(df)
    assert 0.7 < metrics["cv_roc_auc_mean"] <= metrics["train_roc_auc"] <= 1
    assert params["seed"] == training.SEED and params["early_stopping"] is False
    assert params["excluded_columns"] == f"{ID},{SENSITIVE},{TARGET}"
    json.dumps(params, allow_nan=False), json.dumps(metrics, allow_nan=False)


def test_training_is_reproducible_and_uses_no_randomness(trained, df):
    model, metrics, _ = trained
    again, metrics_again, _ = training.train(df)
    fp = training.prediction_fingerprint(training.predict_scores(model, df))
    assert fp == training.prediction_fingerprint(training.predict_scores(again, df)) and metrics == metrics_again
    # The seed only drives the cross-validation folds: the final fit is the same for any seed.
    other = training.build_model(seed=1).fit(training.features(df), df[TARGET])
    assert fp == training.prediction_fingerprint(training.predict_scores(other, df))


def test_sex_is_not_a_model_input(trained, df):
    model, _, _ = trained
    flipped = df.assign(**{SENSITIVE: 3 - df[SENSITIVE]})
    assert np.array_equal(training.predict_scores(model, df), training.predict_scores(model, flipped))


def test_training_refuses_missing_values(df):
    gappy = df.astype({"age": "float64"})
    gappy.loc[3, "age"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        training.train(gappy)


def test_model_file_round_trip_and_trusted_types(trained, df):
    model, _, _ = trained
    data = training.dump_model(model)
    loaded = training.load_model(data)
    assert np.array_equal(training.predict_scores(loaded, df), training.predict_scores(model, df))
    # The allow-list holds what this model needs (and the catalog models, test_catalog.py).
    assert set(sio.get_untrusted_types(data=data)) <= training.TRUSTED_TYPES


def test_model_file_with_foreign_types_is_refused():
    hostile = make_pipeline(FunctionTransformer(os.getcwd))  # a function that is not ours to run
    with pytest.raises(training.UntrustedModelError, match="untrusted types"):
        training.load_model(sio.dumps(hostile))


def test_mlflow_logging_and_registry_reads(trained, tmp_path, monkeypatch):
    import mlflow

    from tools.registry import download_mlflow_artifact, fetch_mlflow_run

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.create_experiment(training.EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())
    model, metrics, params = trained
    data = training.dump_model(model)
    logged = training.log_to_mlflow(run_name="classic-20261024T153012Z-abc123", model_bytes=data,
                                    params=params, metrics=metrics, tags={"dataset_sha256": "d" * 64})
    assert logged["artifact"] == training.MODEL_ARTIFACT
    run = fetch_mlflow_run(logged["run_id"])
    assert run["tags"] == {"dataset_sha256": "d" * 64}  # mlflow.* system tags dropped
    assert run["metrics"]["cv_roc_auc_mean"] == metrics["cv_roc_auc_mean"]
    assert run["params"]["seed"] == str(training.SEED)
    assert download_mlflow_artifact(logged["run_id"], logged["artifact"]) == data
