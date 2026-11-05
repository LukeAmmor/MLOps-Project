"""Models per task type (CLAUDE.md, pipeline step 4) and the Dummy baselines the quality
gate compares against, plus the one function that assembles the whole model:

    pipe = build_pipeline(profile, plan, {"tool": "random_forest", "params": {"class_weight": "balanced"}})
    pipe.fit(train[features], train[target])   # every fitted step learns from these rows only

The result is ONE scikit-learn Pipeline (cast -> preprocessing -> model), saved as one skops
file, so serving applies exactly the transforms learned in training. Every random choice
uses the seed 2026.
"""
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from pipeline.catalog import CatalogError, Params, Tool, get, register, validate
from pipeline.catalog.transforms import build_preprocessor

SEED = 2026
CLASSIFICATION = frozenset({"binary", "multiclass"})
REGRESSION = frozenset({"regression"})


class LogisticParams(Params):
    C: float = Field(default=1.0, ge=0.001, le=100, description="inverse regularization strength")
    class_weight: Literal["balanced"] | None = Field(default=None, description="balanced: weigh rare classes up")
    max_iter: int = Field(default=1000, ge=100, le=5000, description="solver iterations")


class ForestParams(Params):
    n_estimators: int = Field(default=200, ge=10, le=1000, description="number of trees")
    max_depth: int | None = Field(default=None, ge=1, le=50, description="tree depth limit (none: unlimited)")
    min_samples_leaf: int = Field(default=1, ge=1, le=100, description="minimum rows in a leaf")


class ForestClassifierParams(ForestParams):
    class_weight: Literal["balanced", "balanced_subsample"] | None = Field(
        default=None, description="balanced: weigh rare classes up")


class BoostingParams(Params):
    learning_rate: float = Field(default=0.1, ge=0.01, le=1, description="step size")
    max_iter: int = Field(default=100, ge=10, le=1000, description="boosting rounds")
    max_depth: int | None = Field(default=None, ge=1, le=50, description="tree depth limit (none: unlimited)")


class BoostingClassifierParams(BoostingParams):
    class_weight: Literal["balanced"] | None = Field(default=None, description="balanced: weigh rare classes up")


class RidgeParams(Params):
    alpha: float = Field(default=1.0, ge=0.0001, le=1000, description="regularization strength")


class DummyClassifierParams(Params):
    strategy: Literal["most_frequent", "prior"] = Field(default="most_frequent",
                                                        description="always predict the most common class")


class DummyRegressorParams(Params):
    strategy: Literal["mean", "median"] = Field(default="mean", description="always predict the training mean")


def _model(name, description, params, tasks, build, handles_missing, baseline=False):
    register(Tool(name, "model", description, params, tasks,
                  extra={"build": build, "handles_missing": handles_missing, "baseline": baseline}))


_model("logistic_regression",
       "Logistic regression: a linear model, fast and easy to explain. Needs numeric inputs without missing "
       "values; works best with scaled columns. class_weight=balanced helps with imbalanced classes.",
       LogisticParams, CLASSIFICATION,
       lambda p: LogisticRegression(C=p.C, class_weight=p.class_weight, max_iter=p.max_iter), False)
_model("random_forest",
       "Random forest: many decision trees voting. Robust, needs no scaling, handles missing values and "
       "non-linear effects. class_weight helps with imbalanced classes.",
       ForestClassifierParams, CLASSIFICATION,
       lambda p: RandomForestClassifier(n_estimators=p.n_estimators, max_depth=p.max_depth,
                                        min_samples_leaf=p.min_samples_leaf, class_weight=p.class_weight,
                                        random_state=SEED), True)
_model("hist_gradient_boosting",
       "Histogram gradient boosting: trees built one after another, each fixing the last one's errors. "
       "Usually the most accurate on tables; handles missing values; no scaling needed.",
       BoostingClassifierParams, CLASSIFICATION,
       lambda p: HistGradientBoostingClassifier(learning_rate=p.learning_rate, max_iter=p.max_iter,
                                                max_depth=p.max_depth, class_weight=p.class_weight,
                                                early_stopping=False, random_state=SEED), True)
_model("ridge",
       "Ridge regression: a linear model with regularization, fast and easy to explain. Needs numeric inputs "
       "without missing values; works best with scaled columns.",
       RidgeParams, REGRESSION, lambda p: Ridge(alpha=p.alpha), False)
_model("random_forest_regressor",
       "Random forest for regression: many decision trees averaged. Robust, needs no scaling, handles missing "
       "values and non-linear effects.",
       ForestParams, REGRESSION,
       lambda p: RandomForestRegressor(n_estimators=p.n_estimators, max_depth=p.max_depth,
                                       min_samples_leaf=p.min_samples_leaf, random_state=SEED), True)
_model("hist_gradient_boosting_regressor",
       "Histogram gradient boosting for regression: trees built one after another. Usually the most accurate "
       "on tables; handles missing values; no scaling needed.",
       BoostingParams, REGRESSION,
       lambda p: HistGradientBoostingRegressor(learning_rate=p.learning_rate, max_iter=p.max_iter,
                                               max_depth=p.max_depth, early_stopping=False, random_state=SEED),
       True)
_model("dummy_classifier",
       "Baseline that ignores the features and always predicts the most common class. The quality gate "
       "requires a real model to beat it.",
       DummyClassifierParams, CLASSIFICATION, lambda p: DummyClassifier(strategy=p.strategy), True, baseline=True)
_model("dummy_regressor",
       "Baseline that ignores the features and always predicts the training mean (or median). The quality gate "
       "requires a real model to beat it.",
       DummyRegressorParams, REGRESSION, lambda p: DummyRegressor(strategy=p.strategy), True, baseline=True)

BASELINE = {"binary": "dummy_classifier", "multiclass": "dummy_classifier", "regression": "dummy_regressor"}


def build_model(name: str, params: dict | None = None, task_type: str | None = None):
    tool = get(name)
    if tool.kind != "model":
        raise CatalogError(f"{name} is not a model")
    return tool.extra["build"](validate(name, params, task_type=task_type))


def build_pipeline(profile: dict, plan: list[dict], model: dict) -> Pipeline:
    """The whole model as one Pipeline: TypeCaster, the cleaning plan's fitted transforms,
    the model. Refused when the model cannot take what the plan leaves: missing values
    (or text that is not a number in a numeric column) reaching a model that cannot handle
    them. A column is covered when it is imputed or encoded (both encodings turn a missing
    category into a number)."""
    target = (profile.get("target") or {})
    if not target:
        raise CatalogError("choose the target before the model")
    task_type = target["task_type"]
    tool = get(model.get("tool"))
    if tool.kind != "model":
        raise CatalogError(f"{tool.name} is not a model")
    estimator = build_model(tool.name, model.get("params"), task_type)
    caster, prep, chains = build_preprocessor(profile, plan)
    if not tool.extra["handles_missing"]:
        columns = {c["name"]: c for c in profile["columns"]}
        gaps = []
        for name, chain in chains.items():
            c = columns[name]
            has_gaps = c["missing"] > 0 or "mixed_types" in c["flags"]
            covered = any(t in ("impute", "encode") for t, _ in chain)
            if has_gaps and not covered:
                gaps.append(name)
        if gaps:
            raise CatalogError(f"{tool.name} cannot handle missing values, and these columns have some: {gaps}; "
                               "impute them, or choose a model that handles them")
    return Pipeline([("cast", caster), ("prep", prep), ("model", estimator)])


def prepare_target(values: pd.Series, task_type: str) -> pd.Series:
    """The target as a model learns it: numbers for regression, the labels as text for
    classification. Refused if a value is missing or, for regression, not a number."""
    if values.isna().any():
        raise CatalogError(f"the target has {int(values.isna().sum())} missing values: drop those rows first "
                           "(drop_missing_target)")
    if task_type != "regression":
        return values.astype(str)
    numbers = pd.to_numeric(values, errors="coerce")
    bad = numbers.isna() | ~np.isfinite(numbers)
    if bad.any():
        raise CatalogError(f"a regression target must be numbers; {int(bad.sum())} values are not, e.g. "
                           f"{values[bad].iloc[0]!r}")
    return numbers.astype("float64")


def features_of(pipe: Pipeline) -> list[str]:
    """The input columns a fitted or unfitted catalog pipeline reads (its schema)."""
    cast = pipe.named_steps["cast"]
    return [*cast.numeric, *cast.categorical]
