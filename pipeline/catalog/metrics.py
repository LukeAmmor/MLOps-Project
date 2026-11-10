"""Metrics per task type (CLAUDE.md, pipeline step 5), computed by code on the test rows:

  binary       roc_auc (probability of the second class, classes in sorted order),
               f1_macro, balanced_accuracy
  multiclass   roc_auc_macro (one-vs-rest, averaged over classes), f1_macro, balanced_accuracy
  regression   rmse, mae, r2

    scores = evaluate(pipe, X_test, y_test, "binary")            # {"roc_auc": 0.78, ...}
    groups = group_metrics(pipe, X_test, y_test, "binary", X_test["sex"])

A metric that cannot be computed on these rows (a ROC AUC when the rows hold a single
class) is None, with the reason in "notes"; it is never guessed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from pipeline.catalog import CatalogError, Params, Tool, for_task, get, register

MIN_GROUP_ROWS = 10   # groups with fewer test rows get no metrics (too noisy to compare)


class NoParams(Params):
    pass


def _roc_auc(y, pred, proba, classes):
    # classes are sorted (scikit-learn's classes_), and so is roc_auc_score's label order:
    # column 1 is the probability of the class roc_auc_score counts as positive
    return roc_auc_score(y, proba[:, 1])


def _roc_auc_macro(y, pred, proba, classes):
    return roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)


def _metric(name, tasks, description, compute, higher_is_better, needs_proba=False):
    register(Tool(name, "metric", description, NoParams, frozenset(tasks),
                  extra={"compute": compute, "higher_is_better": higher_is_better, "needs_proba": needs_proba}))


_metric("roc_auc", {"binary"},
        "ROC AUC: the chance that a random positive row gets a higher score than a random negative one. "
        "0.5 is guessing, 1 is perfect; it does not depend on a threshold or on class balance.",
        _roc_auc, True, needs_proba=True)
_metric("roc_auc_macro", {"multiclass"},
        "Macro ROC AUC: ROC AUC of each class against all the others, averaged with equal weight per class.",
        _roc_auc_macro, True, needs_proba=True)
_metric("f1_macro", {"binary", "multiclass"},
        "F1 macro: the F1 score (balance of precision and recall) of each class, averaged with equal weight per "
        "class, so rare classes count as much as common ones.",
        lambda y, pred, proba, classes: f1_score(y, pred, average="macro", labels=classes, zero_division=0), True)
_metric("balanced_accuracy", {"binary", "multiclass"},
        "Balanced accuracy: the share of rows predicted right in each class, averaged over classes; "
        "always predicting the majority class scores 1 / number of classes.",
        lambda y, pred, proba, classes: balanced_accuracy_score(y, pred), True)
_metric("rmse", {"regression"},
        "RMSE: typical size of a prediction error, in the target's unit; large errors weigh more.",
        lambda y, pred, proba, classes: root_mean_squared_error(y, pred), False)
_metric("mae", {"regression"},
        "MAE: average absolute prediction error, in the target's unit.",
        lambda y, pred, proba, classes: mean_absolute_error(y, pred), False)
_metric("r2", {"regression"},
        "R2: share of the target's variance the model explains; 0 is as good as predicting the mean, 1 is perfect.",
        lambda y, pred, proba, classes: r2_score(y, pred), True)


def metric_names(task_type: str) -> list[str]:
    return for_task(task_type, kind="metric")


def higher_is_better(name: str) -> bool:
    return get(name).extra["higher_is_better"]


def _scores(task_type, y, pred, proba, classes) -> tuple[dict, list[str]]:
    scores, notes = {}, []
    for name in metric_names(task_type):
        tool = get(name)
        if tool.extra["needs_proba"] and len(pd.unique(y)) < 2:
            scores[name] = None
            notes.append(f"{name}: these rows hold a single class")
            continue
        try:
            scores[name] = round(float(tool.extra["compute"](y, pred, proba, classes)), 6)
        except ValueError as e:
            scores[name] = None
            notes.append(f"{name}: {e}")
    return scores, notes


def predictions(pipe, X: pd.DataFrame, task_type: str):
    """(predicted values, class probabilities or None, classes or None)."""
    pred = pipe.predict(X)
    if task_type == "regression":
        return pred, None, None
    return pred, pipe.predict_proba(X), list(pipe.classes_)


def evaluate(pipe, X: pd.DataFrame, y, task_type: str) -> dict:
    """{metric: value} for the task type, plus "notes" when a metric could not be computed."""
    if task_type not in ("binary", "multiclass", "regression"):
        raise CatalogError(f"unknown task type {task_type!r}")
    y = np.asarray(y)
    pred, proba, classes = predictions(pipe, X, task_type)
    scores, notes = _scores(task_type, y, pred, proba, classes)
    return {**scores, "notes": notes} if notes else scores


MAX_CONFUSION_CLASSES = 20   # a larger matrix is not readable in the interface


def confusion(pipe, X: pd.DataFrame, y, task_type: str) -> dict | None:
    """The test rows counted by true class (rows) and predicted class (columns), for the
    interface: {"labels": classes as text, "matrix": counts}. None for a regression, or past
    MAX_CONFUSION_CLASSES classes."""
    from sklearn.metrics import confusion_matrix

    if task_type == "regression":
        return None
    classes = list(pipe.classes_)
    if len(classes) > MAX_CONFUSION_CLASSES:
        return None
    matrix = confusion_matrix(np.asarray(y), pipe.predict(X), labels=classes)
    return {"labels": [str(c) for c in classes], "matrix": matrix.astype(int).tolist()}


def group_metrics(pipe, X: pd.DataFrame, y, task_type: str, groups) -> dict:
    """The metrics per value of a sensitive attribute, and per metric the gap (best minus
    worst group). Groups with fewer than MIN_GROUP_ROWS test rows are listed without metrics;
    missing values form a group of their own, "(missing)"."""
    y = np.asarray(y)
    pred, proba, classes = predictions(pipe, X, task_type)
    groups = pd.Series(groups).reset_index(drop=True)
    labels = groups.astype(object).where(groups.notna(), "(missing)").astype(str)
    if len(labels) != len(y):
        raise CatalogError("the sensitive attribute and the rows differ in length")
    out, per_metric = {}, {name: [] for name in metric_names(task_type)}
    for value in sorted(labels.unique()):
        mask = (labels == value).to_numpy()
        entry = {"rows": int(mask.sum())}
        if mask.sum() >= MIN_GROUP_ROWS:
            scores, notes = _scores(task_type, y[mask], pred[mask], None if proba is None else proba[mask], classes)
            entry.update(scores)
            if notes:
                entry["notes"] = notes
            for name, v in scores.items():
                if v is not None:
                    per_metric[name].append(v)
        else:
            entry["notes"] = [f"fewer than {MIN_GROUP_ROWS} test rows: no metrics"]
        out[value] = entry
    gaps = {name: round(max(v) - min(v), 6) if len(v) >= 2 else None for name, v in per_metric.items()}
    return {"groups": out, "gap": gaps}
