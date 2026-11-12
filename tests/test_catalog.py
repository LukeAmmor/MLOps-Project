"""The tool catalog (pipeline/catalog/): every tool's description and typed parameters,
the refusals, the row operations and split, the fitted transforms (learned from the
training rows only), the models and baselines, the metrics, and the skops round trip."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from pipeline import catalog
from pipeline.catalog import CatalogError, describe, for_task, validate
from pipeline.catalog.metrics import confusion, evaluate, group_metrics, higher_is_better
from pipeline.catalog.models import BASELINE, build_model, build_pipeline, features_of, prepare_target
from pipeline.catalog.row_ops import apply, split
from pipeline.catalog.transforms import build_preprocessor, plan_columns
from pipeline.profiling import build_profile
from tools.model_file import TRUSTED_TYPES, OutlierClipper, TypeCaster, dump_model, load_model

ROW_OPS = {"drop_duplicates", "drop_missing_target"}
TRANSFORMS = {"impute", "clip_outliers", "encode", "scale", "drop_columns"}
CLASSIFIERS = {"logistic_regression", "random_forest", "hist_gradient_boosting"}
REGRESSORS = {"ridge", "random_forest_regressor", "hist_gradient_boosting_regressor"}
ACTIONS = {"choose_target", "cleaning_plan", "train_and_evaluate", "approve_registration", "register_candidate",
           "deploy_canary", "promote_model", "reject_promotion", "stop_run"}
METRICS = {"binary": {"roc_auc", "f1_macro", "balanced_accuracy"},
           "multiclass": {"roc_auc_macro", "f1_macro", "balanced_accuracy"},
           "regression": {"rmse", "mae", "r2"}}


def table(n: int = 300, seed: int = 0, task: str = "binary", shift: float = 0.0, colors=("red", "green", "blue")):
    """A small table, every value as text (as load_csv gives it): height (numeric, some missing),
    color (categorical, some missing), word (text, > 50 distinct values), y (the target)."""
    rng = np.random.default_rng(seed)
    height = rng.normal(170, 10, n) + shift
    color = rng.choice(list(colors), n)
    signal = (height - 170 - shift) / 10 + (color == "red")
    if task == "binary":
        y = np.where(signal + rng.normal(0, 0.5, n) > 0.5, "yes", "no")
    elif task == "multiclass":
        y = np.select([signal < 0, signal < 1], ["low", "mid"], "high")
    else:
        y = [f"{v:.2f}" for v in 50 + 5 * signal + rng.normal(0, 1, n)]
    frame = pd.DataFrame({
        "height": [None if i % 10 == 3 else f"{v:.1f}" for i, v in enumerate(height)],
        "color": [None if i % 13 == 5 else c for i, c in enumerate(color)],
        "word": [f"w{v}" for v in rng.integers(0, 90, n)],
        "y": y,
    })
    return frame.astype("str").replace("None", np.nan)


def profile_of(frame, target="y"):
    return build_profile(frame, target=target)


FULL_PLAN = [
    {"tool": "impute", "params": {"columns": ["height"], "strategy": "median"}},
    {"tool": "clip_outliers", "params": {"columns": ["height"]}},
    {"tool": "scale", "params": {"columns": ["height"], "method": "standard"}},
    {"tool": "impute", "params": {"columns": ["color"], "strategy": "most_frequent"}},
    {"tool": "encode", "params": {"columns": ["color"], "method": "onehot"}},
    {"tool": "drop_columns", "params": {"columns": ["word"]}},
]


# --- the catalog itself ------------------------------------------------------------------------

def test_the_catalog_holds_the_planned_tools():
    names = set(catalog.CATALOG)
    assert names == ROW_OPS | {"split"} | TRANSFORMS | CLASSIFIERS | REGRESSORS | \
        {"dummy_classifier", "dummy_regressor"} | METRICS["binary"] | METRICS["multiclass"] | METRICS["regression"] | \
        ACTIONS
    assert set(for_task("binary", kind="action")) == ACTIONS
    for task in ("binary", "multiclass"):
        assert set(for_task(task, kind="model")) == CLASSIFIERS | {"dummy_classifier"}
        assert set(for_task(task, kind="metric")) == METRICS[task]
    assert set(for_task("regression", kind="model")) == REGRESSORS | {"dummy_regressor"}
    assert set(for_task("regression", kind="metric")) == METRICS["regression"]
    assert BASELINE == {"binary": "dummy_classifier", "multiclass": "dummy_classifier", "regression": "dummy_regressor"}


@pytest.mark.parametrize("name", sorted(catalog.CATALOG))
def test_every_tool_describes_itself_for_the_agent(name):
    d = describe(name)
    assert d["name"] == name and d["kind"] in catalog.TOOL_KINDS and len(d["description"]) >= 60
    assert d["parameters"]["additionalProperties"] is False
    json.dumps(d)  # the agent receives it as JSON
    assert "$ref" not in json.dumps(d), "nested models are written out: the schema stands alone"
    for pname, prop in d["parameters"]["properties"].items():
        assert prop.get("description"), f"{name}.{pname} has no description"


def test_null_for_an_optional_list_or_mapping_means_empty():
    params = validate("choose_target", {"target": "y", "kinds": None, "drop": None, "sensitive": None})
    assert params.kinds == {} and params.drop == [] and params.sensitive is None
    assert validate("cleaning_plan", {"row_operations": None, "transforms": None}).transforms == []
    with pytest.raises(CatalogError):
        validate("drop_columns", {"columns": None})          # required: null is not "none"
    with pytest.raises(CatalogError):
        validate("choose_target", {"target": None})


def test_nested_parameters_are_written_out():
    plan = describe("cleaning_plan")["parameters"]["properties"]["row_operations"]["items"]
    assert plan["type"] == "object" and set(plan["properties"]) == {"tool", "params"} and plan["required"] == ["tool"]
    kinds = describe("choose_target")["parameters"]["properties"]["kinds"]["additionalProperties"]
    assert set(kinds["enum"]) >= {"numeric", "categorical"}          # what a column may be retyped to


def test_an_unknown_tool_is_an_unsupported_request():
    for name in ["delete_everything", "", None, 3]:
        with pytest.raises(CatalogError, match="unsupported request"):
            validate(name, {})
    with pytest.raises(CatalogError, match="unknown task type"):
        for_task("ranking")


@pytest.mark.parametrize("name, params, message", [
    ("split", {"test_size": 0.2, "shuffle": False}, "Extra inputs"),            # unknown name
    ("split", {"test_size": "0.2"}, "valid number"),                             # text, not a number
    ("split", {"test_size": 0.9}, "less than or equal to 0.5"),                  # out of range
    ("split", {"test_size": 0.05}, "greater than or equal to 0.1"),
    ("random_forest", {"n_estimators": True}, "valid integer"),                  # a bool is not an int
    ("random_forest", {"n_estimators": 5}, "greater than or equal to 10"),
    ("random_forest", {"n_estimators": 100.0}, "valid integer"),
    ("random_forest", {"class_weight": "heavy"}, "class_weight"),
    ("logistic_regression", {"C": 0}, "greater than or equal to 0.001"),
    ("impute", {"columns": ["height"], "strategy": "zero"}, "strategy"),
    ("impute", {"columns": [], "strategy": "mean"}, "at least 1 item"),
    ("impute", {"columns": "height", "strategy": "mean"}, "valid list"),
    ("impute", {"columns": ["height", "height"], "strategy": "mean"}, "listed twice"),
    ("impute", {"columns": ["height"], "strategy": "constant"}, "fill_value is required"),
    ("impute", {"columns": ["height"], "strategy": "mean", "fill_value": 0}, "fill_value is required"),
    ("clip_outliers", {"columns": ["height"], "factor": 0.1}, "greater than or equal to 0.5"),
    ("clip_outliers", {"columns": ["height"], "upper_quantile": 0.5}, "greater than or equal to 0.75"),
    ("encode", {"columns": ["color"]}, "method"),                                 # required
    ("scale", {"columns": ["height"], "method": "robust"}, "method"),
    ("drop_missing_target", {}, "target"),
    ("choose_target", {"target": "y", "kinds": {"x": "date"}}, "kinds.x"),
    ("choose_target", {"target": "y", "task_type": "ranking"}, "task_type"),
    ("cleaning_plan", {"transforms": [{"tool": "impute"}], "extra": []}, "Extra inputs"),
    ("cleaning_plan", {"transforms": [{"params": {}}]}, "transforms.0.tool"),
    ("stop_run", {"reason": "no"}, "at least 3 characters"),
    ("stop_run", {}, "reason"),
])
def test_bad_parameters_are_refused_with_the_reason(name, params, message):
    with pytest.raises(CatalogError, match=message):
        validate(name, params)


def test_good_parameters_pass_and_cannot_be_changed_afterwards():
    p = validate("logistic_regression", {"C": 2, "class_weight": "balanced"})   # an int is a valid float
    assert p.C == 2 and p.class_weight == "balanced" and p.max_iter == 1000
    with pytest.raises(Exception):
        p.C = 5
    assert validate("split").test_size == 0.2


def test_a_model_of_another_task_type_is_refused():
    with pytest.raises(CatalogError, match="does not apply to a binary task"):
        validate("ridge", {}, task_type="binary")
    with pytest.raises(CatalogError, match="does not apply to a regression task"):
        build_model("logistic_regression", {}, task_type="regression")
    with pytest.raises(CatalogError, match="not a model"):
        build_model("impute", {"columns": ["a"], "strategy": "mean"})


# --- checks against the profile ----------------------------------------------------------------

@pytest.fixture(scope="module")
def profile():
    return profile_of(table())


@pytest.mark.parametrize("name, params, message", [
    ("impute", {"columns": ["color"], "strategy": "mean"}, r"works only on numeric columns, not \['color \(categorical\)'\]"),
    ("impute", {"columns": ["nope"], "strategy": "median"}, "unknown columns"),
    ("impute", {"columns": ["y"], "strategy": "most_frequent"}, "y is the target"),
    ("impute", {"columns": ["height"], "strategy": "constant", "fill_value": "zero"}, "need a number"),
    ("impute", {"columns": ["color"], "strategy": "constant", "fill_value": 0}, "need a text fill_value"),
    ("impute", {"columns": ["height", "color"], "strategy": "constant", "fill_value": 0}, "two impute steps"),
    ("clip_outliers", {"columns": ["color"]}, "works only on numeric"),
    ("scale", {"columns": ["word"], "method": "standard"}, "works only on numeric"),
    ("encode", {"columns": ["height"], "method": "onehot"}, "works only on boolean/categorical"),
    ("encode", {"columns": ["word"], "method": "onehot"}, "works only on boolean/categorical"),  # too many values
    ("drop_columns", {"columns": ["y"]}, "y is the target"),
    ("drop_missing_target", {"target": "nope"}, "unknown column"),
])
def test_parameters_are_checked_against_the_data(profile, name, params, message):
    validate(name, params)  # valid on their own
    with pytest.raises(CatalogError, match=message):
        validate(name, params, profile=profile)


def test_parameters_that_fit_the_data_pass(profile):
    validate("encode", {"columns": ["word"], "method": "ordinal"}, profile=profile)
    validate("impute", {"columns": ["color"], "strategy": "constant", "fill_value": "unknown"}, profile=profile)
    validate("impute", {"columns": ["height"], "strategy": "constant", "fill_value": 0}, profile=profile)
    validate("split", {"test_size": 0.3}, profile=profile)


def test_a_split_needs_enough_rows():
    with pytest.raises(CatalogError, match="too few"):
        validate("split", {"test_size": 0.1}, profile={"dataset": {"rows": 12}, "columns": []})


# --- row operations and split ------------------------------------------------------------------

def test_drop_duplicates_keeps_the_first_copy():
    frame = pd.DataFrame({"a": ["1", "2", "1", "3", "2"], "y": ["x", "y", "x", "z", "q"]})
    out, report = apply("drop_duplicates", {}, frame)
    assert out.to_dict("list") == {"a": ["1", "2", "3", "2"], "y": ["x", "y", "z", "q"]}
    assert report == {"tool": "drop_duplicates", "params": {}, "rows_before": 5, "rows_after": 4, "rows_removed": 1,
                      "removed_by_reason": {"duplicate": 1}}


def test_drop_missing_target_removes_only_those_rows():
    frame = pd.DataFrame({"a": ["1", None, "3", "4"], "y": ["x", "y", None, "z"]})
    out, report = apply("drop_missing_target", {"target": "y"}, frame, task_type="multiclass")
    assert out["y"].tolist() == ["x", "y", "z"] and out["a"].isna().sum() == 1 and report["rows_removed"] == 1
    assert report["removed_by_reason"] == {"missing": 1}
    with pytest.raises(CatalogError, match="unknown column"):
        apply("drop_missing_target", {"target": "label"}, frame, task_type="binary")
    with pytest.raises(CatalogError, match="the task type is needed"):
        apply("drop_missing_target", {"target": "y"}, frame)
    with pytest.raises(CatalogError, match="not a row operation"):
        apply("split", {}, frame)


def test_for_regression_drop_missing_target_also_removes_targets_that_are_not_numbers():
    frame = pd.DataFrame({"a": [str(i) for i in range(7)], "y": ["1.5", None, "n/a", "2", "inf", "-3e1", None]})
    out, report = apply("drop_missing_target", {"target": "y"}, frame, task_type="regression")
    assert out["y"].tolist() == ["1.5", "2", "-3e1"] and out["a"].tolist() == ["0", "3", "5"]
    assert report["rows_removed"] == 4 and report["removed_by_reason"] == {"missing": 2, "not_a_number": 2}
    assert prepare_target(out["y"], "regression").tolist() == [1.5, 2.0, -30.0]   # now the model can learn it
    _, report = apply("drop_missing_target", {"target": "y"}, frame, task_type="binary")
    assert report["removed_by_reason"] == {"missing": 2}   # labels: text is a valid value


def test_split_is_stratified_and_repeatable():
    frame = table(500)
    train, test, report = split(frame, target="y", task_type="binary", test_size=0.2)
    assert report == {"tool": "split", "params": {"test_size": 0.2}, "seed": 2026, "stratified": True,
                      "train_rows": 400, "test_rows": 100}
    share = frame["y"].value_counts(normalize=True)["yes"]
    assert abs(train["y"].value_counts(normalize=True)["yes"] - share) < 0.01
    assert abs(test["y"].value_counts(normalize=True)["yes"] - share) < 0.01
    again, _, _ = split(frame, target="y", task_type="binary", test_size=0.2)
    assert again.equals(train)
    _, _, report = split(table(100, task="regression"), target="y", task_type="regression", test_size=0.25)
    assert report["stratified"] is False and report["test_rows"] == 25


def test_split_refuses_a_missing_target_or_a_single_row_class():
    frame = pd.DataFrame({"a": [str(i) for i in range(20)], "y": ["p"] * 10 + ["q"] * 9 + [None]})
    with pytest.raises(CatalogError, match="drop_missing_target"):
        split(frame, target="y", task_type="binary")
    frame.loc[19, "y"] = "r"
    with pytest.raises(CatalogError, match="single row"):
        split(frame, target="y", task_type="multiclass")


# --- the cleaning plan -------------------------------------------------------------------------

@pytest.mark.parametrize("plan, message", [
    (FULL_PLAN[:5], r"word \(text\) must be encoded or dropped"),
    ([p for p in FULL_PLAN if p["tool"] != "encode"], r"color \(categorical\) must be encoded or dropped"),
    (FULL_PLAN + [{"tool": "scale", "params": {"columns": ["height"], "method": "minmax"}}], "height is given scale twice"),
    (FULL_PLAN + [{"tool": "drop_columns", "params": {"columns": ["height"]}}], "height is dropped and also given"),
    ([{"tool": "drop_columns", "params": {"columns": ["height", "color", "word"]}}], "nothing left to learn"),
    (FULL_PLAN + [{"tool": "split", "params": {}}], "'split' is not a fitted transform"),
    (FULL_PLAN + [{"tool": "random_forest", "params": {}}], "'random_forest' is not a fitted transform"),
    (FULL_PLAN + [{"tool": "rm -rf", "params": {}}], "not a fitted transform"),
])
def test_a_plan_that_cannot_work_is_refused(profile, plan, message):
    with pytest.raises(CatalogError, match=message):
        plan_columns(profile, plan)


def test_date_and_constant_columns_must_be_dropped_and_ids_are_dropped_automatically():
    frame = table(120)
    frame["row_id"] = [str(i) for i in range(120)]
    frame["day"] = [f"2026-01-{1 + i % 28:02d}" for i in range(120)]
    frame["origin"] = "lab"
    profile = profile_of(frame)
    with pytest.raises(CatalogError) as refused:
        plan_columns(profile, FULL_PLAN)
    assert "day (datetime) must be dropped" in str(refused.value)
    assert "origin (constant) must be dropped" in str(refused.value) and "row_id" not in str(refused.value)
    _, chains, ids = plan_columns(profile, FULL_PLAN + [{"tool": "drop_columns", "params": {"columns": ["day", "origin"]}}])
    assert ids == ["row_id"] and "row_id" not in chains
    with pytest.raises(CatalogError, match=r"works only on numeric columns, not \['row_id \(id\)'\]"):
        plan_columns(profile, FULL_PLAN + [{"tool": "scale", "params": {"columns": ["row_id"], "method": "standard"}}])


def test_a_retyped_column_follows_its_final_kind():
    frame = table(120)
    frame["row_id"] = [str(i) for i in range(120)]
    # the person keeps the ID as a number, and reads height as labels
    profile = build_profile(frame, target="y", kinds={"row_id": "numeric"})
    _, chains, ids = plan_columns(profile, FULL_PLAN)
    assert ids == [] and chains["row_id"] == []          # kept as a plain number
    caster, _, _ = build_preprocessor(profile, FULL_PLAN)
    assert "row_id" in caster.numeric
    retyped = build_profile(table(120), target="y", kinds={"word": "id"})
    _, chains, ids = plan_columns(retyped, FULL_PLAN[:5])   # word needs no drop: it is an ID now
    assert ids == ["word"]
    with pytest.raises(CatalogError, match=r"works only on numeric columns, not \['color \(text\)'\]"):
        validate("scale", {"columns": ["color"], "method": "standard"},
                 profile=build_profile(table(120), target="y", kinds={"color": "text"}))


def with_booleans(n: int = 120) -> pd.DataFrame:
    """table() plus three boolean columns: smoker (yes/no in mixed case), flag (0/1) and sex (M/F, a
    pair the profiler reads as categorical; a person may retype it to boolean)."""
    frame = table(n)
    frame["smoker"] = [("Yes", "no", "YES", "No")[i % 4] for i in range(n)]
    frame["flag"] = [str(i % 2) for i in range(n)]
    frame["sex"] = [("M", "F")[i % 3 == 0] for i in range(n)]
    return frame


def test_a_boolean_kept_without_encoding_is_read_as_1_0():
    """The owner's bike run (8c5d30): yr, holiday and workingday, stored as 0/1, were refused
    without an encode step. Now a boolean that is not encoded is read as 1/0 inside the model."""
    frame = with_booleans()
    profile = build_profile(frame, target="y")
    kinds = {c["name"]: c["final_kind"] for c in profile["columns"]}
    assert kinds["smoker"] == kinds["flag"] == "boolean" and kinds["sex"] == "categorical"
    assert catalog.boolean_numbers(catalog.columns_of(profile)["smoker"]) == {"Yes": 1, "no": 0, "YES": 1, "No": 0}
    assert catalog.boolean_numbers(catalog.columns_of(profile)["flag"]) == {"0": 0, "1": 1}
    plan = FULL_PLAN + [{"tool": "encode", "params": {"columns": ["sex"], "method": "onehot"}}]
    _, chains, _ = plan_columns(profile, plan)                      # no encode step for smoker or flag
    from pipeline.catalog.transforms import read_as_numbers
    assert set(read_as_numbers(profile, chains)) == {"smoker", "flag"}
    caster, prep, _ = build_preprocessor(profile, plan)
    assert {"smoker", "flag"} <= set(caster.categorical)            # the request still takes the text
    table_out = prep.fit(caster.transform(frame.drop(columns="y"))).transform(caster.transform(frame.drop(columns="y")))
    names = list(prep.get_feature_names_out())
    smoker = table_out[:, [i for i, n in enumerate(names) if n.endswith("smoker")][0]]
    flag = table_out[:, [i for i, n in enumerate(names) if n.endswith("flag")][0]]
    assert smoker.tolist()[:4] == [1.0, 0.0, 1.0, 0.0] and flag.tolist()[:2] == [0.0, 1.0]
    # encoding a boolean stays allowed, and then it is not read as 1/0
    encoded = plan + [{"tool": "encode", "params": {"columns": ["smoker"], "method": "ordinal"}}]
    assert set(read_as_numbers(profile, plan_columns(profile, encoded)[1])) == {"flag"}


def test_a_boolean_without_a_yes_no_pair_must_still_be_encoded():
    profile = build_profile(with_booleans(), target="y", kinds={"sex": "boolean"})
    assert catalog.boolean_numbers(catalog.columns_of(profile)["sex"]) is None
    with pytest.raises(CatalogError, match=r"sex \(boolean\) must be encoded or dropped: its values M/F are not a "
                                           r"yes/no pair"):
        plan_columns(profile, FULL_PLAN)
    plan_columns(profile, FULL_PLAN + [{"tool": "encode", "params": {"columns": ["sex"], "method": "onehot"}}])


def test_a_boolean_read_as_1_0_takes_one_of_its_values_as_a_constant():
    frame = with_booleans()
    frame.loc[::7, "smoker"] = np.nan
    profile = build_profile(frame, target="y")
    plan = FULL_PLAN + [{"tool": "encode", "params": {"columns": ["sex"], "method": "onehot"}}]
    for fill in ("no", "1"):
        plan_columns(profile, plan + [{"tool": "impute", "params": {"columns": ["smoker"], "strategy": "constant",
                                                                     "fill_value": fill}}])
    with pytest.raises(CatalogError, match=r"smoker is read as 1/0, so a constant fill_value must be one of its"):
        plan_columns(profile, plan + [{"tool": "impute", "params": {"columns": ["smoker"], "strategy": "constant",
                                                                     "fill_value": "unknown"}}])
    with pytest.raises(CatalogError, match=r'for a 0/1 boolean, write "0" or "1"'):
        validate("impute", {"columns": ["smoker"], "strategy": "constant", "fill_value": 0}, profile=profile)
    # a model without missing-value handling still needs the gaps imputed
    with pytest.raises(CatalogError, match=r"cannot handle missing values, and these columns have some: \['smoker'\]"):
        build_pipeline(profile, plan, {"tool": "logistic_regression", "params": {}})
    pipe = build_pipeline(profile, plan + [{"tool": "impute", "params": {"columns": ["smoker"],
                                                                          "strategy": "most_frequent"}}],
                          {"tool": "logistic_regression", "params": {}})
    X, y = frame.drop(columns="y"), prepare_target(frame["y"], "binary")
    assert np.isfinite(pipe.fit(X, y).predict_proba(X)).all()


def test_the_1_0_reading_refuses_a_value_that_is_no_yes_no():
    from tools.model_file import BOOLEAN_NUMBERS, BooleanReader, BooleanValueError, read_boolean
    from pipeline.profiling import BOOLEAN_PAIRS

    # the reader knows exactly the pairs the profiler calls boolean, first word 1
    assert [set(pair) for pair in BOOLEAN_PAIRS] == [{a, b} for a, b in zip(list(BOOLEAN_NUMBERS)[5:],
                                                                             list(BOOLEAN_NUMBERS)[:5])]
    assert [read_boolean(v) for v in (" TRUE ", "f", 1, 0.0, "1.0", True)] == [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    assert np.isnan(read_boolean(None)) and np.isnan(read_boolean(np.nan))
    with pytest.raises(BooleanValueError, match="'maybe' is not a yes/no value") as refused:
        BooleanReader(columns=("smoker",)).fit([["yes"]]).transform([["yes"], ["maybe"]])
    assert refused.value.field == "smoker"
    with pytest.raises(BooleanValueError):
        read_boolean(2)


def test_a_plan_needs_a_chosen_target():
    with pytest.raises(CatalogError, match="choose the target"):
        plan_columns(build_profile(table()), FULL_PLAN)


def test_transforms_run_in_a_fixed_order_whatever_the_plan_order(profile):
    _, chains, _ = plan_columns(profile, list(reversed(FULL_PLAN)))
    assert [t for t, _ in chains["height"]] == ["impute", "clip_outliers", "scale"]
    assert [t for t, _ in chains["color"]] == ["impute", "encode"]
    assert "word" not in chains and "y" not in chains


def test_columns_with_the_same_chain_share_one_group():
    frame = table(200)
    frame["weight"] = frame["height"]
    profile = profile_of(frame)
    plan = [dict(p) for p in FULL_PLAN]
    for p in plan[:3]:
        p["params"] = {**p["params"], "columns": ["height", "weight"]}
    caster, prep, _ = build_preprocessor(profile, plan)
    assert caster.numeric == ("height", "weight") and caster.categorical == ("color",)
    assert [cols for _, _, cols in prep.transformers] == [["height", "weight"], ["color"]]


def coded_table(n=300, seed=4):
    """height and level: a code 1 to 6 written as a number, the label that drives y."""
    frame = table(n, seed=seed)
    rng = np.random.default_rng(seed)
    level = rng.integers(1, 7, n)
    frame["level"] = [None if i % 17 == 0 else str(v) for i, v in enumerate(level)]
    frame["y"] = np.where(np.isin(level, [2, 5]), "yes", "no")
    return frame


CODE_PLAN = FULL_PLAN + [{"tool": "impute", "params": {"columns": ["level"], "strategy": "most_frequent"}},
                         {"tool": "encode", "params": {"columns": ["level"], "method": "onehot"}}]


def test_numeric_codes_can_be_encoded_as_labels():
    frame = coded_table()
    profile = profile_of(frame)
    level = next(c for c in profile["columns"] if c["name"] == "level")
    assert level["final_kind"] == "numeric" and level["numeric"]["whole_numbers"] and level["unique"] == 6
    for method in ("onehot", "ordinal"):
        validate("encode", {"columns": ["level"], "method": method}, profile=profile)
    with pytest.raises(CatalogError, match=r"not \['height \(numeric\)'\]"):     # not whole numbers
        validate("encode", {"columns": ["height"], "method": "onehot"}, profile=profile)
    many = profile_of(frame.assign(level=[str(i % 60) for i in range(len(frame))]))
    with pytest.raises(CatalogError, match=r"not \['level \(numeric\)'\]"):      # 60 distinct values
        validate("encode", {"columns": ["level"], "method": "ordinal"}, profile=many)
    # the codes stay numbers (so "2" and 2 in a request are the same label) and become one column each
    pipe = build_pipeline(profile, CODE_PLAN, {"tool": "logistic_regression", "params": {}})
    assert "level" in pipe.named_steps["cast"].numeric
    X, y = frame.drop(columns="y"), prepare_target(frame["y"], "binary")
    pipe.fit(X, y)
    group = next(cols for _, _, cols in pipe.named_steps["prep"].transformers_ if "level" in cols)
    assert group == ["color", "level"]      # same chain as color: one shared encoder, one category list each
    categories = _fitted_group(pipe, "level").named_steps["encode"].categories_
    assert list(categories[1]) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] and list(categories[0]) == ["blue", "green", "red"]
    # y depends on level being 2 or 5: read as labels, a linear model finds it; read as a number, it cannot
    as_labels = evaluate(pipe, X, y, "binary")["balanced_accuracy"]
    as_number = build_pipeline(profile, FULL_PLAN + [{"tool": "impute", "params": {"columns": ["level"],
                                                                                   "strategy": "median"}}],
                               {"tool": "logistic_regression", "params": {}}).fit(X, y)
    assert as_labels > 0.95 > 0.7 > evaluate(as_number, X, y, "binary")["balanced_accuracy"]
    unseen = X.head(2).assign(level=["7", 2])
    assert pipe.predict_proba(unseen).shape == (2, 2)


@pytest.mark.parametrize("extra, message", [
    ([{"tool": "scale", "params": {"columns": ["level"], "method": "standard"}}], "cannot also be given scale"),
    ([{"tool": "clip_outliers", "params": {"columns": ["level"]}}], "cannot also be given clip_outliers"),
])
def test_an_encoded_column_is_not_also_scaled_or_clipped(extra, message):
    with pytest.raises(CatalogError, match=message):
        plan_columns(profile_of(coded_table()), CODE_PLAN + extra)


def test_an_encoded_column_is_not_imputed_with_a_mean():
    plan = FULL_PLAN + [{"tool": "impute", "params": {"columns": ["level"], "strategy": "mean"}},
                        {"tool": "encode", "params": {"columns": ["level"], "method": "ordinal"}}]
    with pytest.raises(CatalogError, match="impute it with most_frequent or constant, not mean"):
        plan_columns(profile_of(coded_table()), plan)


# --- the two model steps the catalog adds (tools/model_file.py) ---------------------------------

def test_type_caster_reads_numbers_and_text_and_keeps_the_feature_order():
    raw = pd.DataFrame({"extra": ["x", "y", "z"], "b": ["u", None, 7], "a": ["1.5", "oops", "inf"]})
    out = TypeCaster(numeric=("a",), categorical=("b",)).fit(raw).transform(raw)
    assert list(out.columns) == ["a", "b"]
    assert out["a"].iloc[0] == 1.5 and out["a"].iloc[1:].isna().all()     # text and infinity become missing
    assert out["b"].tolist()[0] == "u" and pd.isna(out["b"].iloc[1]) and out["b"].iloc[2] == "7"
    with pytest.raises(ValueError, match=r"missing feature columns \['a'\]"):
        TypeCaster(numeric=("a",)).fit(raw).transform(raw.drop(columns="a"))


def test_outlier_clipper_learns_bounds_in_fit_only():
    train = np.array([[1.0], [2.0], [3.0], [4.0], [np.nan], [100.0]])
    clip = OutlierClipper().fit(train)
    q1, q3 = np.nanquantile(train, [0.25, 0.75])
    assert clip.lower_[0] == q1 - 1.5 * (q3 - q1) and clip.upper_[0] == q3 + 1.5 * (q3 - q1)
    out = clip.transform(np.array([[1000.0], [-1000.0], [np.nan], [2.5]]))
    assert out[0, 0] == clip.upper_[0] and out[1, 0] == clip.lower_[0] and np.isnan(out[2, 0]) and out[3, 0] == 2.5
    q = OutlierClipper(method="quantiles", lower_quantile=0.1, upper_quantile=0.9).fit(train)
    assert np.allclose([q.lower_[0], q.upper_[0]], np.nanquantile(train, [0.1, 0.9]))
    with pytest.raises(ValueError, match="unknown clipping method"):
        OutlierClipper(method="zscore").fit(train)


# --- models and the whole pipeline -------------------------------------------------------------

def _fitted_group(pipe, column):
    for _, fitted, columns in pipe.named_steps["prep"].transformers_:
        if column in columns:
            return fitted
    raise AssertionError(column)


def test_every_fitted_step_learns_from_the_training_rows_only():
    # Test rows come from another population (taller, a colour never seen in training): any
    # value learned from them would differ from the training rows' statistics.
    train = table(300, seed=1)
    test = table(100, seed=2, shift=100.0, colors=("purple", "red"))
    full = pd.concat([train, test], ignore_index=True)
    pipe = build_pipeline(profile_of(full), FULL_PLAN, {"tool": "logistic_regression", "params": {}})
    X_train, y_train = train.drop(columns="y"), prepare_target(train["y"], "binary")
    pipe.fit(X_train, y_train)

    heights = pd.to_numeric(train["height"])
    numeric = _fitted_group(pipe, "height")
    median = heights.median()
    assert numeric.named_steps["impute"].statistics_[0] == median
    assert median != pd.to_numeric(full["height"]).median()
    filled = heights.fillna(median).to_numpy()
    q1, q3 = np.quantile(filled, [0.25, 0.75])
    clip = numeric.named_steps["clip_outliers"]
    assert np.isclose(clip.lower_[0], q1 - 1.5 * (q3 - q1)) and np.isclose(clip.upper_[0], q3 + 1.5 * (q3 - q1))
    assert np.isclose(numeric.named_steps["scale"].mean_[0], np.clip(filled, clip.lower_[0], clip.upper_[0]).mean())

    labels = _fitted_group(pipe, "color")
    common = train["color"].mode()[0]
    assert labels.named_steps["impute"].statistics_[0] == common
    assert list(labels.named_steps["encode"].categories_[0]) == ["blue", "green", "red"]   # no purple
    # Serving gets the same transforms: an unseen colour is all zeros, a tall person is clipped.
    out = pipe[:-1].transform(test.drop(columns="y"))
    purple = (test["color"] == "purple").to_numpy()
    assert (out[purple][:, 1:] == 0).all() and np.isclose(out[:, 0].max(), (clip.upper_[0] - numeric.named_steps["scale"].mean_[0]) / numeric.named_steps["scale"].scale_[0])
    assert pipe.predict_proba(test.drop(columns="y")).shape == (100, 2)
    assert features_of(pipe) == ["height", "color"]


def test_a_model_that_cannot_take_missing_values_needs_an_imputer(profile):
    no_impute = [p for p in FULL_PLAN if not (p["tool"] == "impute" and p["params"]["columns"] == ["height"])]
    with pytest.raises(CatalogError, match=r"logistic_regression cannot handle missing values.*\['height'\]"):
        build_pipeline(profile, no_impute, {"tool": "logistic_regression", "params": {}})
    build_pipeline(profile, no_impute, {"tool": "random_forest", "params": {}})          # trees take them
    # an encoded column is covered: both encoders turn a missing category into a number
    no_color_impute = [p for p in FULL_PLAN if not (p["tool"] == "impute" and p["params"]["columns"] == ["color"])]
    build_pipeline(profile, no_color_impute, {"tool": "logistic_regression", "params": {}})


def test_build_pipeline_refuses_a_wrong_model_or_task(profile):
    with pytest.raises(CatalogError, match="does not apply to a binary task"):
        build_pipeline(profile, FULL_PLAN, {"tool": "ridge", "params": {}})
    with pytest.raises(CatalogError, match="not a model"):
        build_pipeline(profile, FULL_PLAN, {"tool": "scale", "params": {}})
    with pytest.raises(CatalogError, match="unsupported request"):
        build_pipeline(profile, FULL_PLAN, {"tool": "xgboost", "params": {}})
    with pytest.raises(CatalogError, match="Extra inputs"):
        build_pipeline(profile, FULL_PLAN, {"tool": "random_forest", "params": {"n_jobs": -1}})


def test_models_use_the_seed_and_their_parameters():
    rf = build_model("random_forest", {"n_estimators": 50, "class_weight": "balanced"})
    assert rf.random_state == 2026 and rf.n_estimators == 50 and rf.class_weight == "balanced"
    assert build_model("hist_gradient_boosting_regressor", {}).random_state == 2026
    assert build_model("ridge", {"alpha": 3.0}).alpha == 3.0
    assert build_model("dummy_classifier").strategy == "most_frequent"
    assert build_model("dummy_regressor").strategy == "mean"


def test_prepare_target():
    assert prepare_target(pd.Series(["1.5", "2", "-3e2"]), "regression").tolist() == [1.5, 2.0, -300.0]
    assert prepare_target(pd.Series(["0", "1"]), "binary").tolist() == ["0", "1"]
    with pytest.raises(CatalogError, match="1 values are not, e.g. 'n/a'"):
        prepare_target(pd.Series(["1", "n/a", "3"]), "regression")
    with pytest.raises(CatalogError, match="drop_missing_target"):
        prepare_target(pd.Series(["a", None]), "binary")


PLANS = [
    FULL_PLAN,
    [{"tool": "impute", "params": {"columns": ["height"], "strategy": "constant", "fill_value": 0}},
     {"tool": "clip_outliers", "params": {"columns": ["height"], "method": "quantiles"}},
     {"tool": "scale", "params": {"columns": ["height"], "method": "minmax"}},
     {"tool": "encode", "params": {"columns": ["color", "word"], "method": "ordinal"}}],
    [{"tool": "impute", "params": {"columns": ["height"], "strategy": "mean"}},
     {"tool": "scale", "params": {"columns": ["height"], "method": "none"}},
     {"tool": "impute", "params": {"columns": ["color"], "strategy": "constant", "fill_value": "none"}},
     {"tool": "encode", "params": {"columns": ["color"], "method": "onehot"}},
     {"tool": "drop_columns", "params": {"columns": ["word"]}}],
]


def test_every_catalog_model_round_trips_through_a_model_file():
    """Every model with every plan, for each task type: saved with skops, loaded with
    load_model (the allow-list), same predictions. The types they need are exactly the
    catalog part of TRUSTED_TYPES."""
    needed = set()
    for task in ("binary", "multiclass", "regression"):
        frame = table(200, seed=3, task=task)
        profile = profile_of(frame)
        assert profile["target"]["task_type"] == task
        X, y = frame.drop(columns="y"), prepare_target(frame["y"], task)
        for model in for_task(task, kind="model"):
            for plan in PLANS:
                params = {"n_estimators": 20} if "forest" in model else {}
                pipe = build_pipeline(profile, plan, {"tool": model, "params": params})
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")   # convergence warnings of the linear models
                    pipe.fit(X, y)
                data = dump_model(pipe)
                needed |= set(sio.get_untrusted_types(data=data))
                loaded = load_model(data)
                assert np.array_equal(loaded.predict(X), pipe.predict(X)), (task, model)
                if task != "regression":
                    assert np.array_equal(loaded.predict_proba(X), pipe.predict_proba(X))
    frame = with_booleans(200)                                  # booleans read as 1/0 (BooleanReader)
    profile, X, y = profile_of(frame), frame.drop(columns="y"), prepare_target(frame["y"], "binary")
    plan = FULL_PLAN + [{"tool": "encode", "params": {"columns": ["sex"], "method": "onehot"}}]
    for model in ("logistic_regression", "hist_gradient_boosting"):
        pipe = build_pipeline(profile, plan, {"tool": model, "params": {}}).fit(X, y)
        data = dump_model(pipe)
        needed |= set(sio.get_untrusted_types(data=data))
        assert np.array_equal(load_model(data).predict_proba(X), pipe.predict_proba(X)), model
    assert needed == {"numpy.dtype", "sklearn.tree._tree.Tree",
                      "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                      "tools.model_file.BooleanReader", "tools.model_file.OutlierClipper",
                      "tools.model_file.TypeCaster"}
    assert needed <= TRUSTED_TYPES


# --- metrics -----------------------------------------------------------------------------------

class Fixed:
    """A stand-in model with fixed outputs, to check the metrics by hand."""

    def __init__(self, pred, proba=None, classes=None):
        self.pred, self.proba, self.classes_ = np.asarray(pred), proba, classes

    def predict(self, X):
        return self.pred[:len(X)]

    def predict_proba(self, X):
        return np.asarray(self.proba)[:len(X)]


def test_binary_metrics_match_scikit_learn():
    y = np.array(["no", "no", "yes", "yes", "no", "yes"])
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.55, 0.45], [0.2, 0.8], [0.1, 0.9]])
    pred = np.where(proba[:, 1] > 0.5, "yes", "no")
    scores = evaluate(Fixed(pred, proba, ["no", "yes"]), pd.DataFrame(index=range(6)), y, "binary")
    assert scores == {"roc_auc": round(roc_auc_score(y == "yes", proba[:, 1]), 6),
                      "f1_macro": round(f1_score(y, pred, average="macro"), 6),
                      "balanced_accuracy": round(balanced_accuracy_score(y, pred), 6)}
    assert higher_is_better("roc_auc") and not higher_is_better("rmse")


def test_a_dummy_baseline_scores_chance():
    frame = table(300)
    profile = profile_of(frame)
    pipe = build_pipeline(profile, FULL_PLAN, {"tool": "dummy_classifier", "params": {}})
    X, y = frame.drop(columns="y"), prepare_target(frame["y"], "binary")
    scores = evaluate(pipe.fit(X, y), X, y, "binary")
    assert scores["roc_auc"] == 0.5 and scores["balanced_accuracy"] == 0.5
    real = build_pipeline(profile, FULL_PLAN, {"tool": "hist_gradient_boosting", "params": {}}).fit(X, y)
    assert evaluate(real, X, y, "binary")["roc_auc"] > 0.8


def test_multiclass_metrics_and_a_metric_that_cannot_be_computed():
    y = np.array(["a", "b", "c", "a", "b", "c"])
    proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.5, 0.4, 0.1], [0.3, 0.3, 0.4], [0.2, 0.2, 0.6]])
    pred = np.array(["a", "b", "c", "a", "c", "c"])
    model = Fixed(pred, proba, ["a", "b", "c"])
    scores = evaluate(model, pd.DataFrame(index=range(6)), y, "multiclass")
    assert scores["roc_auc_macro"] == round(roc_auc_score(y, proba, multi_class="ovr", average="macro"), 6)
    assert scores["f1_macro"] == round(f1_score(y, pred, average="macro"), 6)
    single = evaluate(model, pd.DataFrame(index=range(2)), np.array(["a", "a"]), "multiclass")
    assert single["roc_auc_macro"] is None and single["notes"] == ["roc_auc_macro: these rows hold a single class"]


def test_regression_metrics_by_hand():
    y, pred = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 3.0, 3.0, 2.0])
    scores = evaluate(Fixed(pred), pd.DataFrame(index=range(4)), y, "regression")
    assert scores["mae"] == 0.75 and scores["rmse"] == round(np.sqrt(5 / 4), 6)
    assert scores["r2"] == round(1 - 5 / 5, 6)
    with pytest.raises(CatalogError, match="unknown task type"):
        evaluate(Fixed(pred), pd.DataFrame(index=range(4)), y, "ranking")


def test_the_confusion_matrix_counts_true_classes_by_predicted_class():
    y = np.array(["no", "no", "yes", "yes", "no", "yes"])
    pred = np.array(["no", "yes", "yes", "no", "no", "yes"])
    result = confusion(Fixed(pred, None, ["no", "yes"]), pd.DataFrame(index=range(6)), y, "binary")
    assert result == {"labels": ["no", "yes"], "matrix": [[2, 1], [1, 2]]}     # rows: true class, columns: predicted
    assert confusion(Fixed(pred), pd.DataFrame(index=range(6)), y, "regression") is None
    many = [str(i) for i in range(21)]
    assert confusion(Fixed(np.array(many), None, many), pd.DataFrame(index=range(21)), np.array(many), "multiclass") is None


def test_group_metrics_and_the_gap():
    n = 60
    y = np.array(["no", "yes"] * (n // 2))
    proba = np.column_stack([np.where(y == "yes", 0.2, 0.8), np.where(y == "yes", 0.8, 0.2)])
    pred = y.copy()
    pred[:20] = "no"                                       # group A: half its "yes" rows wrong
    groups = pd.Series(["A"] * 20 + ["B"] * 34 + ["C"] * 4 + [None] * 2)
    result = group_metrics(Fixed(pred, proba, ["no", "yes"]), pd.DataFrame(index=range(n)), y, "binary", groups)
    assert set(result["groups"]) == {"A", "B", "C", "(missing)"}
    assert result["groups"]["A"]["balanced_accuracy"] == 0.5 and result["groups"]["B"]["balanced_accuracy"] == 1.0
    assert result["groups"]["C"] == {"rows": 4, "notes": ["fewer than 10 test rows: no metrics"]}
    assert result["gap"]["balanced_accuracy"] == 0.5 and result["gap"]["roc_auc"] == 0.0
