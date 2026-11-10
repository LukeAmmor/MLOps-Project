"""Unit tests (no network) for the deterministic profile (pipeline/profiling.py) on small
synthetic messy CSV files: column kinds, missing values, mixed types, IDs, constants,
duplicates, binary / multiclass / regression targets, leakage, target candidates, the
issue ranking and the agent summary's size budget. Also: the credit dataset goes through
with no credit-specific code, and the data-step tasks store the profile with the run."""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import profiling, tasks
from pipeline.ingest import load_csv
from pipeline.profiling import build_profile, detect_task, summarize
from tests.fakes import CANONICAL_COLUMNS, MemoryS3, credit_table

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = "agentic-20261105T120000Z-a1b2c3"


def messy_csv(n: int = 240, seed: int = 0, sep: str = ";", encoding: str = "latin-1") -> bytes:
    """Every kind of column, with the usual problems."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Client ID": [f"C{i:05d}" for i in range(n)],
        "âge": rng.integers(18, 80, n).astype(str),
        "revenu": [f"{x:.2f}".replace(".", ",") for x in rng.normal(3000, 800, n)],
        "ville": rng.choice(["Rabat", "Casablanca", "Fès"], n),
        "commentaire": [f"client numéro {i} très content" for i in range(n)],
        "inscription": [f"2024-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)],
        "actif": rng.choice(["yes", "no"], n),
        "pays": ["MA"] * n,
        "code_postal": [str(10000 + i % 7) if i % 25 else "inconnu" for i in range(n)],
        "segment": rng.choice(["A", "B", "C", "D"], n),
        "prix": [f"{x:.2f}".replace(".", ",") for x in rng.gamma(2, 50, n)],
    })
    df.loc[::12, "revenu"] = ""
    df.loc[::40, "ville"] = "?"
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)  # 5 duplicate rows
    return df.to_csv(index=False, sep=sep).encode(encoding)


@pytest.fixture(scope="module")
def messy():
    frame, info = load_csv(messy_csv(), "clients.csv")
    return frame, info


def kinds(profile: dict) -> dict:
    return {c["name"]: c["final_kind"] for c in profile["columns"]}


def test_column_kinds_of_a_messy_file(messy):
    profile = build_profile(*messy)
    assert kinds(profile) == {"Client ID": "id", "âge": "numeric", "revenu": "numeric", "ville": "categorical",
                              "commentaire": "text", "inscription": "datetime", "actif": "boolean",
                              "pays": "constant", "code_postal": "numeric", "segment": "categorical",
                              "prix": "numeric"}
    columns = {c["name"]: c for c in profile["columns"]}
    assert columns["revenu"]["missing"] == 20 + 1 and "some_missing" in columns["revenu"]["flags"]
    assert columns["code_postal"]["non_numeric"]["examples"] == ["inconnu"] and "mixed_types" in columns["code_postal"]["flags"]
    assert columns["Client ID"]["id_reason"] == "name"
    assert columns["ville"]["missing"] == 7 and columns["ville"]["top_values"][0]["value"] in ("Rabat", "Casablanca", "Fès")
    s = columns["prix"]["numeric"]
    assert s["min"] > 0 and s["q1"] <= s["median"] <= s["q3"] and 0 <= s["outlier_share"] < 0.2
    assert profile["load"]["decimal_comma_columns"] == ["revenu", "prix"] and profile["load"]["question_marks_as_missing"] == 7


def test_dataset_level_facts(messy):
    data = build_profile(*messy)["dataset"]
    assert data["rows"] == 245 and data["columns"] == 11 and data["duplicate_rows"] == 5
    assert data["name"] == "clients.csv" and len(data["sha256"]) == 64
    assert data["kinds"]["numeric"] == 4 and sum(data["kinds"].values()) == 11
    # revenu: every 12th of 240 rows (20) and ville: every 40th (6), plus row 0 duplicated
    assert data["missing_cells"] == 21 + 7 and data["rows_with_missing"] == 20 + 6 - 2 + 1


def test_profile_is_strict_json_with_a_schema_version(messy):
    profile = build_profile(*messy, target="prix")
    assert profile["schema_version"] == profiling.SCHEMA_VERSION == 2
    assert json.loads(json.dumps(profile, allow_nan=False)) == profile


def frame_of(**columns) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(v, dtype="str") for k, v in columns.items()})


@pytest.mark.parametrize("values, kind", [
    (["1", "0", "1", "0"], "boolean"),
    (["True", "false", "TRUE"], "boolean"),
    (["1", "2", "1", "2"], "numeric"),            # two codes that are not yes/no
    (["M", "F", "M"], "categorical"),
    (["x", None, "x"], "constant"),
    ([None, None], "constant"),
    (["1.5", "2", "-3e2", "4"], "numeric"),
    ([str(i) for i in range(1, 31)], "id"),        # consecutive whole numbers, all distinct
    ([str(i * 7) for i in range(1, 31)], "numeric"),  # distinct but with gaps: amounts, not an ID
    ([f"{i / 3:.3f}" for i in range(1, 31)], "numeric"),
    ([f"k{i}x" for i in range(30)], "id"),         # text codes, no spaces, all distinct
    ([f"word {i}" for i in range(60)], "text"),
    ([f"cat{i % 40}" for i in range(80)], "categorical"),
    ([f"cat{i % 60}" for i in range(120)], "text"),  # more than 50 labels
    (["2024-01-31", "2023-12-01 10:30", "31/01/2024", "01.02.2024"], "datetime"),
])
def test_kind_rules(values, kind):
    assert profiling.infer_kind("col", pd.Series(values, dtype="str"))[0] == kind


def test_values_that_differ_only_in_case_are_flagged():
    profile = build_profile(frame_of(flag=["True", "TRUE", "false", "True"] * 5, x=[str(i % 4) for i in range(20)]))
    column = profile["columns"][0]
    assert column["final_kind"] == "boolean" and "mixed_case" in column["flags"]
    assert any(i["code"] == "mixed_case" and i["column"] == "flag" for i in profile["issues"])


def test_code_like_columns_are_flagged_as_a_fact():
    n = 240
    frame = pd.DataFrame({
        "level": [i % 7 for i in range(n)],               # 7 whole values: code-like
        "status": [i % 12 - 2 for i in range(n)],         # 12, with negatives: code-like
        "count": [i % 13 for i in range(n)],              # 13: not
        "rate": [(i % 5) / 2 for i in range(n)],          # not whole
        "y": ["a", "b"] * (n // 2)})
    profile = build_profile(frame, target="y")
    flagged = [c["name"] for c in profile["columns"] if "code_like" in c["flags"]]
    assert flagged == ["level", "status"]
    retyped = build_profile(frame, target="y", kinds={"level": "categorical"})
    assert [c["name"] for c in retyped["columns"] if "code_like" in c["flags"]] == ["status"]   # numeric only
    text = summarize(profile)
    assert "level: code-like, whole numbers with 7 distinct values (0 to 6)" in text and "flags code_like" in text


def test_the_person_can_retype_a_column_and_both_kinds_are_kept(messy):
    frame, info = messy
    profile = build_profile(frame, info, kinds={"Client ID": "text", "code_postal": "categorical"})
    columns = {c["name"]: c for c in profile["columns"]}
    assert (columns["Client ID"]["inferred_kind"], columns["Client ID"]["final_kind"]) == ("id", "text")
    assert (columns["code_postal"]["inferred_kind"], columns["code_postal"]["final_kind"]) == ("numeric", "categorical")
    assert "numeric" not in columns["code_postal"] and columns["code_postal"]["top_values"]
    assert columns["âge"]["inferred_kind"] == columns["âge"]["final_kind"] == "numeric"
    assert profile["dataset"]["retyped"] == {"Client ID": {"from": "id", "to": "text"},
                                             "code_postal": {"from": "numeric", "to": "categorical"}}
    assert not any(i["code"] == "id_column" for i in profile["issues"])   # no longer an identifier
    assert "Retyped by the person: Client ID id->text, code_postal numeric->categorical" in summarize(profile)
    assert "code_postal | categorical (inferred numeric)" in summarize(profile)
    marked = build_profile(frame, info, kinds={"âge": "id"})
    assert next(c for c in marked["columns"] if c["name"] == "âge")["id_reason"] == "retyped by the person"


def test_a_numeric_id_retyped_numeric_gets_numeric_facts():
    profile = build_profile(frame_of(row=[str(i) for i in range(1, 31)], y=["a", "b", "c"] * 10),
                            kinds={"row": "numeric"})
    row = profile["columns"][0]
    assert (row["inferred_kind"], row["final_kind"]) == ("id", "numeric")
    assert row["numeric"]["min"] == 1 and row["numeric"]["max"] == 30 and "id_reason" not in row


@pytest.mark.parametrize("kinds, message", [
    ({"commentaire": "numeric"}, "commentaire: fewer than half of its values are numbers"),
    ({"segment": "boolean"}, "exactly two distinct values"),
    ({"commentaire": "categorical"}, "more than 50 categories"),
    ({"prix": "constant"}, "not 'constant'"),
    ({"prix": "datetime"}, "not 'datetime'"),
    ({"nope": "numeric"}, "unknown column 'nope'"),
])
def test_a_retyping_the_values_do_not_allow_is_refused(messy, kinds, message):
    frame, info = messy
    with pytest.raises(profiling.ProfileError, match=message):
        build_profile(frame, info, kinds=kinds)


def test_the_person_can_pick_an_alternative_task_type():
    frame = frame_of(x=[str(i) for i in range(40)], y=[str(i % 5) for i in range(40)])
    detected = build_profile(frame, target="y")["target"]
    assert detected["task_type"] == "multiclass" and detected["alternatives"] == ["regression"]
    chosen = build_profile(frame, target="y", task_type="regression")
    target = chosen["target"]
    assert (target["task_type"], target["inferred_task_type"], target["alternatives"]) == \
        ("regression", "multiclass", ["multiclass"])
    assert "distribution" in target and "class_counts" not in target
    assert "y: regression (chosen by the person; detected multiclass" in summarize(chosen)
    with pytest.raises(profiling.ProfileError, match="task type 'regression' is not possible here"):
        build_profile(frame_of(x=[str(i) for i in range(10)], y=["a", "b"] * 5), target="y", task_type="regression")


def test_a_name_marks_an_id_only_when_values_are_mostly_distinct():
    assert profiling.infer_kind("customer_id", pd.Series([str(i * 13) for i in range(50)], dtype="str"))[0] == "id"
    assert profiling.infer_kind("CustomerID", pd.Series([str(i % 5) for i in range(50)], dtype="str"))[0] == "numeric"
    assert profiling.name_words("CustomerID") == ["customer", "id"]


@pytest.mark.parametrize("values, task, alternatives", [
    (["0", "1", "1"], "binary", []),
    (["yes", "no", None], "binary", []),
    (["a", "b", "c"], "multiclass", []),
    ([str(i % 5 + 1) for i in range(50)], "multiclass", ["regression"]),      # ratings 1-5
    ([str(i % 15) for i in range(50)], "regression", ["multiclass"]),         # 15 whole values
    ([str(i) for i in range(100)], "regression", []),
    ([f"{i / 7:.2f}" for i in range(30)], "regression", []),
    ([f"label{i}" for i in range(30)], "unusable", []),
    (["only"], "unusable", []),
    ([f"{i * 1.5}" for i in range(39)] + ["unknown"], "regression", []),      # 39 of 40 values are numbers
    ([str(i % 5 + 1) for i in range(39)] + ["n/a"], "multiclass", []),        # a rating with a bad label: 6 labels
])
def test_task_type_rules(values, task, alternatives):
    detected = detect_task(pd.Series(values, dtype="str"))
    assert (detected["task_type"], detected["alternatives"]) == (task, alternatives)
    assert detected["rule"]


def test_a_regression_target_with_a_few_values_that_are_not_numbers():
    frame = frame_of(x=[str(i) for i in range(40)], y=[f"{i * 1.5}" for i in range(39)] + ["unknown"])
    profile = build_profile(frame, target="y")
    target = profile["target"]
    assert target["task_type"] == "regression" and target["not_numbers"] == 1
    assert "1 values are not numbers (drop_missing_target removes them)" in target["rule"]
    assert any(i["code"] == "target_not_numbers" and i["severity"] == "high" for i in profile["issues"])


def test_multiclass_target_balance_and_rare_class():
    y = ["a"] * 60 + ["b"] * 35 + ["c"] * 4 + ["d"]
    frame = frame_of(x=[str(i % 3) for i in range(100)], y=y)
    profile = build_profile(frame, target="y")
    target = profile["target"]
    assert target["task_type"] == "multiclass" and target["classes"] == 4
    assert [c["value"] for c in target["class_counts"]] == ["a", "b", "c", "d"]
    assert target["minority_share"] == 0.01 and target["imbalance_ratio"] == 60 and target["smallest_class"] == 1
    codes = [i["code"] for i in profile["issues"]]
    assert codes[0] == "rare_class" and "imbalance" in codes


def test_regression_target_distribution(messy):
    target = build_profile(*messy, target="prix")["target"]
    assert target["task_type"] == "regression" and target["missing"] == 0
    assert set(target["distribution"]) >= {"min", "max", "mean", "median", "std", "skew"}
    assert target["distribution"]["skew"] > 0  # gamma prices: long right tail


def test_missing_target_values_are_a_high_issue():
    frame = frame_of(x=[str(i) for i in range(40)], y=["0", "1"] * 18 + [None] * 4)
    issues = build_profile(frame, target="y")["issues"]
    assert issues[0] == {"severity": "high", "code": "target_missing", "column": "y",
                         "message": "4 rows have no target value"}


def test_leakage_copy_correlated_and_predictive_columns():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.choice(["0", "1"], n, p=[0.7, 0.3])
    score = y.astype(float) * 10 + rng.normal(0, 0.3, n)
    frame = frame_of(
        y=y,
        outcome_text=np.where(y == "1", "defaulted", "paid"),           # the target under another name
        score=[f"{v:.3f}" for v in score],                               # almost perfectly correlated
        status=np.where(y == "1", "late", rng.choice(["ok", "fine"], n)),  # determines the class
        noise=[f"{v:.3f}" for v in rng.normal(0, 1, n)],
        group=rng.choice(["a", "b", "c"], n),
        y_previous=rng.choice(["0", "1"], n),                            # only the name resembles
    )
    leaks = {f["column"]: f["code"] for f in build_profile(frame, target="y")["target"]["leakage"]}
    # y_previous is not flagged by name: a one-letter target name is too short to compare
    assert leaks == {"outcome_text": "copy_of_target", "score": "correlated_with_target", "status": "predicts_target"}


def test_regression_leakage_is_a_rescaled_copy():
    rng = np.random.default_rng(2)
    price = rng.gamma(2, 50, 300)
    frame = frame_of(price=[f"{v:.2f}" for v in price], price_cents=[f"{v * 100:.0f}" for v in price],
                     rooms=[str(v) for v in rng.integers(1, 6, 300)])
    leaks = build_profile(frame, target="price")["target"]["leakage"]
    assert [(f["column"], f["severity"]) for f in leaks if f["severity"] == "high"] == [("price_cents", "high")]



def bike_like(n=2000, seed=4):
    """Shaped like UCI Bike Sharing (hour.csv): cnt = casual + registered, casual far less
    correlated with cnt than the correlation rule needs."""
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, n)
    registered = rng.poisson(5 + 150 * np.exp(-((hour - 17) ** 2) / 8) + 80 * np.exp(-((hour - 8) ** 2) / 4))
    casual = rng.poisson(5 + 40 * rng.random(n) * (hour > 9) * (hour < 19))
    temp = rng.random(n).round(2)
    return {"hr": hour, "temp": temp, "casual": casual, "registered": registered, "cnt": casual + registered}


def test_two_columns_that_add_up_to_the_target_are_both_flagged():
    data = bike_like()
    assert abs(np.corrcoef(data["casual"], data["cnt"])[0, 1]) < profiling.LEAK_CORRELATION   # not caught by r alone
    frame = frame_of(**{k: [str(v) for v in values] for k, values in data.items()})
    leaks = {f["column"]: f for f in build_profile(frame, target="cnt")["target"]["leakage"]}
    assert set(leaks) == {"casual", "registered"}
    assert leaks["casual"]["code"] == "sum_of_target" and leaks["casual"]["severity"] == "high"
    assert leaks["casual"]["reason"] == "with registered it gives the target (casual + registered = cnt) in 100.0% of rows"
    # registered is also correlated (r >= 0.95): the first reason stays, the pair is added to it
    assert leaks["registered"]["reason"].endswith("; with casual it gives the target (casual + registered = cnt) "
                                                  "in 100.0% of rows")
    issues = [i["code"] for i in build_profile(frame, target="cnt")["issues"]]
    assert "leakage_sum_of_target" in issues


def test_a_difference_near_exact_on_most_rows_is_flagged_and_a_rough_one_is_not():
    rng = np.random.default_rng(5)
    n = 1000
    gross, tax = rng.gamma(2, 100, n).round(2), rng.gamma(2, 5, n).round(2)
    net = gross - tax
    net[:5] = net[:5] + 1.0                                     # 0.5% of rows do not fit: still "most rows"
    rough = gross - tax + rng.normal(0, 0.5, n)                 # close, but not near-exact
    frame = frame_of(gross=[f"{v:.2f}" for v in gross], tax=[f"{v:.2f}" for v in tax],
                     net=[f"{v:.6f}" for v in net], rough=[f"{v:.6f}" for v in rough])
    def pairs(target, left_out):   # columns whose reason names a sum or difference giving the target
        leaks = build_profile(frame.drop(columns=[left_out]), target=target)["target"]["leakage"]
        return {f["column"]: f["code"] for f in leaks if f" = {target})" in f["reason"]}
    # gross is also correlated with net (tax is small): it keeps that code, the pair is added to its reason
    assert pairs("net", "rough") == {"gross": "correlated_with_target", "tax": "sum_of_target"}
    assert "(gross - tax = net) in 99.5% of rows" in next(
        f["reason"] for f in build_profile(frame.drop(columns=["rough"]), target="net")["target"]["leakage"]
        if f["column"] == "tax")
    assert pairs("rough", "net") == {}


def test_a_copy_of_the_target_beside_a_column_of_zeros_is_not_a_pair():
    rng = np.random.default_rng(6)
    n = 500
    y = rng.integers(0, 100, n)
    zeros = np.where(rng.random(n) < 0.995, 0, rng.integers(1, 5, n))   # mostly zero, not constant
    frame = frame_of(y=[str(v) for v in y], copy=[str(v) for v in y], zeros=[str(v) for v in zeros],
                     other=[str(v) for v in rng.integers(0, 50, n)])
    leaks = {f["column"]: f["code"] for f in build_profile(frame, target="y")["target"]["leakage"]}
    assert leaks == {"copy": "copy_of_target"}                          # zeros is not flagged with it

def test_no_leakage_on_an_honest_imbalanced_target():
    rng = np.random.default_rng(3)
    n = 1000
    frame = frame_of(y=rng.choice(["0", "1"], n, p=[0.995, 0.005]), city=rng.choice(["a", "b"], n))
    # Always guessing "0" is already 99.5% right: a column that does no better is no leak.
    assert build_profile(frame, target="y")["target"]["leakage"] == []


def test_target_candidates_rank_names_and_the_last_column(messy):
    candidates = build_profile(*messy)["target_candidates"]
    assert candidates[0]["column"] == "prix" and "last column" in candidates[0]["signals"]
    assert all(c["column"] not in ("Client ID", "commentaire", "pays", "inscription") for c in candidates)
    frame = frame_of(label=["a", "b"] * 20, f1=[str(i % 7) for i in range(40)], f2=[str(i % 3) for i in range(40)])
    first = build_profile(frame)["target_candidates"][0]
    assert first["column"] == "label" and "name suggests a target" in first["signals"]


def test_issues_come_most_important_first(messy):
    issues = build_profile(*messy, target="prix")["issues"]
    order = [profiling.SEVERITY_ORDER[i["severity"]] for i in issues]
    assert order == sorted(order)
    codes = {i["code"] for i in issues}
    assert {"duplicates", "id_column", "constant", "mixed_types", "high_cardinality", "datetime",
            "some_missing", "question_marks", "decimal_comma"} <= codes


def test_summary_keeps_the_important_parts_within_its_budget(messy):
    profile = build_profile(*messy, target="prix")
    text = summarize(profile)
    assert len(text) <= profiling.SUMMARY_MAX_CHARS
    assert text.index("Target prix: regression") < text.index("Issues") < text.index("Columns")
    assert "Client ID: looks like an identifier" in text and "Not shown" not in text


def test_summary_of_a_wide_dataset_is_cut_with_a_count():
    rng = np.random.default_rng(4)
    frame = frame_of(**{f"feature_{i:03d}_with_a_long_name": [f"{v:.2f}" for v in rng.normal(0, 1, 50)]
                        for i in range(300)}, target=rng.choice(["a", "b"], 50))
    profile = build_profile(frame, target="target")
    text = summarize(profile, max_chars=3000)
    assert len(text) <= 3000 and text.endswith(".")
    assert "Not shown (size limit):" in text and "more columns" in text
    assert text.startswith("Dataset (unnamed): 50 rows, 301 columns")
    full = summarize(profile)
    assert len(full) <= profiling.SUMMARY_MAX_CHARS
    # agents/llm.py counts 3 characters per token: the summary leaves most of num_ctx 8192
    assert len(full) / 3 < (8192 - 1024) / 2


def test_many_issues_of_one_kind_share_one_summary_line():
    rng = np.random.default_rng(6)
    columns = {f"c{i}": [f"{v:.2f}" for v in np.r_[rng.normal(0, 1, 80), rng.normal(0, 1, 20) * 50]] for i in range(8)}
    profile = build_profile(frame_of(**columns, y=rng.choice(["a", "b"], 100)), target="y")
    assert sum(i["code"] == "outliers" for i in profile["issues"]) == 8
    lines = [line for line in summarize(profile).splitlines() if line.startswith("- [") and "outlier" in line]
    assert len(lines) == 1 and lines[0].startswith("- [low] outliers in 8 columns: c0, c1")


def test_summary_before_a_target_lists_candidates(messy):
    text = summarize(build_profile(*messy))
    assert "Target candidates:" in text and "- prix (regression)" in text


# --- the credit dataset, with no credit-specific code ----------------------------------------------

def test_the_credit_dataset_goes_through_with_no_credit_specific_code():
    table = credit_table(3000, seed=5)
    assert list(table.columns) == CANONICAL_COLUMNS
    frame, info = load_csv(table.to_csv(index=False).encode(), "credit.csv")
    profile = build_profile(frame, info)
    assert profile["target_candidates"][0]["column"] == "default_next_month"
    profile = build_profile(frame, info, target="default_next_month")
    target = profile["target"]
    assert target["task_type"] == "binary" and target["leakage"] == []
    assert kinds(profile)["id"] == "id" and kinds(profile)["sex"] == "numeric"
    assert {k for c, k in kinds(profile).items() if c not in ("id", "default_next_month")} == {"numeric"}
    assert profile["issues"][0]["code"] == "id_column"
    # No credit name anywhere in the ingest and profiling code.
    code = (ROOT / "pipeline" / "ingest.py").read_text() + (ROOT / "pipeline" / "profiling.py").read_text()
    for word in ["credit", '"sex"'] + [c for c in CANONICAL_COLUMNS if len(c) > 3]:
        assert word not in code.lower(), word


# --- the data-step tasks ------------------------------------------------------------------------

@pytest.fixture
def s3(monkeypatch):
    store = MemoryS3()
    monkeypatch.setattr(tasks, "s3_client", lambda: store)
    return store


def test_ingest_task_stores_the_file_and_the_profile_with_the_run(s3):
    data = messy_csv(60)
    result = tasks.run("ingest", {"run_id": RUN_ID,
                                  "file": {"name": "clients.csv", "data_b64": base64.b64encode(data).decode()}})
    out = result["outputs"]
    assert out["dataset"]["key"].startswith("datasets/") and out["dataset"]["info"]["encoding"] == "latin-1"
    assert out["profile_ref"]["key"] == f"profiles/{RUN_ID}/profile.json"
    assert s3.keys("processed-data") == [f"profiles/{RUN_ID}/profile.json"]
    assert out["profile"]["target"] is None and out["profile"]["schema_version"] == 2
    assert result["artifacts"] == [out["profile_ref"] | {"kind": "profile"}]
    json.dumps(result, allow_nan=False)

    target = tasks.run("profile", {"run_id": RUN_ID, "dataset": out["dataset"], "target": "prix"})["outputs"]
    assert target["profile"]["target"]["task_type"] == "regression"
    assert target["profile_ref"]["key"].startswith(f"profiles/{RUN_ID}/choices-")
    again = tasks.run("profile", {"run_id": RUN_ID, "dataset": out["dataset"], "target": "prix"})["outputs"]
    assert again["profile_ref"] == target["profile_ref"]  # same analysis: read back, not rewritten
    retyped = tasks.run("profile", {"run_id": RUN_ID, "dataset": out["dataset"], "target": "prix",
                                    "kinds": {"segment": "text"}})["outputs"]
    assert retyped["profile_ref"]["key"] != target["profile_ref"]["key"]   # other choices, other file
    assert kinds(retyped["profile"])["segment"] == "text"


def test_ingest_refusal_stores_nothing(s3):
    from pipeline.ingest import IngestError

    with pytest.raises(IngestError, match="only one column"):
        tasks.run("ingest", {"run_id": RUN_ID, "file": {"name": "x.csv", "data_b64": base64.b64encode(b"a\n1\n").decode()}})
    assert s3.versions == {}


def test_ingest_runs_in_the_data_step():
    assert tasks.STEP_OF["ingest"] == tasks.STEP_OF["profile"] == "data"


def test_a_removed_empty_column_is_a_warning_in_the_facts_and_for_the_agent():
    profile = build_profile(*load_csv(b"a,b,\n1,x,\n2,y,\n3,z,\n", "t.csv"))
    assert profile["load"]["empty_columns_removed"] == [3] and profile["dataset"]["columns"] == 2
    warning = next(i for i in profile["issues"] if i["code"] == "empty_column_removed")
    assert warning["message"] == "empty unnamed column 3 removed, likely trailing delimiter"
    assert warning["severity"] == "medium" and warning["message"] in summarize(profile)


def test_many_removed_columns_make_one_compact_warning():
    extra = b"," * 20
    profile = build_profile(*load_csv(b"a,b" + extra + b"\n1,x" + extra + b"\n2,y" + extra + b"\n", "t.csv"))
    warnings = [i for i in profile["issues"] if i["code"] == "empty_column_removed"]
    assert len(warnings) == 1 and "columns 3, 4, 5" in warnings[0]["message"] and warnings[0]["message"].count(",") < 15


def test_the_warning_comes_before_other_issues_of_its_level_so_the_facts_keep_it():
    rows = "".join(f"{i},{i % 3},\n" for i in range(1, 31))
    profile = build_profile(*load_csv(f"id,plan,\n{rows}".encode(), "t.csv"))
    medium = [i["code"] for i in profile["issues"] if i["severity"] == "medium"]
    assert medium[0] == "empty_column_removed" and "id_column" in medium


def test_an_unnamed_column_with_values_is_flagged_for_the_ingest_step():
    profile = build_profile(*load_csv(b"a,,c\n1,x,3\n2,y,4\n5,x,6\n", "t.csv"))
    column = next(c for c in profile["columns"] if c["name"] == "unnamed_2")
    assert column["flags"] == ["unnamed"] and profile["load"]["unnamed_columns"] == ["unnamed_2"]
    issue = next(i for i in profile["issues"] if i["code"] == "unnamed_column")
    assert issue["column"] == "unnamed_2" and "keep or drop" in issue["message"]
    assert issue["message"] in summarize(profile)
    assert not [i for i in profile["issues"] if i["code"] == "empty_column_removed"]


def test_an_unnamed_row_number_column_is_still_seen_as_an_id():
    rows = "".join(f"{i},{i % 4}\n" for i in range(30))
    profile = build_profile(*load_csv(f",a\n{rows}".encode(), "t.csv"))
    assert profile["columns"][0]["name"] == "unnamed_1" and profile["columns"][0]["final_kind"] == "id"
    assert "unnamed" in profile["columns"][0]["flags"]


def test_ignored_blank_extra_values_are_reported_in_the_facts():
    profile = build_profile(*load_csv(b"a,b\n1,x,\n2,y,\n3,z\n", "t.csv"))
    assert profile["load"]["rows_with_blank_extra_values"] == 2
    issue = next(i for i in profile["issues"] if i["code"] == "blank_extra_values")
    assert issue["severity"] == "info" and issue["message"].startswith("2 rows end with extra empty values")
    assert issue["message"] in summarize(profile)
