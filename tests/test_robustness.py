"""Block O: messy CSV files through the whole graph, from the upload to the gate.

Each file is a small synthetic table with one kind of mess (the owner's list, 2026-11-10). It
goes through the real steps in process (tests/test_flow.py InProcess: real graph, real watcher,
storage in memory, no agent, so every step shows the full catalog unranked) with the decisions a
careful person would take from the step's facts (careful_plan below). Each one must either reach
the gate with a trained model, or be refused where it is refused, with a message that says why
and what to do. No file may crash a step."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from host.watcher import Watcher
from pipeline import tasks
from tests.test_flow import InProcess, decide_as, drain, mlflow_client, request  # noqa: F401 - mlflow_client is a fixture

RUN = "agentic-20261110T150000Z-0b0b0b"
N = 240


def base(n: int = N, seed: int = 0) -> pd.DataFrame:
    """A clean small table: a binary target that the features explain, so the gate can pass."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    income = rng.normal(3000, 700, n).round(2)
    city = rng.choice(["Rabat", "Fes", "Tanger"], n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    churn = (plan == "basic") & (age < 50) | (rng.random(n) < 0.1)
    return pd.DataFrame({"age": age.astype(str), "income": [f"{v:.2f}" for v in income], "city": city,
                         "plan": plan, "churn": np.where(churn, "yes", "no")})


def csv_bytes(frame: pd.DataFrame, sep: str = ",", encoding: str = "utf-8") -> bytes:
    return frame.to_csv(index=False, sep=sep).encode(encoding)


# --- the messy files ---------------------------------------------------------------------------------

def semicolon():
    return csv_bytes(base(), sep=";")


def latin1():
    frame = base()
    frame["city"] = frame["city"].map({"Rabat": "Salé", "Fes": "Fès", "Tanger": "Tétouan"})
    return csv_bytes(frame.rename(columns={"city": "région"}), encoding="latin-1")


def decimal_commas():
    frame = base()
    frame["income"] = frame["income"].str.replace(".", ",", regex=False)
    return csv_bytes(frame, sep=";")


def trailing_commas():
    lines = csv_bytes(base()).decode().splitlines()
    return ("\n".join(line + "," for line in lines) + "\n").encode()


def mixed_types():
    frame = base()
    frame.loc[::40, "income"] = "unknown"      # 6 of 240 values (2.5%): still a numeric column
    frame.loc[5::40, "age"] = "about 40"
    return csv_bytes(frame)


def constant_and_id():
    frame = base()
    frame.insert(0, "customer_id", [f"C{i:05d}" for i in range(len(frame))])
    frame["source"] = "web"
    return csv_bytes(frame)


def duplicate_rows():
    frame = base()
    return csv_bytes(pd.concat([frame, frame.iloc[:20]], ignore_index=True))


def text_in_numeric_target():
    frame = base().drop(columns="churn")
    rng = np.random.default_rng(1)
    spend = (frame["income"].astype(float) * 0.1 + rng.normal(0, 20, len(frame))).round(2).astype(str)
    spend[::60] = "unknown"                    # 4 of 240: a regression target with text in it
    return csv_bytes(frame.assign(spend=spend))


def all_missing_column():
    return csv_bytes(base().assign(notes=""))


def single_class_target():
    return csv_bytes(base().assign(churn="no"))


def one_column():
    return b"value\n1\n2\n3\n"


def excel_file():
    return b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 600


# --- what a careful person decides from the facts ---------------------------------------------------

def careful_plan(facts: dict) -> dict:
    """The cleaning plan read off the cleaning step's facts: drop duplicates and rows without a
    usable target when there are any; leave out text, dates and constant columns (IDs are left out
    automatically); impute what is missing (median for numbers, the most frequent value otherwise);
    one-hot encode the labels."""
    target, issues = facts["target"]["column"], {i["code"] for i in facts["issues"]}
    rows = ([{"tool": "drop_duplicates"}] if facts["duplicate_rows"] else []) + (
        [{"tool": "drop_missing_target", "params": {"target": target}}]
        if facts["target"]["missing"] or "target_not_numbers" in issues else [])
    columns = [c for c in facts["columns"] if c["kind"] != "id"]
    drop = [c["name"] for c in columns if c["kind"] in ("text", "datetime", "constant")]
    kept = [c for c in columns if c["name"] not in drop]
    gaps = [c for c in kept if c["missing"] or "mixed_types" in c["flags"]]
    numbers = [c["name"] for c in gaps if c["kind"] == "numeric"]
    labels = [c["name"] for c in kept if c["kind"] in ("categorical", "boolean")]
    labels_with_gaps = [c["name"] for c in gaps if c["kind"] in ("categorical", "boolean")]
    transforms = ([{"tool": "drop_columns", "params": {"columns": drop}}] if drop else []) + (
        [{"tool": "impute", "params": {"columns": numbers, "strategy": "median"}}] if numbers else []) + (
        [{"tool": "impute", "params": {"columns": labels_with_gaps, "strategy": "most_frequent"}}]
        if labels_with_gaps else []) + (
        [{"tool": "encode", "params": {"columns": labels, "method": "onehot"}}] if labels else [])
    return {"row_operations": rows, "transforms": transforms}


def drive(setup, data: bytes, target: str, plan=careful_plan) -> dict:
    """The file from the upload to the gate's pause, or to where it is refused."""
    runner, runs, tmp_path = setup
    run = request(runs, tmp_path, RUN, data)
    watcher = Watcher(runner, runs, log=lambda *_: None)
    watcher.resync()
    drain(watcher)
    if run.read("failed.json"):
        return {"refused_at": "reading", "message": run.read("failed.json")["error"],
                "file_refused": run.read("failed.json")["file_refused"]}
    ingest = run.read("view.json")["pending"]["payload"]["facts"]
    stored = runner.s3.get_object(Bucket=tasks.PROFILE_BUCKET, Key=tasks.profile_key(RUN))["Body"].read()
    out = {"ingest": ingest, "load": json.loads(stored)["load"]}     # how the file was read
    task = "regression" if target == "spend" else None
    for step, option, params in (("ingest", "choose_target", {"target": target} | ({"task_type": task} if task else {})),
                                 ("cleaning", "cleaning_plan", None), ("split", "split", {"test_size": 0.25}),
                                 ("model", "random_forest_regressor" if task else "random_forest", {}),
                                 ("train", "train_and_evaluate", {})):
        view = run.read("view.json")
        assert view["status"] == "waiting_decision" and view["step"] == step, (step, view, run.read("failed.json"))
        if step == "cleaning":
            out["cleaning"] = view["pending"]["payload"]["facts"]
            params = plan(out["cleaning"])
        answer = decide_as(run, runner, option, params)
        if answer["status"] != "valid":
            return out | {"refused_at": step, "message": "; ".join(answer["errors"])}
        drain(watcher)
        assert not run.read("failed.json"), (step, run.read("failed.json"))
    view = run.read("view.json")
    assert view["status"] == "waiting_decision" and view["step"] == "gate"
    results = {r["step"]: r["result"]["summary"] for r in view["audit"]}
    return out | {"refused_at": None, "results": results, "gate": view["pending"]["payload"]["facts"]}


@pytest.fixture
def setup(tmp_path, mlflow_client):  # noqa: F811 - the fixture imported above
    return InProcess(tmp_path, mlflow_client), tmp_path / "runs", tmp_path


def reached_the_gate(out: dict) -> dict:
    assert out["refused_at"] is None, out.get("message")
    assert out["results"]["train"]["metrics"]["roc_auc" if "roc_auc" in out["results"]["train"]["metrics"] else "r2"] \
        is not None
    return out


# --- files that go through ---------------------------------------------------------------------------

def test_a_semicolon_file_goes_through(setup):
    out = reached_the_gate(drive(setup, semicolon(), "churn"))
    assert out["load"]["separator"] == ";" and out["ingest"]["dataset"]["rows"] == N


def test_a_latin1_file_goes_through_with_its_accents(setup):
    out = reached_the_gate(drive(setup, latin1(), "churn"))
    assert out["load"]["encoding"] == "latin-1"
    assert "région" in [c["name"] for c in out["ingest"]["columns"]]
    assert out["gate"]["passed"] is True


def test_decimal_commas_become_numbers(setup):
    out = reached_the_gate(drive(setup, decimal_commas(), "churn"))
    assert out["load"]["decimal_comma_columns"] == ["income"]
    assert {c["name"]: c["kind"] for c in out["ingest"]["columns"]}["income"] == "numeric"


def test_a_trailing_comma_on_every_line_goes_through(setup):
    out = reached_the_gate(drive(setup, trailing_commas(), "churn"))
    assert "empty unnamed column 6 removed, likely trailing delimiter" in [i["message"] for i in out["ingest"]["issues"]]


def test_a_column_of_mixed_types_is_flagged_and_imputed(setup):
    out = reached_the_gate(drive(setup, mixed_types(), "churn"))
    flags = {c["name"]: c["flags"] for c in out["cleaning"]["columns"]}
    assert "mixed_types" in flags["income"] and "mixed_types" in flags["age"]


def test_constant_and_id_columns_are_left_out(setup):
    out = reached_the_gate(drive(setup, constant_and_id(), "churn"))
    assert out["cleaning"]["id_columns_dropped_automatically"] == ["customer_id"]
    assert {c["name"]: c["kind"] for c in out["cleaning"]["columns"]}["source"] == "constant"
    assert out["results"]["cleaning"]["features"] == 4            # age, income, city, plan


def test_duplicate_rows_are_removed_and_counted(setup):
    out = reached_the_gate(drive(setup, duplicate_rows(), "churn"))
    assert out["cleaning"]["duplicate_rows"] == 20
    assert out["results"]["cleaning"]["row_operations"][0]["removed_by_reason"] == {"duplicate": 20}


def test_text_in_a_numeric_target_is_counted_and_those_rows_removed(setup):
    out = reached_the_gate(drive(setup, text_in_numeric_target(), "spend"))
    assert "target_not_numbers" in {i["code"] for i in out["cleaning"]["issues"]}
    removed = out["results"]["cleaning"]["row_operations"][0]["removed_by_reason"]
    assert sum(removed.values()) == 4 and out["gate"]["facts"]["task_type"] == "regression"


def test_an_all_missing_column_is_a_constant_and_left_out(setup):
    out = reached_the_gate(drive(setup, all_missing_column(), "churn"))
    column = {c["name"]: c for c in out["cleaning"]["columns"]}["notes"]
    assert column["kind"] == "constant" and column["missing"] == N


# --- files that are refused, and what the person reads -------------------------------------------------

def test_an_all_missing_column_kept_in_the_plan_is_refused_with_the_reason(setup):
    def keeps_notes(facts):
        plan = careful_plan(facts)
        plan["transforms"] = [t for t in plan["transforms"] if t["tool"] != "drop_columns"]
        return plan
    out = drive(setup, all_missing_column(), "churn", plan=keeps_notes)
    assert out["refused_at"] == "cleaning" and "notes" in out["message"]


def test_a_single_class_target_is_refused_at_the_ingest_step(setup):
    out = drive(setup, single_class_target(), "churn")
    assert out["refused_at"] == "ingest"
    assert out["message"] == "target churn: fewer than 2 distinct values: nothing to predict"


@pytest.mark.parametrize("data, says", [(one_column(), "one column"), (excel_file(), "export")])
def test_a_file_that_cannot_be_read_is_refused_before_the_run(setup, data, says):
    out = drive(setup, data, "churn")
    assert out["refused_at"] == "reading" and out["file_refused"] is True
    assert says in out["message"].lower()


def test_every_messy_file_is_read_as_its_own_table():
    # The files above are what they claim to be: one mess each, readable by pandas as written.
    for make, sep, encoding in ((semicolon, ";", "utf-8"), (latin1, ",", "latin-1"), (decimal_commas, ";", "utf-8")):
        frame = pd.read_csv(io.BytesIO(make()), sep=sep, encoding=encoding, dtype=str)
        assert len(frame) == N and frame.shape[1] == 5
