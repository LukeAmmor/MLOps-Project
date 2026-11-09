"""Step actions: the catalog tools a person chooses at a DECIDE stage when the choice is not
a single transform or model (pipeline/flow.py lists which tools each step offers).

    choose_target          ingest      the target, its task type, column retypings, a sensitive attribute
    cleaning_plan          cleaning    row operations (before the split) and fitted transforms (in the model)
    train_and_evaluate     train       fit the model and its Dummy baseline on the training rows, score both
    approve_registration   gate        the gate passed and the person approves registering the model
    register_candidate     registry    store the model in the registry as a candidate
    deploy_canary          release     build done: one pod of the model, beside its family or on a new endpoint, then the checks
    promote_model          promote     every canary check passed and the person promotes the model
    reject_promotion       promote     the person refuses: the canary is removed, the stable pods keep serving
    stop_run               every step but promote  end the run here, with a reason

The split, the models and the row operations and transforms inside cleaning_plan are the
tools of row_ops.py, models.py and transforms.py. Checks against the data (the target
exists, the plan fits the columns, ...) are in pipeline/flow.py, which has the step's facts.
"""
from typing import Literal

from pydantic import Field

from pipeline.catalog import Params, Tool, register
from pipeline.profiling import RETYPE_KINDS


class NoParams(Params):
    pass


class ChooseTargetParams(Params):
    target: str = Field(min_length=1, description="the column to predict")
    task_type: Literal["binary", "multiclass", "regression"] | None = Field(
        default=None, description="leave empty for the detected task type; else the detected one or an alternative")
    kinds: dict[str, Literal[RETYPE_KINDS]] = Field(
        default_factory=dict, description="columns to retype, {column: kind}; e.g. an ID that is really a number")
    sensitive: str | None = Field(default=None, description="a column whose groups get separate metrics "
                                                            "(fairness), e.g. sex; optional")
    drop: list[str] = Field(default_factory=list, description="columns to leave out of the model (e.g. constant, "
                                                              "suspected leakage); the cleaning plan drops them")


class PlanItem(Params):
    tool: str = Field(min_length=1, description="a catalog tool name")
    params: dict = Field(default_factory=dict, description="that tool's parameters")


class CleaningPlanParams(Params):
    row_operations: list[PlanItem] = Field(
        default_factory=list, description="drop_duplicates, drop_missing_target: run on all rows before the split")
    transforms: list[PlanItem] = Field(
        default_factory=list, description="impute, clip_outliers, encode, scale, drop_columns: learned from the "
                                          "training rows inside the model")


class StopParams(Params):
    reason: str = Field(min_length=3, max_length=500, description="why the run stops here")


class RejectParams(Params):
    reason: str = Field(min_length=3, max_length=500, description="why the model is not promoted")


register(Tool(
    "choose_target", "action",
    "Confirm the dataset: the target column (what the model predicts), its task type (the detected one, or one "
    "of the alternatives the profile lists), columns to retype when the inferred kind is wrong (an ID column is "
    "left out of the model unless it is retyped), columns to leave out of the model (dropped by the "
    "cleaning plan), and optionally a sensitive attribute whose groups get separate metrics.",
    ChooseTargetParams))
register(Tool(
    "cleaning_plan", "action",
    "The cleaning plan: row operations applied to all rows before the split (drop_duplicates, "
    "drop_missing_target), and the fitted transforms placed inside the model, learned from the training rows "
    "only (impute, clip_outliers, encode, scale, drop_columns). Every text-like column must be encoded or "
    "dropped; ID columns are dropped automatically.",
    CleaningPlanParams))
register(Tool(
    "train_and_evaluate", "action",
    "Train the chosen model with the cleaning plan's transforms on the training rows, train the Dummy baseline "
    "the same way, and score both on the test rows (and per group of the sensitive attribute, if one was chosen). "
    "The model is logged to MLflow.",
    NoParams))
register(Tool(
    "approve_registration", "action",
    "The quality gate passed: approve registering this model as a candidate. Offered only when every gate rule "
    "passed; the gate is a hard floor.",
    NoParams))
register(Tool(
    "register_candidate", "action",
    "Store the model file (checked against the hash training recorded, and against the list of types a model "
    "file may contain) and its metadata in the registry, as a candidate for release.",
    NoParams))
register(Tool(
    "deploy_canary", "action",
    "Deploy the candidate on Kubernetes: one pod beside the stable pods of its family, or alone on a new endpoint for "
    "a new family, then the checks (ready, health, smoke predictions, traffic). If any check fails the pod is rolled "
    "back automatically and recorded; if all pass, the next step asks a person whether to promote it.",
    NoParams))
register(Tool(
    "promote_model", "action",
    "Promote the model: the stable pods of its endpoint roll to it, are checked again, and the canary is retired. "
    "The approval and its family's production pointer are recorded in the registry.",
    NoParams))
register(Tool(
    "reject_promotion", "action",
    "Refuse the promotion: the canary is removed, whatever the endpoint served before keeps serving, the reason is "
    "recorded.",
    RejectParams))
register(Tool(
    "stop_run", "action",
    "Stop the run at this step, for the reason given. Nothing after this step runs; everything recorded so far "
    "is kept.",
    StopParams))
