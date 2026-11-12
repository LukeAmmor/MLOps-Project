"""The nine steps of a run, as pipeline/flow.py runs them. Each step says, deterministically:

    facts(state, ctx)                    PROFILE: the facts the person (and, from Block L, the agent) sees
    options(state)                       RECOMMEND: the catalog tools this step offers (stop_run is added
                                         to every step by flow.py)
    check(state, option, params, ctx)    the decision against the data: [] or the problems found
    execute(state, option, params, ctx)  EXECUTE: run the chosen tool

    step       identity  reads                                   writes
    ingest     data      raw-data/datasets/<sha256>/<name>       processed-data/profiles/<run>/...
    cleaning   data      raw file, the target profile            processed-data/runs/<run>/clean.parquet
    split      data      clean.parquet                           processed-data/runs/<run>/{train,test}.parquet
    model      training  the target profile                      -
    train      training  train.parquet, test.parquet             MLflow (experiment agentic-pipeline)
    gate       qa        clean, train, test.parquet; the family's  reports/qa/<run>/{gate.json, target_drift.html}
                         production model and its training rows
                         (models/, processed-data/)
    registry   registry  MLflow (the model file, smoke sample)   models/candidates/<run>/{model.skops, smoke.json,
                                                                 metadata.json, gate_decision.json}
    release    release   the candidate in models/ (the serving   the cluster (canary), reports/deployments/<id>/
                         image comes from the host)
    promote    release   the candidate in models/                the cluster, reports/deployments/<id>/; then the
                                                                 registry identity writes approval.json, production.json

The run's state (checkpoint) keeps only references (bucket, key, sha256), the decisions and
small facts; the data and the model live in RustFS and MLflow. A step may run twice after a
crash (flow.py resumes the node that was interrupted), so each write accepts what an earlier
attempt of the same run already stored.
"""
import io
import json

import pandas as pd

from pipeline import catalog
from pipeline.catalog.metrics import confusion, evaluate, group_metrics
from pipeline.catalog.models import BASELINE, build_pipeline, features_of, prepare_target
from pipeline.catalog.row_ops import apply as apply_row_operation
from pipeline.catalog.row_ops import split as split_rows
from pipeline.catalog.transforms import plan_columns, read_as_numbers
from pipeline.gate import PRIMARY, evaluate as evaluate_gate, gate_facts, load_gate, robustness_settings
from pipeline.profiling import MAX_CATEGORIES, ProfileError, build_profile, summarize
from pipeline.smoke import build as build_smoke
from tools.storage import AlreadyExistsError, get_json, get_verified, put_new, sha256_bytes

DATA_BUCKET = "processed-data"
REPORTS_BUCKET = "reports"
TRAIN_EXPERIMENT = "agentic-pipeline"
MODEL_ARTIFACT = "model/model.skops"
SCHEMA_ARTIFACT = "model/schema.json"
SMOKE_ARTIFACT = "model/smoke.json"
# Block K's gate: the main rule of the plan with no margin (the declarative gate with its
# margin and the other rules, configs/, comes in Block L).
FACT_ISSUES = 12        # issues kept in a step's facts (the stored profile has them all)
FACT_COLUMNS = 60       # columns listed in a step's facts


# --- storage helpers -----------------------------------------------------------------------------

def is_test(state: dict) -> bool:
    """A test run (scripted tests, live checks): its trigger says so. Analysis leaves these
    out by default (tools/audit.py load)."""
    return bool((state.get("trigger") or {}).get("is_test"))


def ref_of(stored: dict) -> dict:
    return {k: stored.get(k) for k in ("bucket", "key", "sha256", "version_id")}


def store_once(s3, bucket: str, key: str, data: bytes, metadata: dict, content_type: str, readable: bool = True):
    """Write once. If an earlier attempt of the same step already wrote the key (the node was
    interrupted after the write), keep that object: read it back when the identity may read
    it, else reference it with the hash of what this attempt would have written."""
    try:
        return ref_of(put_new(s3, bucket, key, data, metadata, content_type))
    except AlreadyExistsError:
        if not readable:
            return {"bucket": bucket, "key": key, "sha256": sha256_bytes(data), "version_id": None}
        _, info = get_verified(s3, bucket, key)
        return {"bucket": bucket, "key": key, "sha256": info["sha256"], "version_id": info["version_id"]}


def store_frame(s3, run_id: str, name: str, frame: pd.DataFrame) -> dict:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    ref = store_once(s3, DATA_BUCKET, f"runs/{run_id}/{name}.parquet", buffer.getvalue(), {"run-id": run_id},
                     "application/vnd.apache.parquet")
    return ref | {"rows": int(len(frame)), "columns": int(frame.shape[1])}


def load_frame(s3, ref: dict) -> pd.DataFrame:
    data, info = get_verified(s3, ref["bucket"], ref["key"], ref.get("version_id"))
    if info["sha256"] != ref["sha256"]:
        raise ValueError(f"s3://{ref['bucket']}/{ref['key']}: sha256 {info['sha256']} != {ref['sha256']} in the run")
    return pd.read_parquet(io.BytesIO(data))


def load_json(s3, ref: dict) -> dict:
    document, info = get_json(s3, ref["bucket"], ref["key"], ref.get("version_id"))
    if info["sha256"] != ref["sha256"]:
        raise ValueError(f"s3://{ref['bucket']}/{ref['key']}: sha256 {info['sha256']} != {ref['sha256']} in the run")
    return document


def _issues(profile: dict) -> list[dict]:
    return profile["issues"][:FACT_ISSUES]


def _lines(*lines) -> str:
    return "\n".join(line for line in lines if line)


class Step:
    name = identity = ""
    can_stop = True   # stop_run is offered (flow.py)

    def facts(self, state, ctx) -> tuple[dict, str, dict | None]:
        """(facts, summary text, stored profile ref or None)"""
        raise NotImplementedError

    def options(self, state) -> list[str]:
        raise NotImplementedError

    def tools(self, state) -> list[str]:
        """Catalog tools used inside this step's options (shown with them), if any."""
        return []

    def check(self, state, option, params, ctx) -> list[str]:
        return []

    def execute(self, state, option, params, ctx) -> tuple[dict, list[dict], dict]:
        """(result summary, artifacts written, state updates)"""
        raise NotImplementedError


# --- 1. ingest: what is this dataset, and what should be predicted ----------------------------

class Ingest(Step):
    name, identity = "ingest", "data"

    def facts(self, state, ctx):
        from pipeline.ingest import load_raw
        from pipeline.tasks import store_profile

        s3 = ctx.s3()
        frame, info = load_raw(s3, state["dataset"])
        profile = build_profile(frame, info)
        ref = store_profile(s3, state["run_id"], profile)
        data = profile["dataset"]
        facts = {
            "dataset": {k: data[k] for k in ("name", "sha256", "rows", "columns", "duplicate_rows", "missing_share",
                                             "kinds")},
            "target_candidates": profile["target_candidates"],
            "issues": _issues(profile),
            "columns": [{"name": c["name"], "kind": c["final_kind"], "missing_rate": c["missing_rate"],
                         "unique": c["unique"], "flags": c["flags"]} for c in profile["columns"][:FACT_COLUMNS]],
            "columns_not_listed": max(0, len(profile["columns"]) - FACT_COLUMNS),
        }
        return facts, summarize(profile), ref

    def options(self, state):
        return ["choose_target"]

    def _profile(self, state, params, ctx):
        from pipeline.ingest import load_raw

        frame, info = load_raw(ctx.s3(), state["dataset"])
        choices = {"target": params.target, "kinds": dict(params.kinds), "task_type": params.task_type}
        return choices, build_profile(frame, info, **choices)

    def check(self, state, option, params, ctx):
        try:
            _, profile = self._profile(state, params, ctx)
        except ProfileError as e:
            return [str(e)]
        problems, target = [], profile["target"]
        columns = catalog.columns_of(profile)
        if target["task_type"] == "unusable":
            problems.append(f"target {params.target}: {target['rule']}")
        if columns[params.target]["final_kind"] in ("id", "datetime"):
            problems.append(f"target {params.target} is a {columns[params.target]['final_kind']} column "
                            "(retype it if it really is the target)")
        if params.sensitive is not None:
            if params.sensitive not in columns:
                problems.append(f"unknown sensitive attribute {params.sensitive!r}")
            elif params.sensitive == params.target:
                problems.append("the sensitive attribute cannot be the target")
            elif columns[params.sensitive]["unique"] > MAX_CATEGORIES:
                problems.append(f"sensitive attribute {params.sensitive}: {columns[params.sensitive]['unique']} "
                                f"distinct values, too many groups (at most {MAX_CATEGORIES})")
        unknown = [c for c in params.drop if c not in columns]
        if unknown:
            problems.append(f"drop: no column named {unknown}")
        if params.target in params.drop:
            problems.append("drop: the target cannot be left out")
        if len(set(params.drop)) != len(params.drop):
            problems.append("drop: a column is listed twice")
        return problems

    def execute(self, state, option, params, ctx):
        from pipeline.tasks import store_profile

        choices, profile = self._profile(state, params, ctx)
        ref = store_profile(ctx.s3(), state["run_id"], profile, choices)
        target = profile["target"]
        summary = {"target": target["column"], "task_type": target["task_type"],
                   "inferred_task_type": target["inferred_task_type"], "retyped": profile["dataset"]["retyped"],
                   "sensitive": params.sensitive, "dropped": list(params.drop)}
        updates = {"choices": choices | {"sensitive": params.sensitive, "drop": list(params.drop)},
                   "profile_ref": ref, "target": target["column"], "task_type": target["task_type"],
                   "sensitive": params.sensitive, "dropped": list(params.drop)}
        return summary, [ref | {"kind": "target_profile"}], updates


# --- 2. cleaning plan -------------------------------------------------------------------------

ROW_TOOLS = ("drop_duplicates", "drop_missing_target")
TRANSFORM_TOOLS = ("impute", "clip_outliers", "encode", "scale", "drop_columns")


def full_plan(state: dict, transforms: list) -> list[dict]:
    """The fitted transforms with the columns left out at ingest dropped first: what the
    model is built from (Train, Model and the gate read state["plan"], which is this)."""
    plan = [item if isinstance(item, dict) else item.model_dump() for item in transforms]
    dropped = state.get("dropped") or []
    return ([{"tool": "drop_columns", "params": {"columns": list(dropped)}}] if dropped else []) + plan


# What the catalog's impute accepts for each kind (pipeline/catalog/transforms.py): mean and median
# need numbers; an encoded column (its values are labels) takes most_frequent or constant only.
IMPUTE_BY_KIND = {"numeric": ["mean", "median", "most_frequent", "constant"],
                  "categorical": ["most_frequent", "constant"], "boolean": ["most_frequent", "constant"],
                  "text": ["most_frequent", "constant"]}


def missing_by_kind(features: list[dict], left_out: set) -> dict:
    """{kind: [{"name", "missing", "missing_rate"}]} for the columns the model would read that
    have missing values (Block L review: a fact, so the agent does not mix kinds in one impute)."""
    out: dict[str, list] = {}
    for c in features:
        if c["missing"] and c["final_kind"] in IMPUTE_BY_KIND and c["name"] not in left_out:
            out.setdefault(c["final_kind"], []).append(
                {"name": c["name"], "missing": c["missing"], "missing_rate": c["missing_rate"]})
    return out


def booleans_of(features: list[dict], left_out: set) -> dict:
    """The boolean columns the model would read, split by how a plan may keep them: read_as_1_0
    ({name: {value: 1 or 0}}, kept as 1/0 when not encoded, no encode step needed) and must_encode
    (two values that are not a yes/no pair, e.g. a column retyped to boolean)."""
    out = {"read_as_1_0": {}, "must_encode": {}}
    for c in features:
        if c["final_kind"] != "boolean" or c["name"] in left_out:
            continue
        numbers = catalog.boolean_numbers(c)
        if numbers is None:
            out["must_encode"][c["name"]] = [str(v["value"]) for v in c.get("top_values") or []]
        else:
            out["read_as_1_0"][c["name"]] = numbers
    return out


def _boolean_lines(booleans: dict) -> list[str]:
    lines = []
    if booleans["read_as_1_0"]:
        words = "; ".join(f"{name} ({', '.join(f'{v} -> {n}' for v, n in numbers.items())})"
                          for name, numbers in booleans["read_as_1_0"].items())
        lines.append(f"Boolean columns read by the model as 1/0 when not encoded (no encode step needed; encoding "
                     f"them is allowed too): {words}.")
    if booleans["must_encode"]:
        words = "; ".join(f"{name} ({'/'.join(values)})" for name, values in booleans["must_encode"].items())
        lines.append(f"Boolean columns whose two values are not a yes/no pair, so they must be encoded or dropped: "
                     f"{words}.")
    return lines


def _missing_lines(by_kind: dict) -> list[str]:
    if not by_kind:
        return ["Columns with missing values that the model reads: none (no impute needed)."]
    lines = ["Columns with missing values that the model reads, by kind, and the impute strategies allowed:"]
    for kind, columns in by_kind.items():
        names = ", ".join(f"{c['name']} ({c['missing_rate']:.1%} missing)" for c in columns)
        lines.append(f"- {kind}: {names}; impute strategy {' or '.join(IMPUTE_BY_KIND[kind])}")
    if "boolean" in by_kind:
        lines.append('A boolean column imputed with constant takes one of its own values as text (e.g. "0").')
    lines.append("A numeric column that is encoded (a code) takes most_frequent or constant only; columns of "
                 "different kinds that need different strategies go in separate impute items.")
    return lines


class Cleaning(Step):
    name, identity = "cleaning", "data"

    def facts(self, state, ctx):
        profile = load_json(ctx.s3(), state["profile_ref"])
        target = profile["target"]
        features = [c for c in profile["columns"] if c["name"] != target["column"]]
        facts = {
            "target": {k: target.get(k) for k in ("column", "task_type", "missing", "class_counts", "distribution",
                                                  "leakage")},
            "duplicate_rows": profile["dataset"]["duplicate_rows"],
            "issues": _issues(profile),
            "columns": [{"name": c["name"], "kind": c["final_kind"], "missing": c["missing"], "flags": c["flags"],
                         "code": catalog.is_code_column(c)} for c in features[:FACT_COLUMNS]],
            "id_columns_dropped_automatically": [c["name"] for c in features if c["final_kind"] == "id"],
            "dropped_at_ingest": list(state.get("dropped") or []),
        }
        facts["missing_by_kind"] = missing_by_kind(features, set(facts["dropped_at_ingest"]))
        facts["impute_strategies_by_kind"] = {k: IMPUTE_BY_KIND[k] for k in facts["missing_by_kind"]}
        facts["booleans"] = booleans_of(features, set(facts["dropped_at_ingest"]))
        # Live, 2026-11-12: every cleaning option of a breast cancer run encoded the target (all refused).
        facts["target_never_transformed"] = (f"The target {target['column']} is never transformed: it is what the "
                                             "model predicts, not a feature, so no cleaning tool (impute, clip_outliers, "
                                             "encode, scale, drop_columns) may list it; the catalog refuses a plan "
                                             "that does.")
        summary = summarize(profile) + "\n" + facts["target_never_transformed"]
        if facts["dropped_at_ingest"]:
            summary += f"\nLeft out of the model at ingest (the plan drops them first): {facts['dropped_at_ingest']}"
        summary += "\n" + "\n".join(_missing_lines(facts["missing_by_kind"]) + _boolean_lines(facts["booleans"]))
        return facts, summary, state["profile_ref"]

    def options(self, state):
        return ["cleaning_plan"]

    def tools(self, state):
        return [*ROW_TOOLS, *TRANSFORM_TOOLS]

    def check(self, state, option, params, ctx):
        profile = load_json(ctx.s3(), state["profile_ref"])
        problems, seen = [], set()
        for item in params.row_operations:
            if item.tool not in ROW_TOOLS:
                problems.append(f"{item.tool!r} is not a row operation ({', '.join(ROW_TOOLS)})")
                continue
            if item.tool in seen:
                problems.append(f"{item.tool} is listed twice")
            seen.add(item.tool)
            try:
                p = catalog.validate(item.tool, item.params)
            except catalog.CatalogError as e:
                problems.append(str(e))
                continue
            if item.tool == "drop_missing_target" and p.target != state["target"]:
                problems.append(f"drop_missing_target: the target is {state['target']}, not {p.target}")
        if profile["target"]["missing"] and "drop_missing_target" not in seen:
            problems.append(f"the target has {profile['target']['missing']} missing values: add drop_missing_target")
        elif profile["target"].get("not_numbers") and state["task_type"] == "regression" and \
                "drop_missing_target" not in seen:
            problems.append(f"the target has {profile['target']['not_numbers']} values that are not numbers: "
                            "add drop_missing_target")
        try:
            plan_columns(profile, full_plan(state, params.transforms))
        except catalog.CatalogError as e:
            problems.append(str(e))
        return problems

    def execute(self, state, option, params, ctx):
        from pipeline.ingest import load_raw

        s3 = ctx.s3()
        frame, _ = load_raw(s3, state["dataset"])
        reports = []
        for item in params.row_operations:
            frame, report = apply_row_operation(item.tool, item.params, frame, task_type=state["task_type"])
            reports.append(report)
        profile = load_json(s3, state["profile_ref"])
        transforms = full_plan(state, params.transforms)
        _, chains, ids = plan_columns(profile, transforms)
        clean = store_frame(s3, state["run_id"], "clean", frame)
        summary = {"rows_after": clean["rows"], "row_operations": reports, "features": len(chains),
                   "transforms": len(transforms), "id_columns_dropped": ids,
                   "booleans_read_as_1_0": read_as_numbers(profile, chains)}
        updates = {"clean": clean, "plan": transforms, "row_operations": [item.model_dump() for item in
                                                                           params.row_operations]}
        return summary, [clean | {"kind": "clean_data"}], updates


# --- 3. split ----------------------------------------------------------------------------------

def _class_counts(values: pd.Series) -> list[dict]:
    counts = values.astype(str).value_counts()
    return [{"value": str(v), "count": int(c)} for v, c in counts.items()][:20]


SPLIT_SHARES = tuple(round(0.1 + 0.05 * i, 2) for i in range(9))   # 0.1 ... 0.5, the catalog's range
SHARE_CLASSES = 5   # per-class test rows are listed up to this many classes


def split_counts(frame: pd.DataFrame, target: str, task_type: str) -> list[dict]:
    """For each test share of SPLIT_SHARES, the exact training and test rows the catalog's split
    would give (same seed, same stratification), and the test rows per class: numbers the agent
    may quote instead of computing them (Block L review)."""
    out = []
    labels = frame[[target]]
    for share in SPLIT_SHARES:
        try:
            train, test, _ = split_rows(labels, target=target, task_type=task_type, test_size=share)
        except catalog.CatalogError:
            continue
        entry = {"test_size": share, "train_rows": int(len(train)), "test_rows": int(len(test))}
        if task_type != "regression" and labels[target].nunique() <= SHARE_CLASSES:
            entry["test_class_counts"] = {c["value"]: c["count"] for c in _class_counts(test[target])}
        out.append(entry)
    return out


class Split(Step):
    name, identity = "split", "data"

    def facts(self, state, ctx):
        frame = load_frame(ctx.s3(), state["clean"])
        classification = state["task_type"] != "regression"
        facts = {"rows": int(len(frame)), "task_type": state["task_type"], "seed": 2026,
                 "stratified": classification,
                 "class_counts": _class_counts(frame[state["target"]]) if classification else None,
                 "rows_by_test_size": split_counts(frame, state["target"], state["task_type"])}
        shares = [f"- test_size {s['test_size']}: {s['train_rows']} training rows, {s['test_rows']} test rows"
                  + (" (test rows per class: " + ", ".join(f"{k} {v}" for k, v in s["test_class_counts"].items()) + ")"
                     if s.get("test_class_counts") else "")
                  for s in facts["rows_by_test_size"]]
        summary = _lines(f"{len(frame)} rows after cleaning; task {state['task_type']}.",
                         "The split is stratified on the target (class shares kept), seed 2026." if classification
                         else "The split is random (regression), seed 2026.",
                         "Classes: " + ", ".join(f"{c['value']} {c['count']}" for c in facts["class_counts"])
                         if classification else "",
                         "Rows for each test share (exact, computed with this seed):", *shares)
        return facts, summary, None

    def options(self, state):
        return ["split"]

    def check(self, state, option, params, ctx):
        facts = state["current"]["facts"]
        try:
            catalog.validate("split", params.model_dump(), profile={"dataset": {"rows": facts["rows"]}, "columns": []})
        except catalog.CatalogError as e:
            return [str(e)]
        if facts["class_counts"] and min(c["count"] for c in facts["class_counts"]) < 2:
            return ["a class has a single row, so a stratified split is impossible"]
        return []

    def execute(self, state, option, params, ctx):
        s3 = ctx.s3()
        frame = load_frame(s3, state["clean"])
        train, test, report = split_rows(frame, target=state["target"], task_type=state["task_type"],
                                         test_size=params.test_size)
        train_ref = store_frame(s3, state["run_id"], "train", train)
        test_ref = store_frame(s3, state["run_id"], "test", test)
        updates = {"train": train_ref, "test": test_ref, "split": report}
        return report, [train_ref | {"kind": "train_data"}, test_ref | {"kind": "test_data"}], updates


# --- 4. model choice ---------------------------------------------------------------------------

FIELDS_SHOWN = 8   # field names listed in a fact line before "and N more"


def _some_fields(names: list[str]) -> str:
    return ", ".join(names[:FIELDS_SHOWN]) + (f" and {len(names) - FIELDS_SHOWN} more" if len(names) > FIELDS_SHOWN else "")


def family_facts(profile: dict, state: dict, ctx, chains: dict) -> tuple[dict, list[str]]:
    """What the production model of this run's family accepts empty, and which models of the
    catalog would refuse one of those fields (then the candidate starts a new family instead of
    replacing it, tools/family.py). The family is the contract the model will have: target, task
    type, classes, and the fields with their kinds after the cleaning plan. The production pointers
    come from the host (ctx.host["families"], read by the registry identity: this identity cannot
    read the registry). Facts only; nothing is decided here. Empty when they were not looked up."""
    from pipeline.catalog.transforms import build_preprocessor
    from tools import family as families

    pointers = (ctx.host or {}).get("families")
    if pointers is None:
        return {}, []
    caster, _, _ = build_preprocessor(profile, state["plan"])
    features, task, classes = [*caster.numeric, *caster.categorical], state["task_type"], None
    if task != "regression":   # the classes the fitted model will have: labels as text (prepare_target), sorted
        train = load_frame(ctx.s3(), state["train"])
        classes = sorted(set(train[state["target"]].dropna().astype(str)))
    signature = families.identity({"target": state["target"], "task_type": task, "classes": classes,
                                   "features": features, "numeric": list(caster.numeric),
                                   "categorical": list(caster.categorical), "nullable": []})["signature"]
    match = next((p for p in pointers if p["identity"]["signature"] == signature), None)
    if match is None:
        return {"production_family": None}, [
            "No family in production has this target and these fields: no field has to accept empty values to "
            "stay in a family (the release step checks again against what each endpoint serves)."]
    kept = sorted(match["identity"]["accepts_empty"])
    filled = {name for name in features if any(t in ("impute", "encode") for t, _ in chains[name])}
    refused = {}
    for name in catalog.for_task(task, kind="model"):
        tool = catalog.get(name)
        if not tool.extra["baseline"]:
            refused[name] = sorted(set(kept) - (set(features) if tool.extra["handles_missing"] else filled))
    lines = [f"Family {match['family']} is in production with {match['run_id']} (same target, task, classes and "
             f"fields): it accepts empty values in {len(kept)} of the {len(features)} fields"
             + (f": {_some_fields(kept)}." if kept else ".")]
    if kept:
        lines.append("A model that refuses an empty value in any of these fields cannot replace it: it starts a new "
                     "family on its own endpoint.")
        keep = [name for name, lost in refused.items() if not lost]
        lines += ([f"Here {', '.join(keep)} accept all of them."] if keep else []) + [
            f"Here {name} would refuse {len(lost)} of them ({_some_fields(lost)}): a new family."
            for name, lost in refused.items() if lost]
    return {"production_family": match["family"], "production_model": match["run_id"],
            "production_accepts_empty": kept,
            "new_family_if_chosen": {name: len(lost) for name, lost in refused.items() if lost}}, lines


class Model(Step):
    name, identity = "model", "training"

    def facts(self, state, ctx):
        profile = load_json(ctx.s3(), state["profile_ref"])
        _, chains, ids = plan_columns(profile, state["plan"])
        columns = catalog.columns_of(profile)
        gaps = [c for c, chain in chains.items() if (columns[c]["missing"] or "mixed_types" in columns[c]["flags"])
                and not any(t in ("impute", "encode") for t, _ in chain)]
        target = profile["target"]
        family, family_lines = family_facts(profile, state, ctx, chains)
        facts = {"task_type": state["task_type"], "train_rows": state["train"]["rows"],
                 "test_rows": state["test"]["rows"], "features": len(chains),
                 "features_with_missing_values_left": gaps,
                 "minority_share": target.get("minority_share"), "imbalance_ratio": target.get("imbalance_ratio")} | family
        summary = _lines(
            f"Task {state['task_type']}: {state['train']['rows']} training rows, {state['test']['rows']} test rows, "
            f"{len(chains)} features after the cleaning plan.",
            f"Columns that still have missing values (only the tree models handle them): {gaps}" if gaps else
            "No missing values reach the model.",
            f"Smallest class {target['minority_share']:.1%} of rows (imbalance {target['imbalance_ratio']}:1): "
            "class_weight=balanced is available." if target.get("minority_share") is not None else "",
            *family_lines)
        return facts, summary, state["profile_ref"]

    def options(self, state):
        return [name for name in catalog.for_task(state["task_type"], kind="model")
                if not catalog.get(name).extra["baseline"]]

    def check(self, state, option, params, ctx):
        profile = load_json(ctx.s3(), state["profile_ref"])
        try:
            build_pipeline(profile, state["plan"], {"tool": option, "params": params.model_dump()})
        except catalog.CatalogError as e:
            return [str(e)]
        return []

    def execute(self, state, option, params, ctx):
        model = {"tool": option, "params": params.model_dump()}
        return {"model": option, "params": model["params"]}, [], {"model": model}


# --- 5. train and evaluate ---------------------------------------------------------------------

class Train(Step):
    name, identity = "train", "training"

    def facts(self, state, ctx):
        facts = {"model": state["model"], "transforms": len(state["plan"]), "train_rows": state["train"]["rows"],
                 "test_rows": state["test"]["rows"], "baseline": BASELINE[state["task_type"]],
                 "sensitive": state.get("sensitive"), "metrics": catalog.for_task(state["task_type"], kind="metric")}
        summary = _lines(
            f"Train {state['model']['tool']} {state['model']['params'] or ''} with {len(state['plan'])} fitted "
            f"transforms on {state['train']['rows']} rows; score on {state['test']['rows']} test rows.",
            f"Baseline: {BASELINE[state['task_type']]}, trained the same way. Metrics: {', '.join(facts['metrics'])}.",
            f"Per-group metrics for {state['sensitive']}." if state.get("sensitive") else "")
        return facts, summary, None

    def options(self, state):
        return ["train_and_evaluate"]

    def execute(self, state, option, params, ctx):
        from tools.model_file import dump_model, prediction_fingerprint

        s3 = ctx.s3()
        profile = load_json(s3, state["profile_ref"])
        train, test = load_frame(s3, state["train"]), load_frame(s3, state["test"])
        target, task = state["target"], state["task_type"]
        X_train, y_train = train.drop(columns=[target]), prepare_target(train[target], task)
        X_test, y_test = test.drop(columns=[target]), prepare_target(test[target], task)
        pipe = build_pipeline(profile, state["plan"], state["model"]).fit(X_train, y_train)
        baseline = build_pipeline(profile, state["plan"], {"tool": BASELINE[task], "params": {}}).fit(X_train, y_train)
        metrics, base = evaluate(pipe, X_test, y_test, task), evaluate(baseline, X_test, y_test, task)
        groups = group_metrics(pipe, X_test, y_test, task, test[state["sensitive"]]) if state.get("sensitive") else None
        schema = input_schema(pipe, profile, state, X_train)
        robustness = measure_robustness(pipe, profile, state, X_train, X_test, y_test, schema)
        model_bytes = dump_model(pipe)
        model_sha = sha256_bytes(model_bytes)
        sample = build_smoke(pipe, X_test, y_test, schema)
        smoke = json.dumps(sample, sort_keys=True, allow_nan=False)
        predictions_sha = prediction_fingerprint(sample["expected"])   # skops bytes differ per save; outputs do not
        evaluation = {"metrics": metrics, "baseline": base, "groups": groups, "test_rows": int(len(test)),
                      "train_rows": int(len(train)), "robustness": robustness}
        mlflow_run = _log_training(ctx.mlflow(), state, model_bytes, model_sha, schema, evaluation, smoke,
                                   predictions_sha)
        updates = {"training": {"metrics": metrics, "baseline": base, "groups": groups, "model_sha256": model_sha,
                                "prediction_sha256": predictions_sha, "robustness": robustness,
                                "schema": schema, "smoke_sha256": sha256_bytes(smoke.encode()),
                                "mlflow": {"experiment": TRAIN_EXPERIMENT, "run_id": mlflow_run,
                                           "artifact": MODEL_ARTIFACT}}}
        summary = {"metrics": metrics, "baseline": base, "model_sha256": model_sha,
                   "prediction_sha256": predictions_sha, "mlflow_run": mlflow_run,
                   "gap": groups["gap"] if groups else None,
                   "groups": groups["groups"] if groups else None,                  # for the interface's chart
                   "confusion": confusion(pipe, X_test, y_test, task),              # None for a regression
                   "robustness": robustness}
        return summary, [{"kind": "mlflow_run", "experiment": TRAIN_EXPERIMENT, "run_id": mlflow_run,
                          "sha256": model_sha}], updates


def measure_robustness(pipe, profile: dict, state: dict, X_train, X_test, y_test, schema: dict) -> dict:
    """The robustness scores the gate's rule reads (pipeline/robustness.py), with the gate file's
    settings: noise on the numeric features the model reads as numbers (not the codes it encodes),
    blanks in the fields it accepts empty."""
    from pipeline.robustness import measure

    _, chains, _ = plan_columns(profile, state["plan"])
    numeric = [c for c in pipe.named_steps["cast"].numeric if all(t != "encode" for t, _ in chains[c])]
    return measure(pipe, X_train, X_test, y_test, state["task_type"], numeric=numeric, nullable=schema["nullable"],
                   settings=robustness_settings(load_gate()))


def input_schema(pipe, profile: dict, state: dict, X_train: pd.DataFrame) -> dict:
    """What a request must carry, saved with the model; serving builds its request from it.
    nullable: the fields the model can fill, the same rule as build_pipeline (a model that handles
    missing values, or a column that is imputed or encoded). categories: the values seen in
    training, shown to a client (a value not seen is accepted: the encoders handle it)."""
    cast, task = pipe.named_steps["cast"], state["task_type"]
    _, chains, _ = plan_columns(profile, state["plan"])
    filled = catalog.get(state["model"]["tool"]).extra["handles_missing"]
    nullable = [name for name in features_of(pipe) if filled or any(t in ("impute", "encode") for t, _ in chains[name])]
    table, categories = cast.transform(X_train), {}
    for name in cast.categorical:
        seen = sorted(str(v) for v in table[name].dropna().unique())
        categories[name] = seen if len(seen) <= MAX_CATEGORIES else None
    return {"target": state["target"], "task_type": task, "features": features_of(pipe),
            "numeric": list(cast.numeric), "categorical": list(cast.categorical), "nullable": nullable,
            "categories": categories, "classes": [str(c) for c in pipe.classes_] if task != "regression" else None}


def _log_training(client, state, model_bytes, model_sha, schema, evaluation, smoke, predictions_sha) -> str:
    import tempfile
    from pathlib import Path

    experiment = client.get_experiment_by_name(TRAIN_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment {TRAIN_EXPERIMENT!r} is missing (created by mlflow-init)")
    tags = {"run_id": state["run_id"], "pipeline": "agentic", "is_test": str(is_test(state)).lower(),
            "task_type": state["task_type"],
            "target": state["target"], "model_sha256": model_sha, "prediction_sha256": predictions_sha,
            "dataset_sha256": state["dataset"]["sha256"],
            "train_sha256": state["train"]["sha256"], "test_sha256": state["test"]["sha256"]}
    run = client.create_run(experiment.experiment_id, run_name=state["run_id"], tags=tags).info.run_id
    client.log_param(run, "model", state["model"]["tool"])
    for name, value in state["model"]["params"].items():
        client.log_param(run, f"model.{name}", value)
    client.log_param(run, "transforms", len(state["plan"]))
    for prefix, scores in (("test", evaluation["metrics"]), ("baseline", evaluation["baseline"])):
        for name, value in scores.items():
            if isinstance(value, (int, float)):
                client.log_metric(run, f"{prefix}_{name}", value)
    robustness = evaluation["robustness"]
    for kind in ("noise", "missing"):
        if robustness.get(kind) and isinstance(robustness[kind]["score"], (int, float)):
            client.log_metric(run, f"robust_{kind}_{robustness['metric']}", robustness[kind]["score"])
    client.log_text(run, json.dumps(schema, indent=2), SCHEMA_ARTIFACT)
    client.log_text(run, smoke, SMOKE_ARTIFACT)
    client.log_text(run, json.dumps(evaluation, indent=2), "evaluation.json")
    client.log_text(run, json.dumps({"row_operations": state["row_operations"], "transforms": state["plan"],
                                     "model": state["model"]}, indent=2), "plan.json")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(MODEL_ARTIFACT).name
        path.write_bytes(model_bytes)
        client.log_artifact(run, str(path), str(Path(MODEL_ARTIFACT).parent))
    client.set_terminated(run)
    return run


# --- 6. quality gate ---------------------------------------------------------------------------

def _row_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """One hash per row over these columns, read as text (the same row in two tables, same hash)."""
    return pd.util.hash_pandas_object(frame[columns].astype(str), index=False)


def against_production(s3, state: dict, train: pd.DataFrame, test: pd.DataFrame, max_score: float):
    """(production, drift, drift_html) for the gate (Block P). The family's production model is
    the pointer (models/production/<family>.json) whose identity has this model's signature
    (tools/family.py); none: (None, None, None), a new family. production: that model scored on
    this run's test rows (every metric, the main one as "score"), and how many of these test rows
    were in its training rows (overlap_rows); "error" instead when it cannot score them. drift: the
    target in this run's training rows against its training rows (tools/evaluation.py, Evidently).
    The model file and its training rows are read with their recorded SHA-256 checked: a mismatch
    stops the step, it is not skipped."""
    from tools import family as families
    from tools.evaluation import target_drift_report
    from tools.registry import family_pointers, load_candidate

    task, target = state["task_type"], state["target"]
    signature = families.identity(state["training"]["schema"])["signature"]
    pointer = next((p for p in family_pointers(s3) if (p.get("identity") or {}).get("signature") == signature), None)
    if pointer is None:
        return None, None, None
    metadata, model = load_candidate(s3, pointer["run_id"])
    reference = load_frame(s3, metadata["train"])
    production = {"family": pointer["family"], "run_id": pointer["run_id"], "model_sha256": metadata["model"]["sha256"]}
    try:
        scores = evaluate(model, test.drop(columns=[target]), prepare_target(test[target], task), task)
        production |= {"metrics": {k: v for k, v in scores.items() if k != "notes"}, "score": scores.get(PRIMARY[task])}
    except (ValueError, catalog.CatalogError) as e:   # e.g. empty values it does not fill, a value it refuses
        production["error"] = " ".join(str(e).split())[:300]
    columns = [c for c in [*metadata["schema"]["features"], target] if c in test.columns and c in reference.columns]
    production["overlap_rows"] = int(_row_keys(test, columns).isin(set(_row_keys(reference, columns))).sum())
    if task == "regression":
        kind = "numerical"
        current, past = pd.to_numeric(train[target], errors="coerce"), pd.to_numeric(reference[target], errors="coerce")
    else:
        kind = "categorical"
        current, past = train[target].astype(str), reference[target].astype(str)
    summary, html = target_drift_report(current, past, kind=kind, name=target, threshold=max_score)
    drift = {"reference_run": pointer["run_id"], "method": summary["method"], "score": summary["score"],
             "current_rows": int(current.notna().sum()), "reference_rows": int(past.notna().sum())}
    drift |= {k: summary[k] for k in ("current_shares", "reference_shares", "current_mean", "reference_mean")
              if k in summary}
    return production, drift, html


def gate_result(state, ctx, gate: dict | None = None) -> dict:
    """The declarative gate (pipeline/gate.py, configs/quality_gate.yaml) on this run: facts
    measured from the cleaned, training and test tables, the training results, and the family's
    production model (against_production). The target drift report (Evidently HTML) is stored
    next to gate.json."""
    s3 = ctx.s3()
    gate = gate or load_gate()
    clean, train, test = (load_frame(s3, state[name]) for name in ("clean", "train", "test"))
    production, drift, html = against_production(s3, state, train, test,
                                                 gate["config"]["rules"]["target_drift"]["max_score"])
    if html is not None:
        drift["report"] = store_once(s3, REPORTS_BUCKET, f"qa/{state['run_id']}/target_drift.html", html.encode(),
                                     {"run-id": state["run_id"]}, "text/html", readable=False)
    facts = gate_facts(state, clean, train, test, production=production, drift=drift)
    return evaluate_gate(gate, facts) | {"facts": facts}


def _rule_line(rule: dict) -> str:
    status = "off" if not rule["enabled"] else ("not applicable" if rule["passed"] is None else
                                                 "passed" if rule["passed"] else "FAILED")
    return f"- {rule['rule']}: {status} ({rule['detail']})"


class Gate(Step):
    name, identity = "gate", "qa"

    def facts(self, state, ctx):
        result = gate_result(state, ctx)
        data = json.dumps({"run_id": state["run_id"], "gate": result}, indent=2, sort_keys=True).encode()
        # qa may write reports/ but not read it back: a repeat attempt references what it would write
        ref = store_once(ctx.s3(), REPORTS_BUCKET, f"qa/{state['run_id']}/gate.json", data,
                         {"run-id": state["run_id"]}, "application/json", readable=False)
        compared, production = result["facts"].get("versus_production"), result["facts"].get("production")
        summary = _lines(f"Gate {'PASSED' if result['passed'] else 'FAILED'} "
                         f"({result['gate']['path']}, sha256 {result['gate']['sha256'][:12]}).",
                         f"Candidate against production: {compared['sentence']}" if compared else
                         "Candidate against production: no model of this family is in production (a new family)."
                         if production is None else
                         f"Candidate against production: production model {production['run_id']} could not be compared "
                         "(see no_worse_than_production).",
                         *[_rule_line(r) for r in result["rules"]],
                         "" if result["passed"] else "The gate is a hard floor: registration is not offered.")
        return result | {"report": ref}, summary, ref

    def options(self, state):
        return ["approve_registration"] if state["current"]["facts"]["passed"] else []

    def execute(self, state, option, params, ctx):
        facts = state["current"]["facts"]
        return {"approved": True, "gate_passed": facts["passed"]}, [], {"gate": facts}


# --- 7. registry -------------------------------------------------------------------------------

def _hashes(model_sha: str, predictions_sha: str | None) -> str:
    """A candidate in the facts: its file hash and, when recorded, its prediction fingerprint
    (the file's bytes change with every save of the same model; its outputs do not)."""
    return f"{model_sha[:12]}" + (f", predictions {predictions_sha[:12]}" if predictions_sha else "")


class Registry(Step):
    name, identity = "registry", "registry"

    def facts(self, state, ctx):
        training = state["training"]
        facts = {"mlflow_run": training["mlflow"]["run_id"], "model_sha256": training["model_sha256"],
                 "prediction_sha256": training.get("prediction_sha256"),
                 "metrics": training["metrics"], "gate_passed": state["gate"]["passed"],
                 "features": len(training["schema"]["features"])}
        summary = _lines(f"Candidate model {_hashes(training['model_sha256'], facts['prediction_sha256'])} "
                         f"from MLflow run {facts['mlflow_run']}.",
                         f"Test metrics: {training['metrics']}.", "Gate passed; registration approved at the gate.")
        return facts, summary, None

    def options(self, state):
        return ["register_candidate"]

    def execute(self, state, option, params, ctx):
        import tempfile
        from pathlib import Path

        from pipeline.gate import PRIMARY
        from tools.family import identity as family_identity
        from tools.model_file import load_model, prediction_fingerprint
        from tools.registry import BUCKET, RegistryError, candidate_key, record_gate_decision, register_candidate

        s3, training = ctx.s3(), state["training"]
        if not training.get("smoke_sha256"):
            raise RegistryError("this model was trained before the smoke sample existed: train it again")
        with tempfile.TemporaryDirectory() as tmp:
            run = training["mlflow"]["run_id"]
            model_bytes = Path(ctx.mlflow().download_artifacts(run, training["mlflow"]["artifact"], tmp)).read_bytes()
            smoke_bytes = Path(ctx.mlflow().download_artifacts(run, SMOKE_ARTIFACT, tmp)).read_bytes()
        if sha256_bytes(model_bytes) != training["model_sha256"]:
            raise RegistryError("the model file in MLflow does not match the hash training recorded")
        if sha256_bytes(smoke_bytes) != training["smoke_sha256"]:
            raise RegistryError("the smoke sample in MLflow does not match the hash training recorded")
        load_model(model_bytes)  # refuse a file with untrusted types before it enters the registry
        predictions_sha = prediction_fingerprint(json.loads(smoke_bytes)["expected"])
        if training.get("prediction_sha256") and predictions_sha != training["prediction_sha256"]:
            raise RegistryError("the smoke sample's outputs do not match the prediction fingerprint training recorded")
        metadata_key = candidate_key(state["run_id"], "metadata.json")
        smoke = store_once(s3, BUCKET, candidate_key(state["run_id"], "smoke.json"), smoke_bytes,
                           {"run-id": state["run_id"]}, "application/json")
        try:
            refs = register_candidate(s3, run_id=state["run_id"], model_bytes=model_bytes, metadata={
                "pipeline": "agentic", "is_test": is_test(state), "task_type": state["task_type"],
                "target": state["target"], "schema": training["schema"], "family": family_identity(training["schema"]),
                "smoke": smoke, "prediction_sha256": predictions_sha, "metrics": training["metrics"],
                "baseline": training["baseline"], "mlflow": training["mlflow"], "dataset": state["dataset"],
                "train": state["train"], "test": state["test"], "gate": state["gate"]["report"],
                "git_commit": ((state.get("trigger") or {}).get("code") or {}).get("git_commit")})
            model, metadata = refs["model"], ref_of(refs["metadata"])
        except RegistryError:
            stored, info = get_json(s3, BUCKET, metadata_key)  # an earlier attempt of this step registered it
            if stored["model"]["sha256"] != training["model_sha256"]:
                raise
            model, metadata = stored["model"], {"bucket": BUCKET, "key": metadata_key, "sha256": info["sha256"],
                                                "version_id": info["version_id"]}
        # the gate result and the person's decision at the gate, next to the candidate (any task type)
        gate_record = next(r for r in reversed(state.get("audit") or []) if r["step"] == "gate")
        decision = {k: gate_record["decision"][k] for k in ("decision_id", "option", "by", "at", "note")}
        metrics = {"task_type": state["task_type"], "primary_metric": PRIMARY[state["task_type"]],
                   "model": training["metrics"], "baseline": training["baseline"], "groups": training.get("groups")}
        gate_key = candidate_key(state["run_id"], "gate_decision.json")
        try:
            gate_decision = record_gate_decision(s3, state["run_id"], gate_result=state["gate"],
                                                 decision=decision, metrics=metrics, is_test=is_test(state))
        except RegistryError:
            stored, info = get_json(s3, BUCKET, gate_key)  # an earlier attempt of this step recorded it
            if stored["decision"]["decision_id"] != decision["decision_id"]:
                raise
            gate_decision = {"bucket": BUCKET, "key": gate_key, "sha256": info["sha256"],
                             "version_id": info["version_id"]}
        candidate = {"model": model, "metadata": metadata, "gate_decision": gate_decision,
                     "prediction_sha256": predictions_sha}
        return {"candidate": metadata["key"], "model_sha256": model["sha256"], "prediction_sha256": predictions_sha,
                "gate_decision": gate_key}, [
            metadata | {"kind": "candidate"}, gate_decision | {"kind": "gate_decision"}], {"candidate": candidate}


# --- 8. release: a canary, then every check -------------------------------------------------------

def _check_lines(checks: list[dict]) -> list[str]:
    return [f"- {c['check']} on {c['target']}: {'passed' if c['passed'] else 'FAILED'} ({c['summary']})" for c in checks]


def _stored_report(s3, report: dict) -> dict:
    from tools.release import write_report

    return write_report(s3, report, repeat_ok=True) | {"kind": "deployment_report"}   # a step may run twice


class Release(Step):
    name, identity = "release", "release"

    def facts(self, state, ctx):
        from tools.registry import get_family_production
        from tools.release import place, placement_words

        if not ctx.host:
            raise RuntimeError("the host has not built the serving image for this release")
        s3 = ctx.s3()
        placement = place(s3, ctx.cluster(), state["run_id"])
        production = get_family_production(s3, placement["family"])
        words = placement_words(placement)
        facts = {"candidate": state["candidate"]["metadata"]["key"],
                 "model_sha256": state["candidate"]["model"]["sha256"],
                 "prediction_sha256": state["candidate"].get("prediction_sha256"),
                 "metrics": state["training"]["metrics"],
                 "placement": placement,
                 "question": f"{words} Deploy it and check it?",
                 "production": (production or {}).get("run_id"),
                 "image": ctx.host["image"]["ref"],
                 "git_commit": ctx.host["image"]["git_commit"],
                 "deployment_id": ctx.host["deployment_id"],
                 "fault": ctx.host["image"].get("fault"),
                 "host_phases": ctx.host["phases"]}
        how = ("Deploying puts one pod of this model beside the stable pods of its family, then checks it: ready, "
               "health, smoke predictions, traffic. Any failed check rolls the canary back automatically."
               if placement["kind"] == "canary" else
               "No other model is on this endpoint, so there is no canary beside anything: one pod of this model "
               "goes up alone and the same checks run on it: ready, health, smoke predictions, traffic. Any failed "
               "check scales it back to 0 automatically.")
        summary = _lines(words, *[f"Not beside family {o['family']} ({o['address']}): {o['why']}." for o in placement["others"]],
                         f"Candidate {facts['candidate']} (model {_hashes(facts['model_sha256'], facts['prediction_sha256'])}).",
                         f"Test metrics: {facts['metrics']}.",
                         f"In production for this family: {facts['production'] or 'nothing yet'}.",
                         f"Serving image built and pushed: {facts['image']}.",
                         f"{how} If every check passes, the next step asks you whether to promote it.")
        return facts, summary, None

    def options(self, state):
        return ["deploy_canary"]

    def execute(self, state, option, params, ctx):
        from tools.release import canary

        s3, facts, decision = ctx.s3(), state["current"]["facts"], state["current"]["decision"]
        report = canary(s3, ctx.cluster(), deployment_id=facts["deployment_id"], run_id=state["run_id"],
                        image={"ref": facts["image"], "git_commit": facts["git_commit"], "fault": facts["fault"]},
                        requested={"by": decision["by"], "via": "manual", "target": state["run_id"]},
                        host_phases=facts["host_phases"], sleep=ctx.sleep, placement=facts["placement"])
        summary = {"deployment_id": report["deployment_id"], "checks": [
            {k: c[k] for k in ("check", "target", "passed", "summary")} for c in report["checks"]]}
        if report["outcome"] is None:
            return summary | {"canary": "every check passed"}, [], {"release": {"report": report}}
        status = report["outcome"]["status"]
        reason = report["outcome"]["reason"]
        artifact = _stored_report(s3, report)
        ended = "finished" if status == "unchanged" else "stopped"
        outcome = {"status": ended, "step": "release", "reason": f"{status}: {reason}", "by": "the canary checks"}
        return summary | {"canary": status, "reason": reason}, [artifact], {"outcome": outcome}


# --- 9. promote: the person's decision on a canary that passed --------------------------------------

class Promote(Step):
    name, identity = "promote", "release"
    can_stop = False   # a canary is running: the way out is reject_promotion, which rolls it back

    def facts(self, state, ctx):
        from tools.release import placement_words

        report = state["release"]["report"]
        traffic = next(c for c in report["checks"] if c["check"] == "traffic")
        before, placement = report["before"]["stable"], report["endpoint"]
        serving = before["model_run_id"] if before and before["replicas"] else None
        canary = placement["kind"] == "canary"
        facts = {"candidate": state["candidate"]["metadata"]["key"],
                 "model_sha256": state["candidate"]["model"]["sha256"],
                 "prediction_sha256": state["candidate"].get("prediction_sha256"),
                 "metrics": state["training"]["metrics"],
                 "placement": placement,
                 "question": f"{placement_words(placement)} Every check passed: promote it to all of this endpoint's traffic?",
                 "serving_now": serving,
                 "deployment_id": report["deployment_id"],
                 "checks_passed": sum(c["passed"] for c in report["checks"]),
                 "checks_failed": sum(not c["passed"] for c in report["checks"]),
                 "traffic": traffic["details"],
                 "checks": [{k: c[k] for k in ("check", "target", "passed", "summary")} for c in report["checks"]]}
        promote = ("promote_model rolls the stable pods to this model; reject_promotion removes the canary and the "
                   "stable pods keep serving." if canary else
                   "promote_model brings this endpoint to its full number of pods; reject_promotion scales it back to "
                   "0 and the endpoint stays free.")
        summary = _lines(placement_words(placement),
                         "The canary is running beside the stable pods and passed every check:" if canary else
                         "The first pod of this family is running alone on its endpoint and passed every check:",
                         *_check_lines(report["checks"]),
                         f"Serving now on this endpoint (stable): {serving or 'nothing'}.",
                         f"Test metrics of the candidate: {facts['metrics']}.", promote)
        return facts, summary, None

    def options(self, state):
        return ["promote_model", "reject_promotion"]

    def execute(self, state, option, params, ctx):
        from tools.release import conclude

        s3, decision = ctx.s3(), state["current"]["decision"]
        by, at, test = decision["by"], decision["at"], is_test(state)
        if option == "promote_model":
            reason = decision.get("note") or "every canary check passed; promotion approved in the interface"
            verdict = {"decided_by": f"person:{by}", "decision": "promote", "reason": reason, "details": {}}
        else:
            reason = params.reason
            verdict = {"decided_by": f"person:{by}", "decision": "rollback", "reason": reason, "details": {}}
        approval = {"decision": "approve" if option == "promote_model" else "reject", "approver": by, "reason": reason,
                    "at": at}
        report = conclude(s3, ctx.cluster(), state["release"]["report"], verdict, approval=approval, sleep=ctx.sleep)
        status, why = report["outcome"]["status"], report["outcome"]["reason"]
        artifact = _stored_report(s3, report)
        summary = {"deployment_id": report["deployment_id"], "result": status, "reason": why, "is_test": test}
        outcome = {"status": "finished" if status == "promoted" else "stopped", "step": "promote",
                   "reason": f"{status}: {why}", "by": by}
        # The person's decision goes into the registry next (the registry identity's node in flow.py), unless
        # the cluster did not end as decided, or this is a test run: a test model never enters production.
        as_decided = status == ("promoted" if option == "promote_model" else "rolled_back")
        promotion = {"decision": approval["decision"], "by": by, "reason": reason,
                     "family": state["release"]["report"]["endpoint"]["family"], "write_registry": as_decided and not test}
        return summary, [artifact], {"outcome": outcome, "promotion": promotion}


STEPS = {s.name: s for s in (Ingest(), Cleaning(), Split(), Model(), Train(), Gate(), Registry(), Release(), Promote())}
