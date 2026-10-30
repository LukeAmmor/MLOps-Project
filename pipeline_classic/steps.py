"""Stages of the classic pipeline, run inside the step containers:

    python -m pipeline_classic.steps <stage> < inputs.json     (one JSON result on stdout)

Each stage runs in the container of its step, with only that step's credentials
(infra/docker-compose.yml): it calls the shared tools, hands each decision to the
decision layer, and prints one JSON result. Logs go to stderr. pipeline_classic/run.py
chains the stages.

The stages are shared by both pipelines; only the decision layer differs: the fixed
rules of pipeline_classic/rules.py here, the LLM agents of pipeline_agentic/layer.py in
the agentic pipeline (python -m pipeline_agentic.steps, same stages). A layer has the
same functions as rules.py; what it returns besides the decision fields ("concerns",
"llm", "agent") goes to the stage result's concerns, LLM usage and outputs.agent.

    stage                 step      reads                              writes
    data                  data      raw upload                         processed-data/clean/<upload>/
    training              training  cleaned dataset                    MLflow run with the model file
    register              registry  MLflow run                         models/candidates/<run>/model, metadata
    qa                    qa        candidate, production, reference   reports/qa/<run>/
    record_gate_decision  registry  reports/qa/<run>/                  models/candidates/<run>/gate_decision.json
    approve               registry  registry                           approval.json, production.json
    release_prepare       release   registry (approval, model file)    (refusal report)
    release_deploy        release   registry, cluster                  cluster, reports/deployments/<id>/
    release_rollback      release   registry, cluster                  cluster, reports/deployments/<id>/
    release_failed        release   -                                  reports/deployments/<id>/
    release_status        release   cluster                            -

The release stages run outside a pipeline run, after a human approval, driven by
pipeline_classic/release.py; their record is the deployment report (tools/release.py).
Only release_deploy has a decision point (after the canary checks): the host runs it with
the decision layer of the pipeline that produced the run, and names that layer in the
inputs; the stage refuses to deploy with any other.

Result: {"outputs", "decision" (or None), "gate" (gate result or None),
"artifacts" (reports written), "step_runtime_s", "cpu_s"}, plus "concerns" and "llm"
when the decision layer returns them. step_runtime_s and cpu_s count the whole process,
imports included (user + system CPU of all threads).
"""
import time

_STARTED = time.monotonic()  # before the heavy imports: they are part of the step's cost

import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402

from pipeline_classic import rules  # noqa: E402
from tools.data import (  # noqa: E402
    SENSITIVE,
    TARGET,
    clean,
    load_dataset,
    load_reference,
    load_upload,
    profile,
    store_clean,
)
from tools.quality_gate import GATE_PATH, evaluate_data, evaluate_qa, load_gate  # noqa: E402
from tools.run_record import check_run_id  # noqa: E402
from tools.storage import get_json, s3_client, sha256_bytes  # noqa: E402

CONFIGS = GATE_PATH.parent
STEP_OF = {
    "data": "data",
    "training": "training",
    "register": "registry",
    "qa": "qa",
    "record_gate_decision": "registry",
    "approve": "registry",
    "release_prepare": "release",
    "release_deploy": "release",
    "release_rollback": "release",
    "release_failed": "release",
    "release_status": "release",
}
RELEASE_STAGES = {stage for stage, step in STEP_OF.items() if step == "release"}


def git_commit() -> str:
    """Commit the image was built from (infra/pipeline/Dockerfile, GIT_COMMIT)."""
    return os.environ.get("PIPELINE_GIT_COMMIT", "unknown")


def load_gate_ref(ref: dict) -> dict:
    """The gate named by the orchestrator, refused unless it is a file under configs/
    whose SHA-256 matches what the orchestrator hashed on the host."""
    path = (CONFIGS.parent / ref["path"]).resolve()
    if CONFIGS not in path.parents:
        raise ValueError(f"gate config must be under configs/: {ref['path']!r}")
    gate = load_gate(path)
    if gate["sha256"] != ref["sha256"]:
        raise ValueError(f"{ref['path']}: sha256 in the image {gate['sha256']} != expected {ref['sha256']}"
                         " (image built from different files?)")
    return gate


# --- stages ---------------------------------------------------------------------------------

def stage_data(inp: dict, layer) -> dict:
    gate = load_gate_ref(inp["gate"])
    s3 = s3_client()
    df, upload = load_upload(s3, inp["upload_id"])
    gate_result = evaluate_data(df, gate)
    outputs = {"upload": upload, "profile": profile(df)}
    decision = layer.after_data_gate(gate_result, {"upload_id": inp["upload_id"], "profile": outputs["profile"]})
    if decision["decision"] == "proceed":
        cleaned, report = clean(df)
        outputs["cleaning"] = report
        outputs["processed"] = store_clean(s3, inp["upload_id"], cleaned, upload["sha256"])
    return {"outputs": outputs, "decision": decision, "gate": gate_result}


def stage_training(inp: dict, layer) -> dict:
    from tools.training import (
        MODEL_FORMAT,
        dump_model,
        log_to_mlflow,
        predict_scores,
        prediction_fingerprint,
        train,
    )

    processed = inp["processed"]
    df = load_dataset(s3_client(), processed)
    model, metrics, params = train(df)
    model_bytes = dump_model(model)
    fingerprint = prediction_fingerprint(predict_scores(model, df))
    tags = {
        "run_id": inp["run_id"],
        "pipeline": inp["pipeline"],
        "author": inp["author"],
        "git_commit": git_commit(),
        "dataset_id": inp["dataset_id"],
        "upload_sha256": inp["upload_sha256"],
        "dataset_bucket": processed["bucket"],
        "dataset_key": processed["key"],
        "dataset_version_id": processed["version_id"],
        "dataset_sha256": processed["sha256"],
        "model_sha256": sha256_bytes(model_bytes),
        "model_format": MODEL_FORMAT,
        "train_prediction_fingerprint": fingerprint,
    }
    mlflow_run = log_to_mlflow(run_name=inp["run_id"], model_bytes=model_bytes, params=params,
                               metrics=metrics, tags=tags)
    return {"outputs": {"mlflow": mlflow_run, "model_sha256": tags["model_sha256"], "metrics": metrics,
                        "params": params, "train_prediction_fingerprint": fingerprint},
            "decision": layer.after_training(metrics, {"run_id": inp["run_id"], "metrics": metrics,
                                                       "params": params})}


def stage_register(inp: dict, layer) -> dict:
    from tools.registry import RegistryError, download_mlflow_artifact, fetch_mlflow_run, register_candidate
    from tools.training import load_model

    run = fetch_mlflow_run(inp["mlflow"]["run_id"])
    tags = run["tags"]
    if tags.get("run_id") != inp["run_id"] or tags.get("model_sha256") != inp["model_sha256"]:
        raise RegistryError(f"MLflow run {inp['mlflow']['run_id']} does not belong to run {inp['run_id']}"
                            " or holds a different model")
    model_bytes = download_mlflow_artifact(inp["mlflow"]["run_id"], inp["mlflow"]["artifact"])
    if sha256_bytes(model_bytes) != tags["model_sha256"]:
        raise RegistryError("model file from MLflow does not match the hash training recorded")
    load_model(model_bytes)  # refuse an untrusted file before it enters the registry
    metadata = {
        "pipeline": tags["pipeline"],
        "author": tags["author"],
        "git_commit": tags["git_commit"],
        "dataset": {
            "id": tags["dataset_id"],
            "upload_sha256": tags["upload_sha256"],
            "processed": {"bucket": tags["dataset_bucket"], "key": tags["dataset_key"],
                          "version_id": tags["dataset_version_id"], "sha256": tags["dataset_sha256"]},
        },
        "mlflow": {"experiment_id": run["experiment_id"], "run_id": inp["mlflow"]["run_id"],
                   "artifact": inp["mlflow"]["artifact"]},
        "training": {"metrics": run["metrics"], "params": run["params"],
                     "train_prediction_fingerprint": tags["train_prediction_fingerprint"]},
    }
    refs = register_candidate(s3_client(), run_id=inp["run_id"], model_bytes=model_bytes, metadata=metadata)
    return {"outputs": {"candidate": refs["model"], "metadata": refs["metadata"]}}


def evaluate_candidate(s3, gate: dict, run_id: str, metadata: dict, model) -> tuple[dict, dict, str, str]:
    """What QA computes for one registered candidate, against the production model, the
    holdout and the reference table: (evaluation, QA gate result, data drift HTML, target
    drift HTML). Stores nothing."""
    from tools.evaluation import (
        compare,
        drift_report,
        fairness,
        perturbed_scores,
        performance,
        robustness,
        target_drift_report,
    )
    from tools.registry import load_production
    from tools.training import predict_scores, prediction_fingerprint

    production, production_model = load_production(s3)
    holdout, holdout_ref = load_reference(s3, "holdout")
    canonical, canonical_ref = load_reference(s3, "canonical")
    training_data = load_dataset(s3, metadata["dataset"]["processed"])

    y, groups = holdout[TARGET], holdout[SENSITIVE]
    scores = predict_scores(model, holdout)
    production_scores = predict_scores(production_model, holdout) if production_model is not None else None
    perturbed = perturbed_scores(model, holdout)
    drift, drift_html = drift_report(training_data, canonical)
    target_drift, target_html = target_drift_report(training_data[TARGET], canonical[TARGET])
    evaluation = {
        "run_id": run_id,
        "candidate": metadata["model"],
        "holdout": holdout_ref | {"rows": len(holdout)},
        "drift_reference": canonical_ref | {"rows": len(canonical)},
        "performance": performance(y, scores),
        "fairness": fairness(y, scores, groups),
        "robustness": robustness(y, scores, perturbed),
        "comparison": None if production is None else {
            "production_run_id": production["run_id"], "production_model": production["model"],
            **compare(y, groups, scores, production_scores)},
        "data_drift": drift,
        "target_drift": target_drift,
        "prediction_fingerprint": prediction_fingerprint(scores),
    }
    gate_result = evaluate_qa(gate, holdout=holdout, candidate_score=scores, production_score=production_scores,
                              training_labels=training_data[TARGET], reference_labels=canonical[TARGET],
                              perturbed_scores=perturbed)
    return evaluation, gate_result, drift_html, target_html


def stage_qa(inp: dict, layer) -> dict:
    from tools.evaluation import store_reports
    from tools.registry import load_candidate

    gate = load_gate_ref(inp["gate"])
    run_id = inp["run_id"]
    s3 = s3_client()
    metadata, model = load_candidate(s3, run_id)
    evaluation, gate_result, drift_html, target_html = evaluate_candidate(s3, gate, run_id, metadata, model)
    reports = store_reports(s3, run_id, evaluation=evaluation, gate_result=gate_result,
                            data_drift_html=drift_html, target_drift_html=target_html)
    return {"outputs": {"evaluation": evaluation, "reports": reports},
            "decision": layer.after_qa_gate(gate_result, {"run_id": run_id, "evaluation": evaluation}),
            "gate": gate_result, "artifacts": reports}


def stage_record_gate_decision(inp: dict, layer) -> dict:
    from tools.registry import record_gate_decision

    s3 = s3_client()
    documents = {}
    for ref in inp["reports"]:
        if ref["kind"] in ("evaluation", "qa_gate"):
            document, info = get_json(s3, ref["bucket"], ref["key"])
            if info["sha256"] != ref["sha256"]:
                raise ValueError(f"s3://{ref['bucket']}/{ref['key']} changed since QA wrote it")
            documents[ref["kind"]] = document
    evaluation = documents["evaluation"]
    holdout = {
        "roc_auc": evaluation["performance"]["roc_auc"],
        "pr_auc": evaluation["performance"]["pr_auc"],
        "equalized_odds_difference": evaluation["fairness"]["equalized_odds_difference"],
        "roc_auc_delta_vs_production": (evaluation["comparison"] or {}).get("roc_auc_delta"),
        "prediction_fingerprint": evaluation["prediction_fingerprint"],
    }
    ref = record_gate_decision(s3, inp["run_id"], gate_result=documents["qa_gate"], decision=inp["decision"],
                               holdout=holdout, reports=inp["reports"])
    return {"outputs": {"gate_decision": ref, "holdout": holdout}}


def stage_approve(inp: dict, layer) -> dict:
    from tools.registry import record_approval

    return {"outputs": record_approval(s3_client(), inp["run_id"], decision=inp["decision"],
                                       approver=inp["approver"], reason=inp["reason"])}


# --- release (the only step with cluster credentials) ------------------------------------

def _requested(inp: dict) -> dict:
    """Who asked, how and for what, as the host built it (checked by the report's validation)."""
    return dict(inp["requested"])


def _release_decider(layer):
    return lambda checks, evidence: {"decided_by": layer.DECIDED_BY} | layer.after_canary_checks(checks, evidence)


def _stored_report(s3, report: dict) -> dict:
    from tools.release import write_report

    ref = write_report(s3, report)
    return {"outputs": {"report": report, "report_ref": ref}, "artifacts": [ref | {"kind": "deployment_report"}]}


def stage_release_prepare(inp: dict, layer) -> dict:
    """Check the approval and the model file; hand the verified file to the host-side
    image build. A refusal is reported here, before anything is built."""
    from tools import release

    s3 = s3_client()
    try:
        target, model_bytes = release.resolve_target(s3, inp["target_run_id"])
    except release.ReleaseRefused as e:
        return _stored_report(s3, release.closed_report(
            deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="refused",
            reason=str(e)))
    return {"outputs": {"target": target, "model_b64": release.model_b64(model_bytes)}}


def stage_release_deploy(inp: dict, layer) -> dict:
    from tools import release

    s3 = s3_client()
    if inp["decision_layer"] != layer.decision_layer():  # host and image built from other code
        return _stored_report(s3, release.closed_report(
            deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="failed",
            reason=f"the release step's decision layer is not the one the host named: {layer.decision_layer()} "
                   f"!= {inp['decision_layer']}", phases=inp.get("host_phases", [])))
    report = release.deploy(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                            run_id=inp["target_run_id"], image=inp["image"], requested=_requested(inp),
                            decide=_release_decider(layer), host_phases=inp.get("host_phases", []),
                            pipeline=layer.PIPELINE)
    return _stored_report(s3, report)


def stage_release_rollback(inp: dict, layer) -> dict:
    from tools import release

    s3 = s3_client()
    report = release.rollback(s3, release.KubectlCluster(), deployment_id=inp["deployment_id"],
                              requested=_requested(inp))
    return _stored_report(s3, report)


def stage_release_failed(inp: dict, layer) -> dict:
    """The host could not build or push the image: record the failed release."""
    from tools import release

    target = inp.get("target")
    return _stored_report(s3_client(), release.closed_report(
        deployment_id=inp["deployment_id"], kind="deploy", requested=_requested(inp), status="failed",
        reason=inp["reason"], target=target, phases=inp.get("host_phases", []),
        pipeline=(target or {}).get("pipeline")))


def stage_release_status(inp: dict, layer) -> dict:
    from tools import release

    return {"outputs": release.status(release.KubectlCluster())}


STAGES = {
    "data": stage_data,
    "training": stage_training,
    "register": stage_register,
    "qa": stage_qa,
    "record_gate_decision": stage_record_gate_decision,
    "approve": stage_approve,
    "release_prepare": stage_release_prepare,
    "release_deploy": stage_release_deploy,
    "release_rollback": stage_release_rollback,
    "release_failed": stage_release_failed,
    "release_status": stage_release_status,
}


def run(stage: str, inputs: dict, layer=rules) -> dict:
    if stage not in RELEASE_STAGES:  # release stages check their own ids (tools/release.py)
        check_run_id(inputs["run_id"])
    result = {"decision": None, "gate": None, "artifacts": []} | STAGES[stage](inputs, layer)
    if result["decision"]:
        decision = dict(result["decision"])
        result |= {key: decision.pop(key) for key in ("concerns", "llm") if key in decision}
        if "agent" in decision:
            result["outputs"]["agent"] = decision.pop("agent")
        result["decision"] = {"decided_by": layer.DECIDED_BY} | decision
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result["cpu_s"] = round(usage.ru_utime + usage.ru_stime, 3)
    result["step_runtime_s"] = round(time.monotonic() - _STARTED, 3)
    return result


def main(layer=rules, stages=tuple(STAGES), command="pipeline_classic.steps") -> int:
    """Entry point of a step container; pipeline_agentic/steps.py calls it with its layer."""
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        print(f"usage: python -m {command} {{{'|'.join(stages)}}} < inputs.json", file=sys.stderr)
        return 2
    stage = sys.argv[1]
    step = os.environ.get("PIPELINE_STEP")
    if step != STEP_OF[stage]:
        print(f"stage {stage} runs in the {STEP_OF[stage]} step, not in {step!r}", file=sys.stderr)
        return 2
    inputs = json.load(sys.stdin)
    # stdout carries only the result: anything a library prints goes to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        result = run(stage, inputs, layer)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
