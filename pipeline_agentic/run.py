"""Agentic pipeline orchestrator, run on the host (standard library only).

    python3 -m pipeline_agentic.run --upload upload-02
    python3 -m pipeline_agentic.run --upload upload-05 --gate configs/ablations/group_distribution_on.yaml

The classic orchestrator's code (pipeline_classic/run.py: committed tree, image built from
that commit, healthy services, gate named by path and SHA-256, the stages in order in their
step containers with their identities, the run record validated and stored with the
recorder identity, the outcome announced on Discord), with two differences only:
  1. each stage runs as `python -m pipeline_agentic.steps <stage>`: the same stages, decided
     by the LLM agents (pipeline_agentic/layer.py) instead of the fixed rules;
  2. every stage with a decision must come from the agent definition this commit records
     (agents/definitions.py, the run record's decision_layer). A stage whose agent ran
     another definition, or none, is recorded as failed, so the run fails and says why.

A run never reaches production: it ends at best awaiting human approval, which goes through
tools/approval.py for both pipelines (the approval interface or pipeline_classic/approve.py).

Exit code: 0 awaiting approval, 2 stopped by a decision, 1 failed.
"""
import sys

from agents import definitions
from pipeline_classic import run as classic

PIPELINE = "agentic"
STEPS_MODULE = "pipeline_agentic.steps"


def definition_error(result: dict, decision_layer: dict) -> str | None:
    """Why a completed stage does not come from this commit's agents, or None. Stages
    without a decision point (register, record_gate_decision) have no agent."""
    if not result.get("decision"):
        return None
    agent = (result.get("outputs") or {}).get("agent") or {}
    expected = decision_layer["agents"].get(agent.get("agent"), {}).get("definition_sha256")
    if expected is None:
        return f"its decision comes from no agent of this pipeline ({result['decision'].get('decided_by')})"
    if agent.get("definition_sha256") != expected:
        return (f"the {agent['agent']} agent ran definition {agent.get('definition_sha256')}, "
                f"this commit records {expected}")
    return None


def checked(runner, decision_layer: dict):
    """`runner`, with every completed stage checked against this commit's agent definitions."""
    def run(stage: str, step: str, inputs: dict) -> dict:
        res = runner(stage, step, inputs)
        error = definition_error(res["result"], decision_layer) if res["status"] == "completed" else None
        if error:
            return res | {"status": "failed", "result": None, "error": f"{stage}: {error}"}
        return res
    return run


def run_stage(stage: str, step: str, inputs: dict) -> dict:
    return classic.run_stage(stage, step, inputs, module=STEPS_MODULE)


def execute(*, runner=run_stage, **kwargs) -> dict:
    """classic.execute with the agents: the finished (unvalidated) run record. Tests pass a
    fake `runner`."""
    layer = definitions.decision_layer()
    return classic.execute(runner=checked(runner, layer), pipeline=PIPELINE, decision_layer=layer, **kwargs)


def main() -> int:
    layer = definitions.decision_layer()
    return classic.main(pipeline=PIPELINE, decision_layer=layer, runner=checked(run_stage, layer),
                        description=__doc__, label="Agentic pipeline run")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except classic.PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
