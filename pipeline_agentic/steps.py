"""Stages of the agentic pipeline, run inside the step containers:

    python -m pipeline_agentic.steps <stage> < inputs.json     (one JSON result on stdout)

The same stages as the classic pipeline, the same code (pipeline_classic/steps.py), in
the same step containers with the same identities: only the decision layer differs
(pipeline_agentic/layer.py, LLM agents, instead of pipeline_classic/rules.py).

Offered here: the stages of a pipeline run, and release_deploy, the one release stage with
a decision (the release agent), which pipeline_classic/release.py runs for a run this
pipeline produced. The human decision goes through tools/approval.py for both pipelines
(no pipeline calls it); the other release stages decide nothing and run as classic ones.
"""
import sys

from pipeline_classic import steps  # first: its clock starts before the heavy imports (step_runtime_s)
from pipeline_agentic import layer  # noqa: I001  (LangGraph and the agents)

STAGES = ("data", "training", "register", "qa", "record_gate_decision", "release_deploy")


def main() -> int:
    return steps.main(layer=layer, stages=STAGES, command="pipeline_agentic.steps")


if __name__ == "__main__":
    sys.exit(main())
