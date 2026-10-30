"""Stages of the agentic pipeline, run inside the step containers:

    python -m pipeline_agentic.steps <stage> < inputs.json     (one JSON result on stdout)

The same stages as the classic pipeline, the same code (pipeline_classic/steps.py), in
the same step containers with the same identities: only the decision layer differs
(pipeline_agentic/layer.py, LLM agents, instead of pipeline_classic/rules.py).

Only the stages of a pipeline run are offered here. The human decision goes through
tools/approval.py for both pipelines (no pipeline calls it), and release is driven by
pipeline_classic/release.py until the release agent (Block K).
"""
import sys

from pipeline_classic import steps  # first: its clock starts before the heavy imports (step_runtime_s)
from pipeline_agentic import layer  # noqa: I001  (LangGraph and the agents)

STAGES = ("data", "training", "register", "qa", "record_gate_decision")


def main() -> int:
    return steps.main(layer=layer, stages=STAGES, command="pipeline_agentic.steps")


if __name__ == "__main__":
    sys.exit(main())
