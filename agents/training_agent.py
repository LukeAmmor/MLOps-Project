"""Training agent: reads the results of a training run and decides proceed, escalate or stop.

Its one evidence tool (agents/definitions.py "training") is a view of what the training
step computed for this run (agents/evidence.py training_results): the metrics measured on
the training data (cross-validation and the fit itself) and the training parameters. The
holdout belongs to QA, so the training agent never sees a holdout metric.

No gate runs at training, so there is no floor here: the agent's decision stands, unless it
does not decide (fail closed, agents/decision.py).
"""
from agents import evidence, stage_agent

AGENT = "training"


def tools(run_id: str, metrics: dict, params: dict):
    return stage_agent.tools(AGENT, id_field="run_id", subject=run_id, evidence={
        "get_training_results": lambda: evidence.training_results(metrics, params),
    })


def decide(*, run_id: str, metrics: dict, params: dict, make_chat) -> dict:
    """The training stage's decision (agents/decision.py)."""
    return stage_agent.decide(AGENT, forward="proceed", gate_result=None, task={"run_id": run_id},
                              tools=tools(run_id, metrics, params), make_chat=make_chat)
