"""Release agent: reads the canary checks of an approved model's release, decides promote or
rollback, and writes the release summary for the people responsible for the service.

Its evidence tools (agents/definitions.py "release") are views of what the release tool
computed for this release (agents/evidence.py deployment, release_checks): the model being
released, what served before, the canary's size and state, and the checks as they ran.
Never the human approval, the image's fault label or another run's id.

The checks are its floor: after a failed check the canary has already been rolled back
automatically (tools/release.py) and the decision is rollback whatever the agent decides;
it still explains it. An agent that does not decide rolls the canary back (fail closed).
The agent runs in the release container, with the release identity; only the release
step may change the cluster, and only for a model a person approved.
"""
from agents import decision, evidence, stage_agent

AGENT = "release"


def tools(deployment_id: str, checks: list[dict], context: dict):
    return stage_agent.tools(AGENT, id_field="deployment_id", subject=deployment_id, evidence={
        "get_deployment": lambda: evidence.deployment(context),
        "get_release_checks": lambda: evidence.release_checks(checks, context["run_id"]),
    })


def decide(checks: list[dict], *, context: dict, make_chat) -> dict:
    """The release decision (agents/decision.py release_decision), on top of the canary checks.
    `context`: tools/release.py _decision_evidence."""
    deployment_id = context["deployment_id"]
    review, record = stage_agent.review(AGENT, task={"run_id": context["run_id"], "deployment_id": deployment_id},
                                        tools=tools(deployment_id, checks, context), make_chat=make_chat)
    return decision.release_decision(review=review, checks=checks, record=record)
