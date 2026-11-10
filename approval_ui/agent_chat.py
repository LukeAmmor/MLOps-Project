"""The chat with the agent at a pause, called from the interface's container (Block M): the
same agent and prompt as the step containers' chat (agents/recommend.py chat), with the pause's
facts, catalog and earlier decisions taken from the published run state. Ollama is reached
directly; no secret is involved. It answers and may propose re-ranked catalog options; it
executes nothing. Its options are checked against the step's options and the catalog here;
the data check comes when the person chooses one (the step's container checks every decision).
The turn goes to the mailbox, and the watcher keeps it with the pause for its audit record."""
from tools.mailbox import utc_now


def llm_factory(**overrides):
    from agents.llm import OllamaChat
    from agents.recommend import NUM_CTX

    return OllamaChat.from_env(num_ctx=NUM_CTX, **overrides)


LLM = llm_factory   # tests put a fake here


def context_of(view: dict) -> tuple[str, dict, list[str]]:
    """(step, what the agent reads, the step's option names), as pipeline/flow.py builds them."""
    from pipeline.flow import agent_context

    payload = view["pending"]["payload"]
    current = {k: payload[k] for k in ("summary", "facts", "options", "tools")}
    return payload["step"], agent_context(payload["step"], {"audit": view.get("audit") or []}, current), \
        [o["option"] for o in payload["options"]]


def ask(view: dict, question: str, history: list[dict]) -> dict:
    from agents.recommend import chat
    from pipeline import catalog

    step, context, names = context_of(view)

    def validate(option, params):
        if option not in names:
            return None, [f"{option!r} is not an option of this step"]
        try:
            return catalog.validate(option, params).model_dump(), []
        except catalog.CatalogError as e:
            return None, [str(e)]

    turn = chat(step, context, question, history, LLM, validate, facts=view["pending"]["payload"].get("facts"))
    return turn | {"step": step, "decision_id": view["pending"]["decision_id"], "at": utc_now()}
