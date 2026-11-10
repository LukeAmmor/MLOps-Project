"""The pipeline as a LangGraph graph, saved after every node (a checkpoint) in a SQLite file,
so a run can wait for a person for hours without any process running.

Each of the nine steps (pipeline/steps.py) is five nodes, always in this order:

    <step>_profile    PROFILE    deterministic facts (pandas); stored where the step may write
    <step>_recommend  RECOMMEND  the agent (agents/recommend.py): 2 to 3 ranked catalog options with
                                 reasons (ingest, cleaning, split, model), or an explanation (train,
                                 gate, registry, release, promote); every option validated against the catalog
                                 and the data. If the agent fails: the fail-safe path, the step's full
                                 catalog unranked. The full catalog is always offered.
    <step>_decide     DECIDE     interrupt(): the run stops here and waits for a person's decision
    <step>_execute    EXECUTE    the chosen tool, with validated parameters
    <step>_record     RECORD     the audit record of this decision (tools/audit.py)

After the promote step one more node, promote_production, writes the person's decision into the
registry (approval.json, and production.json for a promotion): the registry identity's own
tool, so the release container hands over to it like between two steps.

How a paused run is saved and resumed (checkpoint-and-exit):
  - A container runs only the nodes of its own identity's steps (steps.py: ingest, cleaning
    and split are the data identity's, model and train the training identity's, ...). The
    graph has a breakpoint before every step; a container passes it only when the next step
    is its own identity's, else it stops there and exits.
  - At a DECIDE node, interrupt() stops the run; the checkpoint (SQLite, thread_id = run id)
    holds everything needed to continue, and the container exits. Nothing keeps running.
  - The host (host/watcher.py) starts the container of the identity that owns the next node
    with the person's decision. advance() checks the decision BEFORE handing it to the graph
    (LangGraph keeps a resume value even if the node then fails, so a refused decision must
    never reach it): a refused decision leaves the run paused exactly as it was.
  - A container killed in the middle of a node leaves the checkpoint of the last finished
    node; the next advance() of that identity re-runs the interrupted node (steps are written
    so that running twice is safe).
  - One container at a time updates the file (an exclusive lock next to it); several paused
    runs live in the same file, one thread each.

The state holds references only (bucket, key, sha256), decisions and small facts: never a
table or a model file. Entry points for pipeline/tasks.py: advance, check_decision, status.
"""
import contextlib
import fcntl
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypedDict

from pipeline import catalog
from pipeline import steps
from pipeline.steps import STEPS
from tools import audit
from tools.run_record import utc_now

STAGES = ("profile", "recommend", "decide", "execute", "record")
ORDER = list(STEPS)                          # ingest, cleaning, split, model, train, gate, registry, release, promote
IDENTITY = {name: step.identity for name, step in STEPS.items()}
PRODUCTION_NODE = "promote_production"       # after the promote step, with the registry identity
NODE_IDENTITY = {PRODUCTION_NODE: "registry"}
DB_PATH = Path(os.environ.get("GRAPH_DB", "/state/graph.sqlite"))
LOCK_WAIT_S = 1800  # the host's container time limit (host/containers.py TASK_TIMEOUT_S)


class FlowError(RuntimeError):
    """The run cannot advance in this container (wrong identity, nothing to do, busy file)."""


class DecisionRejected(ValueError):
    """unsupported: the request maps to no option of the step (logged as followed_agent "custom")."""

    def __init__(self, errors: list[str], unsupported: bool = False):
        super().__init__("; ".join(errors))
        self.errors, self.unsupported = errors, unsupported


class State(TypedDict, total=False):
    run_id: str
    trigger: dict
    dataset: dict          # the raw file as stored (bucket, key, sha256, version_id) and its load info
    choices: dict          # ingest decision: target, kinds, task_type, sensitive
    profile_ref: dict      # the profile with those choices
    target: str
    task_type: str
    sensitive: Any
    dropped: list          # columns left out of the model at ingest
    row_operations: list
    plan: list             # fitted transforms, as validated
    clean: dict
    train: dict
    test: dict
    split: dict
    model: dict
    training: dict         # metrics, baseline, groups, model sha256, MLflow run, input schema
    gate: dict
    candidate: dict
    release: dict          # the canary's open deployment report, while the person decides
    promotion: dict        # the person's promotion decision, for the registry
    current: Any           # the step in progress: facts, options, decision, result
    audit: list            # one audit record per decision
    outcome: Any           # {"status": "finished" | "stopped", "step", "reason"} at the end


@dataclass
class Ctx:
    """What the nodes need from outside: who runs them, and clients for storage and MLflow."""
    identity: str
    s3: Callable[[], Any]
    mlflow: Callable[[], Any]
    db_path: Path = DB_PATH
    now: Callable[[], str] = utc_now
    llm: Callable[..., Any] | None = None  # the agents' LLM client factory, or None (fail-safe path)
    cluster: Callable[[], Any] | None = None   # the release identity's cluster client
    sleep: Callable[[float], None] = time.sleep   # between cluster checks (tests pass a no-op)
    host: dict | None = None                   # what the host did for this call (the serving image, for release)
    _cache: dict = field(default_factory=dict)

    def require(self, step: str) -> None:
        if IDENTITY[step] != self.identity:
            raise FlowError(f"step {step} runs with the {IDENTITY[step]} identity, not {self.identity}")


def default_ctx(identity: str) -> Ctx:
    def s3():
        from tools.storage import s3_client
        return s3_client()

    def mlflow():
        from mlflow import MlflowClient
        return MlflowClient()

    def llm(**overrides):  # overrides: num_predict for the chat
        from agents.llm import OllamaChat
        from agents.recommend import NUM_CTX
        return OllamaChat.from_env(num_ctx=NUM_CTX, **overrides)

    def cluster():
        from tools.release import KubectlCluster
        return KubectlCluster()

    return Ctx(identity=identity, s3=s3, mlflow=mlflow, llm=llm, cluster=cluster)


# --- nodes -------------------------------------------------------------------------------------

def step_of(node: str) -> str:
    return node.rsplit("_", 1)[0]


def _shown(name: str, params=None) -> dict:
    tool = catalog.get(name)
    return {"option": name, "kind": tool.kind, "description": tool.description, "params": params}


def options_for(step: str, state: dict) -> list[str]:
    return STEPS[step].options(state) + (["stop_run"] if STEPS[step].can_stop else [])


def _profile(step, ctx):
    def node(state):
        ctx.require(step)
        facts, summary, ref = STEPS[step].facts(state, ctx)
        return {"current": {"step": step, "facts": facts, "summary": summary, "profile_ref": ref,
                            "profiled_at": ctx.now()}}
    return node


def validator(step: str, state: dict, ctx: Ctx, names: list[str]):
    """Checks an agent's option like a person's decision: shown at this step, parameters valid
    for the catalog, and fitting the data (the step's check)."""
    def validate(option, params):
        if option not in names:
            return None, [f"{option!r} is not an option of this step"]
        try:
            checked = catalog.validate(option, params)
        except catalog.CatalogError as e:
            return None, [str(e)]
        if option != "stop_run":
            problems = STEPS[step].check(state, option, checked, ctx)
            if problems:
                return None, problems
        return checked.model_dump(), []
    return validate


# Steps whose facts are the compact profile text: the facts as data would repeat it, larger.
SUMMARY_ONLY = {"ingest", "cleaning"}


def agent_context(step: str, state: dict, current: dict) -> dict:
    """What the agent reads: the compact facts, the step's catalog, the earlier decisions."""
    return {"summary": current["summary"], "facts": None if step in SUMMARY_ONLY else current["facts"],
            "earlier": [{"step": r["step"], "option": r["decision"]["option"], "params": r["decision"]["params"]}
                        for r in state.get("audit") or []],
            "options": [catalog.describe(o["option"]) for o in current["options"]], "tools": current["tools"]}


def _recommend(step, ctx):
    from agents.recommend import recommend

    def node(state):
        ctx.require(step)
        current = state["current"]
        names = options_for(step, state)
        current = current | {"options": [_shown(name) for name in names],
                             "tools": [catalog.describe(name) for name in STEPS[step].tools(state)]}
        result = recommend(step, agent_context(step, state, current), ctx.llm, validator(step, state, ctx, names),
                           facts=current["facts"])
        return {"current": current | result}
    return node


def _decide(step, ctx):
    from langgraph.types import interrupt

    def node(state):
        current = state["current"]
        decision = interrupt({
            "run_id": state["run_id"], "step": step, "identity": IDENTITY[step], "facts": current["facts"],
            "summary": current["summary"], "profile_ref": current["profile_ref"], "options": current["options"],
            "tools": current["tools"], "recommendation": current["recommendation"],
            "agent": {k: (current.get("agent") or {}).get(k) for k in ("model", "latency_s", "error")},
            "parameters": {o["option"]: catalog.describe(o["option"])["parameters"] for o in current["options"]},
        })
        # Already checked by advance() before the graph received it: nothing here can fail.
        return {"current": current | {"decision": decision}}
    return node


def _execute(step, ctx):
    def node(state):
        ctx.require(step)
        current = state["current"]
        decision = current["decision"]
        params = catalog.validate(decision["option"], decision["params"])
        if decision["option"] == "stop_run":
            result = {"status": "stopped", "summary": {"reason": params.reason}, "artifacts": []}
            updates = {"outcome": {"status": "stopped", "step": step, "reason": params.reason, "by": decision["by"]}}
        else:
            summary, artifacts, updates = STEPS[step].execute(state, decision["option"], params, ctx)
            # a run that ends before the last step (a canary rolled back) is "stopped" for the audit log
            ended_early = bool(updates.get("outcome")) and step != ORDER[-1]
            result = {"status": "stopped" if ended_early else "completed", "summary": summary, "artifacts": artifacts}
        return {**updates, "current": current | {"result": result, "executed_at": ctx.now()}}
    return node


def _record(step, ctx):
    def node(state):
        ctx.require(step)
        current, records = state["current"], list(state.get("audit") or [])
        decision = current["decision"]
        chat = list(decision.get("chat") or [])
        followed, rank, source = followed_agent(current["recommendation"], chat, decision)
        first, first_rank, _ = followed_agent(current["recommendation"], [], decision)   # before any chat
        record = {
            "schema_version": audit.SCHEMA_VERSION, "run_id": state["run_id"], "is_test": steps.is_test(state),
            "seq": len(records) + 1,
            "step": step, "identity": IDENTITY[step],
            "profile": {"ref": current["profile_ref"], "sha256": audit.facts_sha256(current["facts"]),
                        "facts": current["facts"]},
            "options": [{k: o[k] for k in ("option", "kind", "description")} for o in current["options"]],
            "recommendation": current["recommendation"],
            "decision": {k: decision[k] for k in ("decision_id", "option", "params", "by", "at", "note")},
            "followed_agent": followed, "chosen_rank": rank, "ranking_source": source,
            "first_ranking": {"followed_agent": first, "chosen_rank": first_rank},
            "agent": current.get("agent"),
            "chat": chat, "rejected": decision.get("rejected", []),
            "result": current["result"],
            "times": {"profiled_at": current["profiled_at"], "decided_at": decision["at"], "recorded_at": ctx.now()},
        }
        audit.validate(record)
        return {"audit": records + [record], "current": None}
    return node


def followed_agent(recommendation: dict, chat: list[dict], decision: dict) -> tuple:
    """(followed_agent, chosen_rank, ranking_source), against the agent's latest ranking: the
    last chat answer that returned options, else the recommendation. "yes": the top option
    with the same parameters; "no": another ranked option exactly (chosen_rank 2 or 3), or a
    tool other than the top one's; "edited": the top option's tool with parameters that match
    no ranked option; "no_recommendation": no ranking (fail-safe path, or an explaining step).
    ("custom", an unsupported request, is logged on the refused attempt: it never executes.)
    Ingest, cleaning and split offer one tool, so their ranked options differ by parameters
    only: picking the second one exactly is "no" with chosen_rank 2, not "edited"."""
    ranking, source = None, None
    for turn in reversed(chat):
        if turn.get("options"):
            ranking, source = turn["options"], "chat"
            break
    if ranking is None and recommendation.get("source") == "agent" and recommendation.get("ranked"):
        ranking, source = recommendation["ranked"], "recommendation"
    if not ranking:
        return "no_recommendation", None, None
    rank = next((i for i, o in enumerate(ranking, 1)
                 if o["option"] == decision["option"] and o["params"] == decision["params"]), None)
    if rank == 1:
        return "yes", rank, source
    if rank is None and ranking[0]["option"] == decision["option"]:
        return "edited", rank, source
    return "no", rank, source


def _production(ctx):
    def node(state):
        """The person's decision on the promotion, into the registry: the same function as
        host.approve. Safe to repeat: an earlier attempt's record is recognised, not rewritten."""
        from tools.registry import RegistryError, read_approval, record_approval

        if ctx.identity != NODE_IDENTITY[PRODUCTION_NODE]:
            raise FlowError(f"{PRODUCTION_NODE} runs with the registry identity, not {ctx.identity}")
        s3, promotion = ctx.s3(), state["promotion"]
        try:
            record_approval(s3, state["run_id"], decision=promotion["decision"], approver=promotion["by"],
                            reason=promotion["reason"], family=promotion["family"])
        except RegistryError:
            done = read_approval(s3, state["run_id"])
            if not done or (done["decision"], done["approver"]) != (promotion["decision"], promotion["by"]):
                raise
        return {"promotion": promotion | {"written_at": ctx.now()}}
    return node


def _after_record(step):
    def route(state):
        if step == ORDER[-1] and (state.get("promotion") or {}).get("write_registry"):
            return "production"
        if state.get("outcome"):
            return "end"
        return "next"
    return route


def build(ctx: Ctx, checkpointer):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(State)
    makers = {"profile": _profile, "recommend": _recommend, "decide": _decide, "execute": _execute,
              "record": _record}
    for step in ORDER:
        for stage in STAGES:
            graph.add_node(f"{step}_{stage}", makers[stage](step, ctx))
        for a, b in zip(STAGES, STAGES[1:]):
            graph.add_edge(f"{step}_{a}", f"{step}_{b}")
    graph.add_edge(START, f"{ORDER[0]}_profile")
    graph.add_node(PRODUCTION_NODE, _production(ctx))
    graph.add_edge(PRODUCTION_NODE, END)
    for step, following in zip(ORDER, ORDER[1:] + [None]):
        graph.add_conditional_edges(f"{step}_record", _after_record(step),
                                    {"end": END, "next": f"{following}_profile" if following else END,
                                     **({"production": PRODUCTION_NODE} if following is None else {})})
    # A breakpoint before every step but the first: the host decides which container goes on.
    return graph.compile(checkpointer=checkpointer,
                         interrupt_before=[f"{s}_profile" for s in ORDER[1:]] + [PRODUCTION_NODE])


# --- the SQLite file ---------------------------------------------------------------------------

@contextlib.contextmanager
def opened(ctx: Ctx, exclusive: bool = True):
    """The graph with its checkpointer, holding the file's lock (exclusive to update a run,
    shared to read): one container at a time changes the file."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    ctx.db_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ctx.db_path.with_suffix(".lock"), "a+") as lock:
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(lock, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise FlowError(f"another container has held {ctx.db_path} for {LOCK_WAIT_S}s") from None
                time.sleep(0.5)
        with SqliteSaver.from_conn_string(str(ctx.db_path)) as saver:
            yield build(ctx, saver), saver


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def pending_of(snapshot) -> dict | None:
    """The interrupt a run waits at: {"decision_id", "payload"}, or None."""
    for task in snapshot.tasks:
        for item in task.interrupts:
            return {"decision_id": item.id, "payload": item.value}
    return None


def describe(snapshot, run_id: str) -> dict:
    """Where a run stands, as the host needs it."""
    values = snapshot.values or {}
    out = {"run_id": run_id, "audit": values.get("audit") or [], "outcome": values.get("outcome")}
    if not snapshot.next:
        if not values:
            return out | {"status": "unknown"}
        return out | {"status": (values.get("outcome") or {}).get("status", "finished")}
    step = step_of(snapshot.next[0])
    pending = pending_of(snapshot)
    if pending:
        return out | {"status": "waiting_decision", "step": step, "identity": IDENTITY[step], "pending": pending}
    identity = NODE_IDENTITY.get(snapshot.next[0], IDENTITY[step])
    return out | {"status": "ready", "step": step, "identity": identity, "node": snapshot.next[0]}


# --- decisions ---------------------------------------------------------------------------------

def validate_decision(ctx: Ctx, state: dict, pending: dict, decision: dict) -> dict:
    """The decision as the graph will receive it, or DecisionRejected with every reason."""
    if not isinstance(decision, dict):
        raise DecisionRejected(["a decision is a JSON object"])
    payload, errors = pending["payload"], []
    if decision.get("decision_id") != pending["decision_id"]:
        errors.append(f"this decision answers {decision.get('decision_id')!r}, but the run waits for "
                      f"{pending['decision_id']!r} (step {payload['step']})")
    by = decision.get("by")
    if not isinstance(by, str) or not by.strip():
        errors.append("by: the name of the person deciding is required")
    option, shown = decision.get("option"), [o["option"] for o in payload["options"]]
    unsupported = option not in shown
    if unsupported:
        errors.append(f"unsupported request: {option!r} is not one of this step's options {shown}")
    note = decision.get("note")
    if note is not None and not isinstance(note, str):
        errors.append("note: text or nothing")
    if errors:
        raise DecisionRejected(errors, unsupported=unsupported)
    try:
        params = catalog.validate(option, decision.get("params") or {})
    except catalog.CatalogError as e:
        raise DecisionRejected([str(e)]) from None
    if option != "stop_run":
        problems = STEPS[payload["step"]].check(state, option, params, ctx)
        if problems:
            raise DecisionRejected(problems)
    return {"decision_id": pending["decision_id"], "option": option, "params": params.model_dump(),
            "by": by.strip(), "at": decision.get("at") or ctx.now(), "note": note,
            "rejected": list(decision.get("rejected") or []), "chat": list(decision.get("chat") or [])}


# --- entry points (pipeline/tasks.py) ----------------------------------------------------------

def _owner_check(ctx: Ctx, view: dict) -> None:
    if view["identity"] != ctx.identity:
        raise FlowError(f"run {view['run_id']} continues at step {view['step']}, which runs with the "
                        f"{view['identity']} identity, not {ctx.identity}")


def advance(ctx: Ctx, inputs: dict) -> dict:
    """Start a run, or continue it with a person's decision or after a breakpoint, running
    every node of this identity until the run needs a decision, another identity, or ends.

    inputs: {"run_id", "start": {"dataset", "trigger"}} for a new run (data identity);
            {"run_id", "decision": {...}} at a DECIDE stage; {"run_id"} otherwise. "host": what
            only the host can do, handed in (the serving image, before the release step).

    Safe to repeat: the host may resend what a container that outlived a stopped watcher
    already did. A decision for a pause the run is no longer at is refused without running
    anything ({"status": "rejected", "errors", "run": where the run stands}), and a
    continue with nothing for this identity to run returns where the run stands."""
    from langgraph.types import Command

    run_id = inputs["run_id"]
    config = _config(run_id)
    ctx.host = inputs.get("host")
    with opened(ctx) as (graph, _):
        view = describe(graph.get_state(config), run_id)
        if "start" in inputs:
            if view["status"] != "unknown":
                return view  # already started (the host repeats a start it did not see finish)
            if ctx.identity != IDENTITY[ORDER[0]]:
                raise FlowError(f"a run starts with the {IDENTITY[ORDER[0]]} identity")
            graph.invoke({"run_id": run_id, "trigger": inputs["start"]["trigger"],
                          "dataset": inputs["start"]["dataset"], "audit": []}, config, durability="sync")
        elif "decision" in inputs:
            decision = inputs["decision"]
            pending = view.get("pending") or {}
            if not isinstance(decision, dict) or decision.get("decision_id") != pending.get("decision_id"):
                where = f"waits for {pending['decision_id']!r} (step {view['step']})" if pending else \
                    f"waits for no decision ({view['status']})"
                answers = decision.get("decision_id") if isinstance(decision, dict) else None
                return {"status": "rejected", "run": view,
                        "errors": [f"this decision answers {answers!r}, but the run {where}"]}
            _owner_check(ctx, view)
            try:
                decision = validate_decision(ctx, graph.get_state(config).values, pending, decision)
            except DecisionRejected as e:
                return {"status": "rejected", "run": view, "errors": e.errors, "unsupported": e.unsupported}
            graph.invoke(Command(resume=decision), config, durability="sync")
        elif view["status"] == "ready" and view["identity"] == ctx.identity:
            graph.invoke(None, config, durability="sync")
        else:
            return view  # nothing for this identity to run now
        while True:  # go on while the next step is this identity's
            view = describe(graph.get_state(config), run_id)
            if view["status"] != "ready" or view["identity"] != ctx.identity:
                return view
            graph.invoke(None, config, durability="sync")


def check_decision(ctx: Ctx, inputs: dict) -> dict:
    """Validate a decision without changing the run: {"status": "valid", "decision"} or
    {"status": "rejected", "errors"}. Used by host/decide.py before it files a decision."""
    run_id = inputs["run_id"]
    with opened(ctx, exclusive=False) as (graph, _):
        snapshot = graph.get_state(_config(run_id))
        view = describe(snapshot, run_id)
        if view["status"] != "waiting_decision":
            return {"status": "rejected", "errors": [f"run {run_id} is not waiting for a decision ({view['status']})"]}
        _owner_check(ctx, view)
        try:
            decision = validate_decision(ctx, snapshot.values, view["pending"], inputs["decision"])
        except DecisionRejected as e:
            return {"status": "rejected", "errors": e.errors, "step": view["step"], "unsupported": e.unsupported}
        return {"status": "valid", "decision": decision, "step": view["step"]}


def chat(ctx: Ctx, inputs: dict) -> dict:
    """{"run_id", "question", "history": earlier turns} -> one chat turn with the agent at the
    run's pause (agents/recommend.py chat). Reads the run; changes nothing and runs nothing."""
    from agents.recommend import chat as chat_turn

    run_id = inputs["run_id"]
    with opened(ctx, exclusive=False) as (graph, _):
        snapshot = graph.get_state(_config(run_id))
        view = describe(snapshot, run_id)
        if view["status"] != "waiting_decision":
            raise FlowError(f"run {run_id} is not waiting for a decision ({view['status']})")
        _owner_check(ctx, view)
        state, step = snapshot.values, view["step"]
        current = state["current"]
        names = [o["option"] for o in current["options"]]
        turn = chat_turn(step, agent_context(step, state, current), inputs["question"],
                         list(inputs.get("history") or []), ctx.llm, validator(step, state, ctx, names),
                         facts=current["facts"])
    return turn | {"step": step, "decision_id": view["pending"]["decision_id"], "at": ctx.now()}


def status(ctx: Ctx, run_ids: list[str] | None = None) -> dict:
    """Where every run in the file stands (or the runs named). Needs no credentials."""
    with opened(ctx, exclusive=False) as (graph, saver):
        if run_ids is None:
            run_ids = sorted({c.config["configurable"]["thread_id"] for c in saver.list(None)})
        return {run_id: describe(graph.get_state(_config(run_id)), run_id) for run_id in run_ids}


def main() -> int:
    """python -m pipeline.flow status   (no credentials needed: reads the SQLite file only)"""
    import sys

    if sys.argv[1:] != ["status"]:
        print(main.__doc__, file=sys.stderr)
        return 2
    with contextlib.redirect_stdout(sys.stderr):
        result = status(Ctx(identity="status", s3=lambda: None, mlflow=lambda: None))
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
