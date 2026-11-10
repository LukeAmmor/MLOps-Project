"""The interface's pages (Block M): Runs, Decision (one run's pause) and History.

Everything shown comes from the run state the watcher publishes (tools/mailbox.py); everything
the person does becomes a write-once item in the mailbox: an upload, a decision, a custom
request, a chat turn. The watcher has each decision checked by the container of the step the
run waits at, as the command line does, so the interface cannot get a decision past the
catalog and data checks. The approver's name comes from the start form and goes into every
decision."""
import streamlit as st

from approval_ui import agent_chat, editor, store, view
from tools.mailbox import HEARTBEAT_LATE_S, MAX_UPLOAD_BYTES, STEPS, MailboxError   # the index: at least about every 60 s

PAGES = {"runs": "Runs", "pause": "Decision", "history": "History"}
REFRESH_S = 4          # the Decision and Runs pages look for news this often (None: never, in tests)
FOLLOWED_COLORS = {"yes": "green", "edited": "orange", "no": "blue", "no_recommendation": "gray", "custom": "violet"}


@st.cache_resource
def client():
    return store.client()


def go(page: str, run_id: str | None = None) -> None:
    """Button callback: runs before the next rerun, so it may set the sidebar's widgets."""
    st.session_state["page"] = page
    if run_id:
        st.session_state["run_id"] = run_id


def _age_s(stamp: str | None) -> float | None:
    from datetime import datetime, timezone

    if not stamp:
        return None
    then = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - then).total_seconds()


# --- shared pieces ------------------------------------------------------------------------------

def run_label(run: dict) -> str:
    return f"{run.get('name') or 'run'} · {run['run_id'][8:23]}" + (" · test" if run.get("is_test") else "")


def header(state: dict) -> None:
    start, status = state["start"], state["status"]
    st.title(f"{start.get('name') or state['run_id']}")
    st.caption(f"Run {state['run_id']} · started by {start.get('by') or 'unknown'} via {start.get('via') or '?'}"
               + (" · test run" if start.get("is_test") else ""))
    st.html(view.progress_html(status))
    st.markdown(f"**{view.status_line(status)}**")


SCROLL_TOP = """<script>
for (const wait of [0, 150, 500]) setTimeout(() => {
  const main = document.querySelector('[data-testid="stMain"]');
  if (main) main.scrollTo({top: 0, behavior: "instant"});
}, wait);
</script>"""


def scroll_to_top(*where) -> None:
    """Back to the top when what is shown changes (a page, a run, a new pause): Streamlit reuses
    the page and keeps its scroll position. Once per change, so a refresh never moves the page.
    In the sidebar: it shows nothing, and takes no room above the content."""
    if st.session_state.get("scrolled_for") != where:
        st.session_state["scrolled_for"] = where
        st.sidebar.html(SCROLL_TOP, unsafe_allow_javascript=True)


def working_panel(step: str | None, message: str, since: str | None = None) -> None:
    """What the page shows while the run works, in place of the decision forms: what was
    sent, what is happening now, a spinner, and how long it has been."""
    with st.status(f"Working: {view.title(step)}" if step else "Working…", state="running", expanded=True):
        st.markdown(f"**{message}**")
        if view.WORKING.get(step):
            st.markdown(view.WORKING[step])
        st.caption("Nothing to do here for now: this page changes by itself when the run needs you."
                   + (f" Started {since[11:19]} UTC." if since else ""))


def _watch(run_id: str | None, published_at: str | None) -> None:
    """Rerun the page when the watcher publishes news about what is shown."""
    if REFRESH_S is None:
        return

    @st.fragment(run_every=REFRESH_S)
    def watch():
        s3 = client()
        latest = (store.state(s3, run_id) or {}) if run_id else store.index(s3)
        if latest.get("published_at") != published_at:
            st.rerun()

    watch()


# --- page 1: runs ---------------------------------------------------------------------------------

def start_form(s3) -> None:
    with st.form("start", clear_on_submit=True):
        st.subheader("Start a new run")
        file = st.file_uploader("CSV file (classification or regression, up to 50 MB)", type=["csv"])
        by = st.text_input("Approver name", value=st.session_state.get("approver", ""),
                           help="Recorded with every decision of this run")
        test = st.checkbox("Test run (left out of the analysis of the audit log)")
        sent = st.form_submit_button("Upload and start", type="primary")
    if not sent:
        return
    if file is None or not by.strip():
        st.error("Choose a CSV file and enter the approver's name.")
        return
    data = file.getvalue()
    if len(data) > MAX_UPLOAD_BYTES:
        st.error(f"The file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
        return
    try:
        request = store.upload(s3, data, file.name, by.strip(), test)
    except MailboxError as e:
        st.error(f"Upload refused: {e}")
        return
    st.session_state["approver"] = by.strip()
    st.session_state.setdefault("uploads", []).append(request["upload_id"])
    st.success(f"Uploaded {file.name} ({len(data):,} bytes) as {request['upload_id']}. The watcher starts the "
               "run; it appears below within a few seconds.")


def runs_page(s3, index: dict) -> None:
    st.title("Runs")
    st.caption("The same pipeline for any tabular CSV: eight steps, each with deterministic facts, the agent's "
               "options, and a person's decision. Nothing runs past a step without the approver.")
    start_form(s3)
    mine = st.session_state.get("uploads", [])
    for upload_id in mine:
        handled = index.get("uploads", {}).get(upload_id)
        if not handled:
            st.info(f"{upload_id}: uploaded, waiting for the watcher.")
        elif handled["status"] == "refused":
            st.error(f"{upload_id} ({handled.get('name')}): not started: {'; '.join(handled.get('errors') or [])}")
    st.subheader(f"Runs ({len(index['runs'])})")
    if not index["runs"]:
        st.info("No run yet: upload a CSV above.")
    for run in index["runs"]:
        status = run["status"]
        with st.container(border=True):
            left, middle, right = st.columns([3, 6, 2])
            left.markdown(f"**{run.get('name') or run['run_id']}**")
            left.caption(f"{run['run_id']}\n\nstarted by {run.get('by') or '?'}" + (" · test run" if run.get("is_test")
                                                                                     else ""))
            middle.markdown(f"**{view.status_line(status)}**")
            middle.html(view.progress_html(status))
            if status["code"] == "paused":
                right.button("Decide", key=f"decide-{run['run_id']}", type="primary", on_click=go,
                             args=("pause", run["run_id"]), width="stretch")
            right.button("History", key=f"history-{run['run_id']}", on_click=go, args=("history", run["run_id"]),
                         width="stretch")
    _watch(None, index.get("published_at"))


# --- page 2: a pause ------------------------------------------------------------------------------

ROW_PX, HEADER_PX, MAX_ROWS_SHOWN = 35, 38, 30


def cards(title: str, items: list[dict]) -> None:
    if items:
        st.markdown(f"**{title}**")
        st.html(view.cards_html(items))


def table(title: str, rows: list[dict], caption: str | None = None) -> None:
    """A titled table showing every row (up to 30, then it scrolls)."""
    if rows:
        st.markdown(f"**{title}**")
        st.dataframe(rows, hide_index=True, width="stretch",
                     height=min(len(rows), MAX_ROWS_SHOWN) * ROW_PX + HEADER_PX)
        if caption:
            st.caption(caption)


def facts_section(payload: dict) -> None:
    facts = payload.get("facts") or {}
    if "passed" in facts:
        (st.success if facts["passed"] else st.error)(
            "The quality gate PASSED." if facts["passed"] else
            "The quality gate FAILED: it is a hard floor, registration is not offered.")
        table("Gate rules", view.rule_rows(facts))
    table("Key facts", view.key_facts(facts))
    issues = facts.get("issues") or []
    if issues:
        icons = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "🔵"}
        st.markdown("**Issues found** (most important first)")
        st.markdown("\n".join(f"- {icons.get(i.get('severity'), '')} {i['message']}" for i in issues[:12])
                    + (f"\n- … and {len(issues) - 12} more" if len(issues) > 12 else ""))
    table("Target candidates (the profiler's guess, best first)", view.candidate_rows(facts))
    columns = view.column_rows(facts)
    table(f"Columns ({len(columns)})", columns,
          f"{facts['columns_not_listed']} more columns not listed" if facts.get("columns_not_listed") else None)
    table("Missing values by kind, and the fill strategies allowed", view.missing_rows(facts))
    table("Rows for each test share (exact, computed with the run's seed)", view.split_rows(facts))
    cards("Test metrics", view.metric_cards(facts))
    cards("Checks", view.check_cards(facts))
    with st.expander("The facts exactly as the agent read them"):
        st.code(payload.get("summary") or "", language=None, wrap_lines=True)


def _locked(state: dict, did: str) -> str | None:
    """Why no new decision can be sent now, or None."""
    if state.get("decision_filed"):
        filed = state["decision_filed"]
        return f"Your decision is accepted and being applied: {filed['option'].replace('_', ' ')} ({filed['by']})."
    sent = st.session_state.get(f"sent-{did}")
    if sent and sent["kind"] == "decision":
        handled = {h["key"]: h for h in state.get("handled") or []}.get(sent["key"])
        if not handled:
            return f"Sent: {sent['option'].replace('_', ' ')}. The step's container is checking it against the catalog " \
                   "and the data…"
    return None


EXPLAIN_STEPS = ("train", "gate", "registry", "release", "promote")


def send(s3, state: dict, payload: dict, did: str, by: str, kind: str, **fields) -> bool:
    item = {"kind": kind, "run_id": state["run_id"], "decision_id": did, "step": payload["step"], "by": by} | fields
    try:
        key = store.send(s3, item)
    except MailboxError as e:
        st.error(f"Not sent: {e}")
        return False
    st.session_state[f"sent-{did}"] = {"kind": kind, "key": key, "option": fields.get("option")}
    return True


def decide(s3, state, payload, did, by, option, params, note=None) -> None:
    problems = editor.local_check(option, params)
    if problems:
        st.error("Not sent, the catalog refuses these parameters: " + "; ".join(problems))
        return
    if send(s3, state, payload, did, by, "decision", option=option, params=params, note=note or None):
        st.rerun()   # the page turns into the working screen at once


def prefill(did: str, option: str, params: dict) -> None:
    """Button callback: load an option into the editor."""
    version = st.session_state.get(f"{did}-version", 0) + 1
    st.session_state[f"{did}-version"] = version
    st.session_state[f"{did}-prefill"] = {"option": option, "params": params}
    st.session_state[f"{did}-option"] = option


def option_card(s3, state, payload, did, by, rank, option, locked) -> None:
    flag = view.leakage_flag_for(payload["recommendation"].get("leakage_flags"), rank)
    with st.container(border=True):
        st.markdown(f"**Option {rank} · {option['option'].replace('_', ' ')}**")
        if flag:
            st.warning(f"**Check this option:** it {flag['message']} (flagged as suspected leakage in the facts). "
                       "A warning, not a refusal: you decide.")
        st.markdown(option["reason"])
        st.markdown("\n".join(f"- {line}" for line in view.params_lines(option["option"], option["params"])))
        first, second = st.columns(2)
        if first.button(f"Choose option {rank}", key=f"{did}-choose-{rank}", type="primary" if rank == 1 else
                        "secondary", disabled=bool(locked), width="stretch"):
            decide(s3, state, payload, did, by, option["option"], option["params"])
        second.button(f"Edit option {rank}", key=f"{did}-edit-{rank}", on_click=prefill,
                      args=(did, option["option"], option["params"]), width="stretch")


def recommendation_section(s3, state, payload, did, by, locked) -> None:
    rec, agent = payload["recommendation"], payload.get("agent") or {}
    if rec["source"] == "fail_safe":
        st.warning(f"No recommendation from the agent ({rec['fallback_reason']}). Every catalog option of this "
                   "step is below, unranked: you decide.")
        return
    st.info(rec["analysis"] or "")
    latency = f"{agent['latency_s']:.1f} s" if isinstance(agent.get("latency_s"), (int, float)) else "time unknown"
    st.caption(f"Agent {agent.get('model') or ''} · {latency} · it reads only the facts above and proposes catalog "
               "options; it runs nothing.")
    if rec.get("number_flags"):
        st.warning("**Numbers to check** (not found in the facts the agent was given):\n"
                   + "\n".join(f"- {view.flag_text(f)}" for f in rec["number_flags"]))
    if rec.get("retry"):
        st.caption(f"The agent's first options were refused ({rec['retry']['reason']}); it was sent the reasons and "
                   "answered again, once.")
    for rank, option in enumerate(rec["ranked"], 1):
        option_card(s3, state, payload, did, by, rank, option, locked)
    if rec.get("dropped"):
        with st.expander(f"Options the agent proposed that the catalog refused ({len(rec['dropped'])})"):
            for d in rec["dropped"]:
                st.markdown(f"- **{d.get('option')}**: {'; '.join(d['errors'])}")


def confirm_section(s3, state, payload, did, by, locked) -> None:
    """Explaining steps: go on with the step's option(s), or stop. An option that needs a reason
    (reject_promotion) gets a box for it, and its button stays off until the reason is written."""
    main = [o for o in payload["options"] if o["option"] != "stop_run"]
    if not main:
        st.error("This step offers no way forward: stop the run below (tab Stop the run).")
    for option in main:
        name, needs_reason = option["option"], "reason" in payload["parameters"][option["option"]].get("required", [])
        st.markdown(f"**{name.replace('_', ' ')}**: {option['description']}")
        reason = st.text_input("Why?", key=f"{did}-{name}-reason").strip() if needs_reason else ""
        if st.button(f"Confirm: {name.replace('_', ' ')}", key=f"{did}-confirm-{name}", type="primary",
                     disabled=bool(locked) or (needs_reason and not reason)):
            decide(s3, state, payload, did, by, name, {"reason": reason} if needs_reason else {})


def catalog_tab(payload: dict) -> None:
    from agents.recommend import render_tool
    from pipeline import catalog

    st.caption("Every option of this step, and the tools a cleaning plan may use: the agent may only recommend "
               "these, and only these can run.")
    st.markdown("**Options**")
    st.code("\n".join(render_tool(catalog.describe(o["option"])) for o in payload["options"]), language=None)
    if payload.get("tools"):
        st.markdown("**Tools a cleaning plan may list**")
        st.code("\n".join(render_tool(t) for t in payload["tools"]), language=None)


def decision_section(s3, state, payload, did, by, locked, editable=True) -> None:
    columns = [c["name"] for c in (payload.get("facts") or {}).get("columns") or []]
    can_stop = any(o["option"] == "stop_run" for o in payload["options"])
    tabs = st.tabs((["Edit or pick another option"] if editable else []) + ["Full catalog", "Custom request"]
                   + (["Stop the run"] if can_stop else []))
    full, custom = tabs[int(editable)], tabs[int(editable) + 1]
    if editable:
        with tabs[0]:
            edit_tab(s3, state, payload, did, by, locked, columns)
    with full:
        catalog_tab(payload)
    with custom:
        st.caption("Ask for something in your own words. No catalog option does it, so it is logged as an "
                   "unsupported request in the audit record and never executed; the run stays paused.")
        request = st.text_area("Your request", key=f"{did}-custom")
        if st.button("Log this request", key=f"{did}-custom-send", disabled=not request.strip()):
            if send(s3, state, payload, did, by, "custom", request=request.strip()):
                st.success("Logged as an unsupported request (not executed).")
    if can_stop:
        with tabs[-1]:
            reason = st.text_input("Why stop the run here?", key=f"{did}-stop-reason")
            if st.button("Stop the run", key=f"{did}-stop", disabled=bool(locked) or not reason.strip()):
                decide(s3, state, payload, did, by, "stop_run", {"reason": reason.strip()})


def edit_tab(s3, state, payload, did, by, locked, columns) -> None:
    names = [o["option"] for o in payload["options"] if o["option"] != "stop_run"]
    if names:
        filled = st.session_state.get(f"{did}-prefill") or {}
        ranked = payload["recommendation"]["ranked"]
        if f"{did}-option" not in st.session_state:
            st.session_state[f"{did}-option"] = filled.get("option") or (ranked[0]["option"] if ranked else
                                                                         names[0])
        option = st.selectbox("Option", names, key=f"{did}-option")
        initial = filled.get("params") if filled.get("option") == option else (
            next((o["params"] for o in ranked if o["option"] == option), None))
        version = st.session_state.get(f"{did}-version", 0)
        params, errors = editor.editor(option, payload["parameters"][option], initial,
                                       f"{did}-{option}-v{version}", columns)
        note = st.text_input("Note (optional, kept with the decision)", key=f"{did}-note")
        for error in errors:
            st.error(error)
        if st.button("Send this decision", key=f"{did}-send", type="primary", disabled=bool(locked or errors)):
            decide(s3, state, payload, did, by, option, params, note)
    else:
        st.info("Only stopping is possible at this step.")


def chat_section(s3, state, payload, did, by) -> None:
    published = [t for t in state.get("chat") or [] if t.get("decision_id") == did]
    pending = [t for t in st.session_state.get(f"{did}-chat-turns", [])
               if t["at"] not in {p.get("at") for p in published}]
    turns = published + pending
    st.caption("Ask why, compare options, or ask for a different ranking. The agent answers from the same facts; "
               "it can re-rank catalog options but never executes anything. The chat is kept in the audit record.")
    for i, turn in enumerate(turns):
        with st.chat_message("user"):
            st.markdown(f"**{turn.get('by') or by}:** {turn['question']}")
        with st.chat_message("assistant"):
            if turn.get("error"):
                st.warning(f"The agent could not answer: {turn['error']}")
                continue
            st.markdown(turn.get("answer") or "")
            if turn.get("answered_in_text"):
                st.caption("Answered in plain text, without the structured format: no options came with it.")
            for rank, option in enumerate(turn.get("options") or [], 1):
                st.markdown(f"{rank}. **{option['option'].replace('_', ' ')}** — {option['reason']}")
                if flag := view.leakage_flag_for(turn.get("leakage_flags"), rank):
                    st.warning(f"**Check this option:** it {flag['message']} (flagged as suspected leakage).")
                st.button(f"Load chat option {rank} into the editor", key=f"{did}-chat-{i}-{rank}", on_click=prefill,
                          args=(did, option["option"], option["params"]))
            if turn.get("number_flags"):
                st.warning("Numbers to check:\n" + "\n".join(f"- {view.flag_text(f)}" for f in turn["number_flags"]))
    with st.container():   # nested: shown here, not pinned to the bottom (which scrolls the page down)
        question = st.chat_input("Ask the agent about this step", key=f"{did}-ask")
    if question:
        with st.spinner("The agent is answering…"):
            turn = agent_chat.ask(state["view"], question, turns)
        if send(s3, state, payload, did, by, "chat", turn=turn):
            st.session_state.setdefault(f"{did}-chat-turns", []).append(turn | {"by": by})
            st.rerun()


def refusals(state: dict, did: str) -> None:
    for attempt in state.get("rejected") or []:
        if attempt.get("followed_agent") == "custom" and attempt.get("request"):
            st.info(f"Logged, not executed ({attempt['by']}): “{attempt['request']}”: no catalog option does this.")
        else:
            st.error(f"**Decision refused** ({attempt.get('by')}, {attempt.get('option')}): "
                     + "; ".join(attempt["errors"]) + ". The run stays paused: decide again.")
    for handled in state.get("handled") or []:   # refusals before the check (refusals by it are above)
        if handled.get("decision_id") == did and handled["status"] in ("not_filed", "stale"):
            st.error(f"**Not filed** ({handled.get('by')}): " + "; ".join(handled.get("errors") or []))


def pause_page(s3, run_id: str | None) -> None:
    if not run_id:
        st.info("No run selected: start one on the Runs page.")
        return
    state = store.state(s3, run_id)
    if not state:
        st.info("The watcher has not published this run yet.")
        return
    header(state)
    status, current = state["status"], state["view"] or {}
    if status["code"] in ("finished", "stopped", "failed"):
        scroll_to_top("pause", run_id, status["code"])
        st.info("This run waits for no decision. Its story is on the History page.")
        st.button("Open the history", on_click=go, args=("history", run_id))
        _watch(run_id, state.get("published_at"))
        return
    if status["code"] != "paused" and not state.get("decision_filed"):
        scroll_to_top("pause", run_id, "working")
        working_panel(status.get("step"), "The run is working on the next step.")
        _watch(run_id, state.get("published_at"))
        return
    payload, did = current["pending"]["payload"], current["pending"]["decision_id"]
    step = payload["step"]
    scroll_to_top("pause", run_id, did)
    locked = _locked(state, did)
    if locked:
        working_panel(step, locked, (state.get("decision_filed") or {}).get("at"))
        _watch(run_id, state.get("published_at"))
        return
    by = (st.session_state.get("approver_override") or "").strip() or state["start"].get("by") or ""
    st.subheader(f"Step {view.step_number(step)} of {len(STEPS)} · {view.title(step)}")
    st.markdown(f"*{view.question(step, payload.get('facts'))}*")
    refusals(state, did)
    st.header("1 · What the data says", anchor="facts")
    facts_section(payload)
    blocked = locked or (None if by else "no approver name")
    st.header("2 · What the agent says", anchor="agent")
    recommendation_section(s3, state, payload, did, by, blocked)
    st.header("3 · Your decision", anchor="decision")
    st.markdown(f"Deciding as **{by or '— enter a name in the sidebar —'}** (the approver named when the run "
                "was started, unless someone else is named in the sidebar)")
    if step in EXPLAIN_STEPS:
        confirm_section(s3, state, payload, did, by, blocked)
    decision_section(s3, state, payload, did, by, blocked, editable=step not in EXPLAIN_STEPS)
    st.header("4 · Ask the agent", anchor="chat")
    chat_section(s3, state, payload, did, by)
    _watch(run_id, state.get("published_at"))


# --- page 3: history ------------------------------------------------------------------------------

def history_page(s3, run_id: str | None) -> None:
    if not run_id:
        st.info("No run selected.")
        return
    state = store.state(s3, run_id)
    if not state:
        st.info("The watcher has not published this run yet.")
        return
    header(state)
    records = (state["view"] or {}).get("audit") or []
    st.caption("Every pause of the run, in order: what the agent proposed, what the person chose, and what "
               "happened. The same records are in the write-once audit log and in MLflow.")
    if not records:
        st.info("No decision recorded yet.")
    for record in records:
        rec, decision = record["recommendation"], record["decision"]
        with st.container(border=True):
            st.subheader(f"{record['seq']} · {view.title(record['step'])}", anchor=record["step"])
            st.caption(f"decided {decision['at'][:19].replace('T', ' ')} UTC · step run by the {record['identity']} "
                       "identity")
            st.markdown(f"**Question.** {view.QUESTIONS.get(record['step'], '')}")
            st.markdown(f"**Agent.** {view.agent_sentence(record)}")
            if rec.get("analysis"):
                st.markdown(f"> {rec['analysis']}")
            for rank, option in enumerate(rec["ranked"], 1):
                st.markdown(f"{rank}. **{option['option'].replace('_', ' ')}** — {option['reason']}")
                if flag := view.leakage_flag_for(rec.get("leakage_flags"), rank):
                    st.markdown(f"   :orange[⚠ it {flag['message']}]")
            color = FOLLOWED_COLORS.get(record.get("followed_agent"), "gray")
            st.markdown(f"**Decision.** :{color}[{view.choice_sentence(record)}]")
            st.markdown("\n".join(f"- {line}" for line in view.params_lines(decision["option"], decision["params"])))
            if decision.get("note"):
                st.markdown(f"*Note:* {decision['note']}")
            for attempt in record.get("rejected") or []:
                if attempt.get("followed_agent") == "custom":
                    st.markdown(f"- :violet[Asked, not executed]: “{attempt.get('request')}” — no catalog option "
                                "does this")
                else:
                    st.markdown(f"- :red[Refused before]: {attempt.get('option')} — " + "; ".join(attempt["errors"]))
            if record.get("chat"):
                turns = len(record["chat"])
                with st.expander(f"Chat with the agent ({turns} turn{'s' if turns != 1 else ''})"):
                    for turn in record["chat"]:
                        st.markdown(f"**{turn.get('by')}:** {turn['question']}")
                        st.markdown(f"**Agent:** {turn.get('answer') or turn.get('error')}")
            st.html(view.cards_html([view.result_card(record)]))
    status = state["status"]
    if status["code"] == "paused":
        st.info(f"Now waiting at step {view.step_number(status['step'])}, {view.title(status['step'])}.")
        st.button("Decide", type="primary", on_click=go, args=("pause", run_id))
    elif status["code"] in ("finished", "stopped", "failed"):
        (st.error if status["code"] == "failed" else st.success)(view.status_line(status))
    _watch(run_id, state.get("published_at"))


# --- the app ------------------------------------------------------------------------------------

def main() -> None:
    s3 = client()
    index = store.index(s3)
    run_ids = [r["run_id"] for r in index["runs"]]
    query = st.query_params
    st.session_state.setdefault("page", query.get("page") if query.get("page") in PAGES else "runs")
    if st.session_state.get("run_id") not in run_ids:
        wanted = query.get("run")
        st.session_state["run_id"] = wanted if wanted in run_ids else (run_ids[0] if run_ids else None)
    with st.sidebar:
        st.markdown("## Human in the loop")
        st.radio("Page", list(PAGES), format_func=PAGES.get, key="page")
        if run_ids:
            labels = {r["run_id"]: run_label(r) for r in index["runs"]}
            st.selectbox("Run", run_ids, key="run_id", format_func=labels.get)
        st.text_input("Someone else decides? Their name", key="approver_override",
                      help="By default the approver named in the start form decides.")
        age = _age_s(index.get("published_at"))
        if age is None:
            st.warning("No news from the watcher yet: start it with `python -m host.watcher --interface`.")
        elif age > HEARTBEAT_LATE_S:
            st.warning(f"Last news from the watcher {int(age)} s ago: is it running with --interface?")
        else:
            st.caption(f"Watcher: last news {int(age)} s ago.")
    page, run_id = st.session_state["page"], st.session_state.get("run_id")
    st.query_params.update({"page": page, **({"run": run_id} if run_id else {})})
    if page != "pause":   # the Decision page does it itself: a new pause counts as a change too
        scroll_to_top(page, run_id)
    if page == "runs":
        runs_page(s3, index)
    elif page == "pause":
        pause_page(s3, run_id)
    else:
        history_page(s3, run_id)
