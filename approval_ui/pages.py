"""The interface's pages (Block M): Runs, Decision (one run's pause) and History.

Everything shown comes from the run state the watcher publishes (tools/mailbox.py); everything
the person does becomes a write-once item in the mailbox: an upload, a decision, a custom
request, a chat turn. The watcher has each decision checked by the container of the step the
run waits at, as the command line does, so the interface cannot get a decision past the
catalog and data checks. The approver's name comes from the start form and goes into every
decision."""
import pandas as pd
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


def step_bar(status: dict) -> None:
    """The nine steps as badges: numbered, done steps checked, the current one highlighted."""
    with st.container(horizontal=True, gap="small"):
        for badge in view.step_badges(status):
            st.badge(badge["label"], icon=badge["icon"], color=badge["color"])


def header(state: dict, applying: bool = False) -> None:
    """The run's name, who started it, the step bar and where it stands. applying: a decision was
    just sent from this page, before the watcher's next news says so."""
    start, status = state["start"], state["status"]
    if applying and status["code"] == "paused":
        status = status | {"code": "running", "text": f"applying your decision at step {status['step']}"}
    st.title(f"{start.get('name') or state['run_id']}")
    st.caption(f"Run {state['run_id']} · started by {start.get('by') or 'unknown'} via {start.get('via') or '?'}"
               + (" · test run" if start.get("is_test") else ""))
    step_bar(status)
    st.markdown(f"**{view.status_line(status)}**")


def toast_pending() -> None:
    """A toast queued before a rerun (a decision sent, a question asked) shows on the next run."""
    message = st.session_state.pop("toast", None)
    if message:
        st.toast(message[0], icon=message[1])


def queue_toast(message: str, icon: str = ":material/send:") -> None:
    st.session_state["toast"] = (message, icon)


def announce_new_pause(run_id: str, did: str, step: str) -> None:
    """A toast when the page moves on to a new pause by itself (after the working screen)."""
    seen = st.session_state.setdefault("pauses_seen", {})
    if seen.get(run_id) not in (None, did):
        st.toast(f"Step {view.step_number(step)} · {view.title(step)} is ready for your decision",
                 icon=":material/notifications_active:")
    seen[run_id] = did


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


def working_panel(step: str | None, message: str, since: str | None = None, option: str | None = None,
                  facts: dict | None = None) -> None:
    """What the page shows while the run works, in place of the decision forms: what was
    sent, what is happening now and what comes next, a spinner, and how long it has been. It
    turns into the next pause by itself."""
    label = f"Step {view.step_number(step)} · {view.title(step)}: working" if step else "Starting the run"
    box = st.status(label, state="running", expanded=True)   # no with-block: leaving one marks it complete
    box.markdown(f"**{message}**")
    lines = view.working_lines(step, option, facts) if step else [
        "Reading the file, inferring each column's type and profiling it.",
        "Then the agent analyses the columns and proposes a target."]
    box.markdown("\n".join(f"- {line}" for line in lines))
    box.caption("Nothing to do here for now: this page moves to the next decision by itself."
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

def start_form(s3, index: dict) -> None:
    with st.form("start", clear_on_submit=True):
        st.subheader("Start a new run")
        file = st.file_uploader("CSV file (classification or regression, up to 50 MB)", type=["csv"])
        by = st.text_input("Approver name", value=st.session_state.get("approver") or view.last_approver(index),
                           help="Recorded with every decision of this run. Filled in with the approver of the "
                                "latest run that is not a test run, so the name is written the same way.")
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
    st.caption("The same pipeline for any tabular CSV: nine steps, each with deterministic facts, the agent's "
               "options, and a person's decision. Nothing runs past a step without the approver.")
    start_form(s3, index)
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
            with middle:
                step_bar(status)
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


def metric_row(cards: list[dict]) -> None:
    """Headline numbers as Streamlit metric cards, up to four in a row."""
    for i in range(0, len(cards), 4):
        row = cards[i:i + 4]
        for column, card in zip(st.columns(4), row):
            column.metric(card["label"], card["value"], help=card.get("help"), border=True)


def comparison_row(rows: list[dict], title: str | None = None, against: str = "baseline") -> None:
    """Test metrics, each with the Dummy baseline (or the production model) beside it (the delta is
    model minus the other; green when the model is better, also for the metrics where lower is better)."""
    if not rows:
        return
    if title:
        st.markdown(f"**{title}**")
    for column, row in zip(st.columns(max(len(rows), 3)), rows):
        delta = None if row["delta"] is None else f"{row['delta']:+.4g} vs {against} {row['baseline']:.4g}"
        column.metric(row["label"], f"{row['model']:.4g}", delta=delta, border=True,
                      delta_color="inverse" if row["lower_is_better"] else "normal",
                      help="Lower is better." if row["lower_is_better"] else "Higher is better.")


def badges_line(label: str, color: str, columns: list[str], limit: int = 12) -> None:
    shown = ", ".join(columns[:limit]) + (f" and {len(columns) - limit} more" if len(columns) > limit else "")
    st.markdown(f":{color}-badge[{label}] {shown}")


def charts(facts: dict) -> None:
    """Missing values per column, and the target's classes (or a regression target's spread),
    side by side from the left."""
    missing, classes = view.missing_chart_rows(facts), view.class_chart_rows(facts)
    spread = view.target_distribution_cards(facts)
    target = (facts.get("target") or {}).get("column")
    shown = []
    if facts.get("columns"):
        shown.append("missing")
    if classes or spread:
        shown.append("target")
    for name, column in zip(shown, st.columns(2) if shown else []):
        with column:
            if name == "missing":
                st.markdown("**Missing values per column**")
                if missing:
                    st.bar_chart(pd.DataFrame(missing[:20]), x="column", y="missing %", horizontal=True,
                                 height=max(140, 28 * min(len(missing), 20)), color="#0F766E")
                    if len(missing) > 20:
                        st.caption(f"{len(missing) - 20} more columns with missing values, in the table of all columns.")
                else:
                    st.success("No missing values in any column.", icon=":material/check_circle:")
            elif classes:
                st.markdown(f"**Class balance{f' of {target}' if target else ''}**")
                st.bar_chart(pd.DataFrame(classes), x="class", y="rows", height=220, color="#D97706")
            else:
                st.markdown(f"**Values of {target}**")
                for card_column, card in zip(st.columns(len(spread)), spread):
                    card_column.metric(card["label"], card["value"], border=True)


def column_badges(facts: dict) -> None:
    kinds = view.kind_counts(facts)
    if kinds:
        st.markdown("**Column kinds** " + " ".join(f":{k['color']}-badge[{k['kind']} {k['count']}]" for k in kinds))
    groups = view.flag_groups(facts)
    if groups:
        st.markdown("**Columns to look at**")
        for group in groups:
            badges_line(group["label"], group["color"], group["columns"])


def gate_rules(facts: dict) -> None:
    (st.success if facts["passed"] else st.error)(
        "The quality gate PASSED." if facts["passed"] else
        "The quality gate FAILED: it is a hard floor, registration is not offered.",
        icon=":material/verified:" if facts["passed"] else ":material/block:")
    inner = facts.get("facts") or {}
    if isinstance(inner.get("model_score"), (int, float)) and isinstance(inner.get("baseline_score"), (int, float)):
        comparison_row(view.metric_comparison({inner["metric"]: inner["model_score"]},
                                              {inner["metric"]: inner["baseline_score"]}),
                       f"Main metric against the {inner.get('baseline_model') or 'Dummy'} baseline")
    production = view.production_comparison(inner)
    if production:
        comparison_row(*production, against="production")
    st.markdown("**Gate rules**")
    colors = {"passed": "green", "FAILED": "red", "off": "gray", "not applicable": "gray"}
    for rule in view.rule_rows(facts):
        st.markdown(f":{colors.get(rule['verdict'], 'gray')}-badge[{rule['verdict']}] **{rule['rule']}**: "
                    f"{rule['detail'] or ''}")
    robustness, drift = view.robustness_rows(inner.get("robustness")), view.drift_rows(inner.get("target_drift"))
    if not (robustness or drift):
        return
    left, right = st.columns(2)
    if robustness:
        with left:
            st.markdown("**Robustness (test rows perturbed, seed 2026)**")
            st.dataframe(pd.DataFrame(robustness), hide_index=True, width="stretch")
    if drift:
        with right:
            measured = inner["target_drift"]
            st.markdown(f"**Target drift against production: {measured['method']} {measured['score']}**")
            st.dataframe(pd.DataFrame(drift), hide_index=True, width="stretch")
            st.caption(f"Training rows of this run ({measured.get('current_rows')}) and of production model "
                       f"{measured['reference_run']} ({measured.get('reference_rows')}).")


def training_result(summary: dict | None, heading: bool = True) -> None:
    """The train step's result: metrics beside the baseline, per-group metrics as a bar chart when a
    sensitive attribute was chosen, and the confusion matrix of the test rows."""
    if not summary:
        return
    if heading:
        st.markdown("#### Training result")
    comparison_row(view.metric_comparison(summary.get("metrics"), summary.get("baseline")),
                   "Test metrics, the model against its Dummy baseline")
    groups, matrix = view.group_chart_rows(summary.get("groups")), view.confusion_rows(summary.get("confusion"))
    if not (groups or matrix):
        return
    left, right = st.columns(2)
    if groups:
        with left:
            gap = summary.get("gap") or {}
            st.markdown("**Metrics per group of the sensitive attribute**")
            st.bar_chart(pd.DataFrame(groups), x="metric", y="value", color="group", stack=False, horizontal=True,
                         height=60 + 34 * len(groups))
            if gap:
                st.caption("Gap (best group minus worst): " + ", ".join(
                    f"{view.METRIC_WORDS.get(k, k)} {v}" for k, v in gap.items() if v is not None))
    if matrix:
        with right:
            st.markdown("**Confusion matrix (test rows)**")
            st.dataframe(pd.DataFrame(matrix), hide_index=True, width="stretch")
            st.caption("Rows: the true class; columns: the class the model predicted.")


SUMMARY_STEPS = ("ingest", "cleaning", "split")   # their key facts are in the cards and charts


def facts_section(payload: dict, audit: list[dict] | None = None) -> None:
    facts, step = payload.get("facts") or {}, payload["step"]
    if "passed" in facts:
        gate_rules(facts)
    target = facts.get("target") or {}
    if target.get("column"):   # a long name does not fit a metric card
        st.markdown(f"**Target:** {target['column']} ({target.get('task_type')})")
    metric_row(view.overview_cards(facts))
    if step in ("gate", "registry", "release", "promote"):
        training_result(view.train_result(audit))
    elif isinstance(facts.get("metrics"), dict):
        comparison_row(view.metric_comparison(facts["metrics"], None), "Test metrics")
    cards("Checks", view.check_cards(facts))
    charts(facts)
    column_badges(facts)
    issues = facts.get("issues") or []
    if issues:
        icons = {"high": "🔴", "medium": "🟠", "low": "🟡", "info": "🔵"}
        st.markdown("**Issues found** (most important first)")
        st.markdown("\n".join(f"- {icons.get(i.get('severity'), '')} {i['message']}" for i in issues[:12])
                    + (f"\n- … and {len(issues) - 12} more" if len(issues) > 12 else ""))
    table("Target candidates (the profiler's guess, best first)", view.candidate_rows(facts))
    table("Missing values by kind, and the fill strategies allowed", view.missing_rows(facts))
    table("Rows for each test share (exact, computed with the run's seed)", view.split_rows(facts))
    facts_table = view.key_facts(facts)
    if step in SUMMARY_STEPS:
        with st.expander(f"All key facts as a table ({len(facts_table)})"):
            table("Key facts", facts_table)
    else:
        table("Key facts", facts_table)
    columns = view.column_rows(facts)
    if columns:
        with st.expander(f"All columns ({len(columns)}): kind, missing values, distinct values, flags"):
            table(f"Columns ({len(columns)})", columns,
                  f"{facts['columns_not_listed']} more columns not listed" if facts.get("columns_not_listed") else None)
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
        queue_toast(f"Decision sent: {view.option_title(option, params, payload.get('facts'))}. "
                    "The step's container checks it.")
        st.rerun()   # the page turns into the working screen at once


def prefill(did: str, option: str, params: dict, rank: int | None = None, source: str = "agent") -> None:
    """Button callback: load an option into the editor, say which one is being edited, and have
    the page scroll to the editor."""
    version = st.session_state.get(f"{did}-version", 0) + 1
    st.session_state[f"{did}-version"] = version
    st.session_state[f"{did}-prefill"] = {"option": option, "params": params}
    st.session_state[f"{did}-option"] = option
    st.session_state[f"{did}-editing"] = {"rank": rank, "source": source, "option": option, "params": params}
    st.session_state[f"{did}-scroll-editor"] = True


def stop_editing(did: str, top: str) -> None:
    """Button callback: close the editor; it opens again on the agent's top option."""
    for key in (f"{did}-editing", f"{did}-prefill"):
        st.session_state.pop(key, None)
    st.session_state[f"{did}-version"] = st.session_state.get(f"{did}-version", 0) + 1
    st.session_state[f"{did}-option"] = top


SCROLL_EDITOR = """<script>
for (const wait of [150, 500, 1000]) setTimeout(() => {
  const editor = document.querySelector('.st-key-editor');
  const main = document.querySelector('[data-testid="stMain"]');
  if (!editor || !main) return;
  const top = editor.getBoundingClientRect().top - main.getBoundingClientRect().top + main.scrollTop - 72;
  main.scrollTo({top: top, behavior: "smooth"});   // 72 px: below the page's top bar
}, wait);
</script>"""


def option_card(s3, state, payload, did, by, rank, option, locked) -> None:
    rec = payload["recommendation"]
    flag = view.leakage_flag_for(rec.get("leakage_flags"), rank)
    editing = (st.session_state.get(f"{did}-editing") or {})
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f"**{view.option_title(option['option'], option['params'], payload.get('facts'))}**")
            if rank == 1:
                st.badge("Recommended by the agent", icon=":material/thumb_up:", color="green")
            else:
                st.badge(f"Agent's rank {rank}", color="gray")
            if flag:
                st.badge("Check: leakage", icon=":material/warning:", color="orange")
            if editing.get("source") == "agent" and editing.get("rank") == rank:
                st.badge("In the editor", icon=":material/edit:", color="blue")
        if flag:
            st.warning(f"**Check this option:** it {flag['message']} (flagged as suspected leakage in the facts). "
                       "A warning, not a refusal: you decide.")
        st.markdown(option["reason"])
        st.caption(f"Option {rank} · {option['option']}")
        st.markdown("\n".join(f"- {line}" for line in view.params_lines(option["option"], option["params"])))
        first, second = st.columns(2)
        if first.button(f"Choose option {rank}", key=f"{did}-choose-{rank}", type="primary" if rank == 1 else
                        "secondary", disabled=bool(locked), width="stretch", icon=":material/check:"):
            decide(s3, state, payload, did, by, option["option"], option["params"])
        second.button(f"Edit option {rank}", key=f"{did}-edit-{rank}", on_click=prefill, icon=":material/edit:",
                      args=(did, option["option"], option["params"], rank, "agent"), width="stretch")


def recommendation_section(s3, state, payload, did, by, locked) -> None:
    rec, agent = payload["recommendation"], payload.get("agent") or {}
    if rec["source"] == "fail_safe":
        st.warning(f"No recommendation from the agent ({rec['fallback_reason']}). Every catalog option of this "
                   "step is below, unranked: you decide.", icon=":material/report:")
        return
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.markdown(rec["analysis"] or "")
        latency = f"{agent['latency_s']:.1f} s" if isinstance(agent.get("latency_s"), (int, float)) else "time unknown"
        st.caption(f"Agent {agent.get('model') or ''} · {latency} · it reads only the facts above and proposes "
                   "catalog options; it runs nothing.")
    if rec.get("number_flags"):
        st.warning("**Numbers to check** (not found in the facts the agent was given):\n"
                   + "\n".join(f"- {view.flag_text(f)}" for f in rec["number_flags"]))
    if rec.get("retry"):
        first = "options were refused" if rec["retry"]["dropped"] else "answer could not be read"
        st.caption(f"The agent's first {first} ({rec['retry']['reason']}); it was told why and answered again, once.")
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
        st.error("This step offers no way forward: stop the run below.")
    for option in main:
        name, needs_reason = option["option"], "reason" in payload["parameters"][option["option"]].get("required", [])
        with st.container(border=True):
            st.markdown(f"**{name.replace('_', ' ').capitalize()}**: {option['description']}")
            reason = st.text_input("Why?", key=f"{did}-{name}-reason").strip() if needs_reason else ""
            if st.button(f"Confirm: {name.replace('_', ' ')}", key=f"{did}-confirm-{name}", type="primary",
                         disabled=bool(locked) or (needs_reason and not reason), icon=":material/check:"):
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
    if editable:
        edit_section(s3, state, payload, did, by, locked, columns)
    with st.expander("Full catalog: every option of this step", icon=":material/menu_book:"):
        catalog_tab(payload)
    with st.expander("Custom request (logged, never executed)", icon=":material/chat_info:"):
        st.caption("Ask for something in your own words. No catalog option does it, so it is logged as an "
                   "unsupported request in the audit record and never executed; the run stays paused.")
        request = st.text_area("Your request", key=f"{did}-custom")
        if st.button("Log this request", key=f"{did}-custom-send", disabled=not request.strip()):
            if send(s3, state, payload, did, by, "custom", request=request.strip()):
                st.toast("Logged as an unsupported request (not executed).", icon=":material/fact_check:")
                st.success("Logged as an unsupported request (not executed).")
    if can_stop:
        with st.expander("Stop the run here", icon=":material/stop_circle:"):
            reason = st.text_input("Why stop the run here?", key=f"{did}-stop-reason")
            if st.button("Stop the run", key=f"{did}-stop", disabled=bool(locked) or not reason.strip()):
                decide(s3, state, payload, did, by, "stop_run", {"reason": reason.strip()})


def edit_section(s3, state, payload, did, by, locked, columns) -> None:
    """The editor. Opened from an option's Edit button it stands out: a bordered box with a banner
    saying which option is being edited, what changed against it, and the page scrolls to it.
    Otherwise it waits, closed, in an expander."""
    editing = st.session_state.get(f"{did}-editing")
    ranked = payload["recommendation"]["ranked"]
    names = [o["option"] for o in payload["options"] if o["option"] != "stop_run"]
    if not names:
        st.info("Only stopping is possible at this step.")
        return
    if editing:
        with st.container(border=True, key="editor"):
            where = (f"option {editing['rank']} (agent's rank {editing['rank']})" if editing["source"] == "agent"
                     else f"chat option {editing['rank']} (the agent's rank {editing['rank']} in the chat)")
            st.info(f"**Editing {where}.** Change what you want below, then send it. Sent with changes, it is "
                    "recorded as an edit of the agent's option.", icon=":material/edit_note:")
            editor_body(s3, state, payload, did, by, locked, columns, names, ranked, editing)
            st.button("Close the editor", key=f"{did}-close-editor", on_click=stop_editing,
                      args=(did, ranked[0]["option"] if ranked else names[0]), icon=":material/close:")
        if st.session_state.pop(f"{did}-scroll-editor", False):
            st.sidebar.html(SCROLL_EDITOR, unsafe_allow_javascript=True)
    else:
        with st.expander("Edit an option yourself, or pick any other catalog option", icon=":material/tune:"):
            editor_body(s3, state, payload, did, by, locked, columns, names, ranked, None)


def editor_body(s3, state, payload, did, by, locked, columns, names, ranked, editing) -> None:
    filled = st.session_state.get(f"{did}-prefill") or {}
    if f"{did}-option" not in st.session_state:
        st.session_state[f"{did}-option"] = filled.get("option") or (ranked[0]["option"] if ranked else names[0])
    option = st.selectbox("Option", names, key=f"{did}-option")
    initial = filled.get("params") if filled.get("option") == option else (
        next((o["params"] for o in ranked if o["option"] == option), None))
    version = st.session_state.get(f"{did}-version", 0)
    params, errors = editor.editor(option, payload["parameters"][option], initial,
                                   f"{did}-{option}-v{version}", columns)
    if editing and not errors:
        changes = view.param_changes(editing["option"], editing["params"], option, params)
        if changes:
            st.markdown("**What you changed versus the agent's option**")
            st.markdown("\n".join(f"- {line}" for line in changes))
        else:
            st.caption("No change yet: sent as it is, this is the agent's option exactly.")
    if option == "cleaning_plan" and not errors:
        kept = view_leakage(payload, params)
        if kept:
            st.warning(f"This plan keeps leakage-flagged columns: {', '.join(kept)}. A warning, not a refusal.")
    note = st.text_input("Note (optional, kept with the decision)", key=f"{did}-note")
    for error in errors:
        st.error(error)
    if st.button("Send this decision", key=f"{did}-send", type="primary", disabled=bool(locked or errors),
                 icon=":material/send:"):
        decide(s3, state, payload, did, by, option, params, note)


def view_leakage(payload: dict, params: dict) -> list[str]:
    from agents.consistency import kept_leakage_columns

    return kept_leakage_columns(payload.get("facts"), params)


PERSON, AGENT = ":material/person:", ":material/smart_toy:"


def chat_turn(turn: dict, by: str, did: str | None = None, i: int | None = None) -> None:
    """One turn as two chat bubbles, the person's question and the agent's answer."""
    with st.chat_message("user", avatar=PERSON):
        st.caption(turn.get("by") or by)
        st.markdown(turn["question"])
    with st.chat_message("assistant", avatar=AGENT):
        if turn.get("error"):
            st.warning(f"The agent could not answer: {turn['error']}")
            return
        st.markdown(turn.get("answer") or "")
        if turn.get("answered_in_text"):
            st.caption("Answered in plain text, without the structured format: no options came with it.")
        for rank, option in enumerate(turn.get("options") or [], 1):
            st.markdown(f"{rank}. **{view.option_title(option['option'], option['params'])}** — {option['reason']}")
            if flag := view.leakage_flag_for(turn.get("leakage_flags"), rank):
                st.warning(f"**Check this option:** it {flag['message']} (flagged as suspected leakage).")
            if did is not None:
                st.button(f"Load chat option {rank} into the editor", key=f"{did}-chat-{i}-{rank}", on_click=prefill,
                          args=(did, option["option"], option["params"], rank, "chat"), icon=":material/edit:")
        if turn.get("number_flags"):
            st.warning("Numbers to check:\n" + "\n".join(f"- {view.flag_text(f)}" for f in turn["number_flags"]))


def chat_section(s3, state, payload, did, by) -> None:
    published = [t for t in state.get("chat") or [] if t.get("decision_id") == did]
    pending = [t for t in st.session_state.get(f"{did}-chat-turns", [])
               if t["at"] not in {p.get("at") for p in published}]
    turns = published + pending
    st.caption("Ask why, compare options, or ask for a different ranking. The agent answers from the same facts; "
               "it can re-rank catalog options but never executes anything. The chat is kept in the audit record.")
    for i, turn in enumerate(turns):
        chat_turn(turn, by, did, i)
    with st.container():   # nested: shown here, not pinned to the bottom (which scrolls the page down)
        question = st.chat_input("Ask the agent about this step", key=f"{did}-ask")
    if question:
        with st.chat_message("user", avatar=PERSON):
            st.caption(by)
            st.markdown(question)
        with st.chat_message("assistant", avatar=AGENT):
            with st.spinner(f"The agent is reading the facts of {view.title(payload['step'])} and your question…"):
                turn = agent_chat.ask(state["view"], question, turns)
        if send(s3, state, payload, did, by, "chat", turn=turn):
            st.session_state.setdefault(f"{did}-chat-turns", []).append(turn | {"by": by})
            queue_toast("The agent answered; the chat is kept with this decision.", ":material/forum:")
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
    status, current = state["status"], state["view"] or {}
    pending = (current.get("pending") or {}).get("decision_id")
    header(state, applying=bool(pending and status["code"] == "paused" and _locked(state, pending)))
    if status["code"] in ("finished", "stopped", "failed"):
        scroll_to_top("pause", run_id, status["code"])
        st.info("This run waits for no decision. Its story is on the History page.")
        st.button("Open the history", on_click=go, args=("history", run_id))
        _watch(run_id, state.get("published_at"))
        return
    if status["code"] != "paused" and not state.get("decision_filed"):
        scroll_to_top("pause", run_id, "working")
        audit = current.get("audit") or []
        last = audit[-1] if audit else None
        working_panel(status.get("step"), "The run is working on the next step." if audit else "The run is starting.",
                      option=(last or {}).get("decision", {}).get("option"),
                      facts=(last or {}).get("profile", {}).get("facts"))
        _watch(run_id, state.get("published_at"))
        return
    payload, did = current["pending"]["payload"], current["pending"]["decision_id"]
    step = payload["step"]
    scroll_to_top("pause", run_id, did)
    locked = _locked(state, did)
    if locked:
        filed = state.get("decision_filed") or st.session_state.get(f"sent-{did}") or {}
        working_panel(step, locked, (state.get("decision_filed") or {}).get("at"), option=filed.get("option"),
                      facts=payload.get("facts"))
        _watch(run_id, state.get("published_at"))
        return
    announce_new_pause(run_id, did, step)
    by = (st.session_state.get("approver_override") or "").strip() or state["start"].get("by") or ""
    st.subheader(f"Step {view.step_number(step)} of {len(STEPS)} · {view.title(step)}")
    st.markdown(f"*{view.question(step, payload.get('facts'))}*")
    refusals(state, did)
    st.header("1 · What the data says", anchor="facts")
    facts_section(payload, current.get("audit"))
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
                with st.expander(f"Chat with the agent ({turns} turn{'s' if turns != 1 else ''})",
                                 icon=":material/forum:"):
                    for turn in record["chat"]:
                        chat_turn(turn, turn.get("by") or "")
            st.html(view.cards_html([view.result_card(record)]))
            if record["step"] == "train" and (record.get("result") or {}).get("status") == "completed":
                training_result((record.get("result") or {}).get("summary"), heading=False)
    status = state["status"]
    if status["code"] == "paused":
        st.info(f"Now waiting at step {view.step_number(status['step'])}, {view.title(status['step'])}.")
        st.button("Decide", type="primary", on_click=go, args=("pause", run_id))
    elif status["code"] in ("finished", "stopped", "failed"):
        (st.error if status["code"] == "failed" else st.success)(view.status_line(status))
    _watch(run_id, state.get("published_at"))


# --- the app ------------------------------------------------------------------------------------

def main() -> None:
    toast_pending()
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
