"""Approval interface (Block H): the human step between the automatic checks and a
release, for a viewer who is not an engineer.

    docker compose --env-file .env -f infra/docker-compose.yml --profile ui up -d --build approval-ui
    then http://localhost:8501

Lists every run with a plain-language status, the pipeline that produced it, the checks
that ran (measured value and limit), what the agents decided and why (agentic runs), the
reports and the release status, and records Approve or Reject with the
approver's name and reason through tools/approval.py, the command line's path. It can
record decisions only: it cannot deploy, change data or touch the cluster.
"""
import json
import os
import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from approval_ui import data
from approval_ui import text as t

MLFLOW_UI_URL = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")
GITHUB_REPO_URL = os.environ.get("GITHUB_REPO_URL", "https://github.com/LukeAmmor/MLOps-Project")
NEEDS_DECISION, ALL_RUNS = "Needs a decision", "All runs"


def escape(value: str) -> str:
    """User-written text (names, reasons) shown as text, never as Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", str(value))


@st.cache_resource
def storage():
    return data.client()


@st.cache_data(ttl=15, show_spinner="Reading the records…")
def records(_s3) -> dict:
    runs = data.load_runs(_s3)
    deployments = data.load_deployments(_s3)
    return {"runs": runs, "decisions": data.load_decisions(_s3, runs), "production": data.load_production(_s3),
            "deployments": deployments, "serving": data.serving(deployments)}


@st.cache_data(ttl=10, show_spinner=False)
def service_answers() -> bool:
    return data.service_answers()


@st.cache_data(ttl=600, show_spinner="Opening the report…")
def report(_s3, key: str, ref: dict) -> bytes:
    return data.report_bytes(_s3, ref)


def report_or_none(s3, ref: dict) -> bytes | None:
    """A report, or None if it cannot be read: one missing file must not hide the run."""
    try:
        return report(s3, ref["key"], ref)
    except Exception:
        return None


def refresh() -> None:
    records.clear()
    service_answers.clear()


# --- page parts -------------------------------------------------------------------------------

def header(state: dict) -> None:
    left, right = st.columns([5, 1])
    left.title("Credit-risk model · approval desk")
    left.caption("Every new dataset is checked automatically. A model reaches clients only after a person "
                 "approves it here; the release then puts it live step by step.")
    if right.button("↻ Refresh", width="stretch"):
        refresh()
        st.rerun()

    waiting = sum(1 for r in state["runs"] if status_of(r, state) == "decide")
    production, serving = state["production"], state["serving"]
    cards = st.columns(4)
    with cards[0].container(border=True):
        st.markdown("**Waiting for a decision**")
        st.markdown(f"### {'⏳ ' if waiting else ''}{waiting} run{'s' if waiting != 1 else ''}")
    with cards[1].container(border=True):
        st.markdown("**Approved for production**")
        if production:
            st.markdown(f"### {production['run_id'][-6:]}")
            st.caption(f"approved by {escape(production['approved_by'])} on {t.when(production['approved_at'])}")
        else:
            st.markdown("### none yet")
    with cards[2].container(border=True):
        st.markdown("**Live service**")
        st.markdown("### 🟢 Answering" if service_answers() else "### 🔴 Not answering")
        if serving:
            st.caption(f"serves {serving['model_run_id'][-6:]}, {serving['ready_replicas']} of "
                       f"{serving['replicas']} copies ready")
    with cards[3].container(border=True):
        st.markdown("**Last release**")
        if state["deployments"]:
            last = state["deployments"][0]
            st.markdown(f"### {t.release_label(last)}")
            st.caption(t.when(last["started_at"]))
        else:
            st.markdown("### none yet")


def status_of(record: dict, state: dict) -> str:
    return t.run_status(record, state["decisions"].get(record["run_id"]), state["production"], state["serving"])


def run_list(state: dict) -> dict | None:
    runs = state["runs"]
    waiting = [r for r in runs if status_of(r, state) == "decide"]
    show = st.segmented_control("Show", [NEEDS_DECISION, ALL_RUNS], default=NEEDS_DECISION if waiting else ALL_RUNS,
                                key="run_filter") or ALL_RUNS
    shown = waiting if show == NEEDS_DECISION else runs
    if not shown:
        st.info("No run is waiting for a decision." if show == NEEDS_DECISION else "No runs yet.")
        return None
    table = pd.DataFrame([{
        "When": t.when(r["started_at"]), "Dataset": r["dataset"]["id"], "Pipeline": t.pipeline_label(r),
        "Result": t.status_label(status_of(r, state)),
        "Why": t.short_reason(r), "Took": t.seconds(r.get("duration_s")), "Started by": t.started_by(r["trigger"]),
        "Run": r["run_id"],
    } for r in shown])
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"runs_{show}")
    rows = event.selection.rows if event and event.selection else []
    st.caption("Select a row to see its checks, reports and decision.")
    return shown[rows[0]] if rows else shown[0]


def run_detail(s3, record: dict, state: dict) -> None:
    status = status_of(record, state)
    decision = state["decisions"].get(record["run_id"])
    with st.container(border=True):
        st.subheader(t.status_label(status))
        st.caption(f"{t.pipeline_label(record, long=True)} · run {record['run_id']} · dataset "
                   f"{record['dataset']['id']} · {t.when(record['started_at'])} · {t.started_by(record['trigger'])}")
        flash = st.session_state.pop("flash", None)
        if flash:
            st.success(flash)
        st.markdown(t.summary(record, status, decision))
        agents_say(record)

        steps = t.steps(record, status)
        for column, (label, icon, took) in zip(st.columns(len(steps)), steps):
            column.markdown(f"<div style='text-align:center'>{icon}<br><b>{label}</b><br>"
                            f"<small>{took}</small></div>", unsafe_allow_html=True)

        st.markdown("#### Checks")
        st.caption("Each check compares a measurement with a fixed limit. Only checks that ran are shown.")
        left, right = st.columns(2)
        for column, stage, title in ((left, "data", "Data checks"), (right, "qa", "Model checks")):
            with column:
                st.markdown(f"**{title}**")
                rows = t.check_rows(record, stage)
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                else:
                    st.caption("Not reached: the run stopped before this step.")
        with st.expander("Technical details of the checks"):
            for stage in ("data", "qa"):
                for rule in t.ran(record, stage):
                    st.text(f"{stage} · {rule['rule']} · {rule['status']}: {rule['detail']}")

        reports(s3, record)
        decision_panel(s3, record, status, decision)


def agents_say(record: dict) -> None:
    """Agentic runs: the concerns the agents raised, the QA agent's summary and each agent's
    decision and rationale, as written (shown as text, never as Markdown). Classic runs have
    none of these."""
    concerns = t.concerns(record)
    if concerns:
        lines = [f"**⚠️ The agents raised {t.counted(len(concerns), 'concern')} for you.** They are not automatic "
                 "checks: no rule failed because of them. Weigh them before deciding."]
        lines += [f"- **{c['by'].capitalize()}**, at the {c['stage'].lower()}: {escape(c['concern'])}" for c in concerns]
        st.warning("\n".join(lines))
    summary = t.approval_summary(record)
    if summary:
        with st.container(border=True):
            st.markdown("**The QA agent's summary for the approver**")
            st.markdown(escape(summary))
            st.caption("Written by an AI agent from the evidence on this page. Check it against the evidence.")
    decisions = t.agent_decisions(record)
    if decisions:
        with st.expander("How the agents decided, step by step"):
            for d in decisions:
                st.markdown(f"**{d['stage']}**: {d['agent']} chose to **{d['decision']}**.")
                if d["rationale"]:
                    st.markdown(f"Its reason: {escape(d['rationale'])}")
                if d["override"]:
                    st.caption(d["override"])


def reports(s3, record: dict) -> None:
    st.markdown("#### Reports")
    refs = data.report_refs(record)
    links = st.columns(4)
    training = next((s for s in record["stages"] if s["stage"] == "training"), None)
    mlflow = ((training or {}).get("outputs") or {}).get("mlflow")
    if mlflow:
        links[0].link_button("Training run in MLflow", f"{MLFLOW_UI_URL}/#/experiments/{mlflow['experiment_id']}"
                             f"/runs/{mlflow['run_id']}", width="stretch")
    if record["trigger"].get("ci_run"):
        links[1].link_button("Pipeline run on GitHub", record["trigger"]["ci_run"], width="stretch")
    links[2].download_button("Full run record (JSON)", json.dumps(record, indent=2), f"{record['run_id']}.json",
                             "application/json", width="stretch")
    if "evaluation" in refs:
        evaluation = report_or_none(s3, refs["evaluation"])
        if evaluation is None:
            links[3].caption("Model evaluation: not available")
        else:
            links[3].download_button("Model evaluation (JSON)", evaluation, f"{record['run_id']}-evaluation.json",
                                     "application/json", width="stretch")
    for kind, title in (("data_drift_report", "Data drift report: did the new data change?"),
                        ("target_drift_report", "Default-rate drift report")):
        if kind in refs:
            with st.expander(title):
                if st.toggle("Show the report", key=f"show-{kind}-{record['run_id']}"):
                    html = report_or_none(s3, refs[kind])
                    if html is None:
                        st.warning("This report could not be read.")
                    else:
                        components.html(html.decode(), height=700, scrolling=True)
    if not refs:
        st.caption("This run stopped before the model checks, so it has no model reports.")


def decision_panel(s3, record: dict, status: str, decision: dict | None) -> None:
    st.markdown("#### Decision")
    run_id = record["run_id"]
    if record["outcome"]["status"] != "awaiting_approval":
        st.info("No decision is possible: the run did not pass the automatic checks.")
        return
    if decision is not None:
        verb = "Approved" if decision["decision"] == "approve" else "Rejected"
        st.markdown(f"**{verb}** by **{escape(decision['approver'])}** on {t.when(decision['at'])}.")
        st.markdown(f"Reason: {escape(decision['reason'])}")
        if decision.get("correction"):
            st.caption(f"The approver's name was corrected (recorded as "
                       f"{escape(decision['recorded_approver'])}); the original record is kept.")
        if status == "release":
            st.link_button("Start the release on GitHub", f"{GITHUB_REPO_URL}/actions/workflows/release.yml")
        st.caption("A recorded decision is permanent: it cannot be changed or deleted here.")
        return

    pending_key = f"pending-{run_id}"
    pending = st.session_state.get(pending_key)
    if pending is None:
        with st.form(f"decide-{run_id}"):
            choice = st.radio("Your decision", ["Approve", "Reject"], index=None, horizontal=True)
            name = st.text_input("Your full name")
            reason = st.text_area("Reason", placeholder="What you looked at, and why you decide this way")
            if st.form_submit_button("Continue", type="primary"):
                missing = [label for label, value in (("a decision", choice), ("your full name", name.strip()),
                                                      ("a reason", reason.strip())) if not value]
                if missing:
                    st.error("Please give " + ", ".join(missing) + ".")
                else:
                    st.session_state[pending_key] = {"decision": choice.lower(), "approver": name.strip(),
                                                     "reason": reason.strip()}
                    st.rerun()
        return

    approve = pending["decision"] == "approve"
    with st.container(border=True):
        st.warning(f"Please confirm: you are about to **{'APPROVE' if approve else 'REJECT'}** run `{run_id}` "
                   f"as **{escape(pending['approver'])}**.")
        st.markdown(f"Reason: {escape(pending['reason'])}")
        st.markdown("Approving makes this the production model; clients get it when the Release workflow runs."
                    if approve else "Rejecting means this model will never be deployed.")
        st.caption("The decision is recorded permanently, with your name and reason, and cannot be changed here.")
        confirm, back = st.columns(2)
        if confirm.button("Confirm and record", type="primary", width="stretch", key=f"confirm-{run_id}"):
            try:
                result = data.decide(s3, run_id, **pending)
            except Exception as e:  # shown to the approver as is: the registry's checks explain themselves
                st.error(f"Not recorded: {e}")
                return
            del st.session_state[pending_key]
            st.session_state["flash"] = ("Approved: this is now the production model. Next step: the release."
                                         if result["production"] else "Rejected: the decision is recorded.")
            refresh()
            st.rerun()
        if back.button("Go back", width="stretch", key=f"back-{run_id}"):
            del st.session_state[pending_key]
            st.rerun()


def releases(state: dict) -> None:
    serving, deployments = state["serving"], state["deployments"]
    with st.container(border=True):
        st.markdown("#### Live now")
        if serving:
            st.markdown(f"Model **{serving['model_run_id']}**, version {serving['revision']} of the service, "
                        f"{serving['ready_replicas']} of {serving['replicas']} copies ready, built from code "
                        f"`{str(serving['git_commit'])[:7]}` (recorded by the release of {t.when(serving['recorded_at'])}).")
        else:
            st.markdown("Nothing has been released yet.")
        st.markdown("Live check: " + ("🟢 the service answers." if service_answers() else "🔴 the service does not answer."))
        st.link_button("Start a release on GitHub", f"{GITHUB_REPO_URL}/actions/workflows/release.yml")
    if not deployments:
        return
    st.markdown("#### History")
    st.caption("A release first gives the new version a quarter of the traffic and checks it; it then goes live "
               "for everyone, or is rolled back automatically.")
    event = st.dataframe(pd.DataFrame(t.release_rows(deployments)), hide_index=True, width="stretch",
                         on_select="rerun", selection_mode="single-row", key="releases")
    rows = event.selection.rows if event and event.selection else []
    report_ = deployments[rows[0]] if rows else deployments[0]
    with st.container(border=True):
        st.markdown(f"**{t.release_label(report_)}**: {t.release_meaning(report_)}")
        pipeline = t.pipeline_label(report_, long=True)
        st.caption(" · ".join(part for part in (pipeline, report_["deployment_id"], t.when(report_["started_at"]),
                                                t.started_by(report_.get("requested", {}))) if part))
        decided = t.release_decision(report_)
        if decided:
            st.markdown(f"Decided by {decided['by']}: **{decided['decision']}**.")
        st.markdown(f"Reason recorded: {escape(report_['outcome']['reason'])}")
        release_agent_says(report_)
        for check in report_.get("checks", []):
            st.markdown(f"{'✅' if check['passed'] else '❌'} {check['check']} on {check['target']}: "
                        f"{escape(check['summary'])}")
        links = st.columns(2)
        if report_.get("requested", {}).get("ci_run"):
            links[0].link_button("Release run on GitHub", report_["requested"]["ci_run"], width="stretch")
        links[1].download_button("Deployment report (JSON)", json.dumps(report_, indent=2),
                                 f"{report_['deployment_id']}.json", "application/json", width="stretch")


def release_agent_says(report: dict) -> None:
    """Agentic releases: the release agent's concerns, release summary and decision, as
    written (shown as text, never as Markdown)."""
    agent = t.release_agent(report)
    if agent is None:
        return
    if agent["concerns"]:
        st.warning("\n".join([f"**⚠️ The release agent raised {t.counted(len(agent['concerns']), 'concern')}.**"]
                             + [f"- {escape(c)}" for c in agent["concerns"]]))
    if agent["summary"]:
        with st.container(border=True):
            st.markdown("**The release agent's summary**")
            st.markdown(escape(agent["summary"]))
            st.caption("Written by an AI agent from the release checks below. Check it against them.")
    st.markdown(f"The release agent chose to **{agent['decision']}**" +
                (f": {escape(agent['rationale'])}" if agent["rationale"] else "."))
    if agent["override"]:
        st.caption(agent["override"])


def how_it_works() -> None:
    st.markdown("""
#### From a new dataset to clients

1. **New data arrives.** A dataset of past clients is uploaded under a neutral name (for example `upload-02`).
2. **Data checks.** The pipeline checks the columns, missing values, repeated rows and the share of defaults.
   A failed check stops everything.
3. **Training.** A model learns to predict which clients will default, with the same recipe every time.
4. **Model checks.** The model is tested on a fixed set of 6,000 clients it never saw: prediction quality,
   comparison with the model in production, fairness between men and women, robustness to noisy data, and
   changes in the default rate.
5. **Human decision (this screen).** If every check passed, a person reads the evidence and approves or
   rejects. Nothing reaches clients without this step.
6. **Release.** An approved model is put live gradually: one copy in four first, checked, then all of them.
   If the new version misbehaves it is rolled back automatically.

Two pipelines run these same steps with the same checks. In the **classic** pipeline, fixed rules decide at
each step. In the **agentic** pipeline, an AI agent at each step reads the evidence and decides, and can raise
concerns for you; it can never pass a check that failed, and nothing reaches clients without your decision.

#### What this screen can and cannot do

- It **can** show every run, its checks and reports, and record a decision with your name and reason.
- It **cannot** deploy, change data, or edit a past decision. Decisions are written once and kept.
- It uses its own restricted access: it reads only what it shows and writes only decisions.
""")


def main() -> None:
    st.set_page_config(page_title="Model approval", page_icon="✅", layout="wide")
    s3 = storage()
    state = records(s3)
    header(state)
    runs_tab, releases_tab, about_tab = st.tabs(["Runs", "Releases", "How it works"])
    with runs_tab:
        selected = run_list(state)
        if selected:
            run_detail(s3, selected, state)
    with releases_tab:
        releases(state)
    with about_tab:
        how_it_works()


main()
