"""The human-in-the-loop interface (Block M), served by Streamlit in its own container:

    docker compose --env-file .env -f infra/docker-compose.yml --profile ui up -d --build approval-ui
    python -m host.watcher --interface          (on the host: moves the runs, serves the mailbox)
    then http://localhost:8501

Three pages (approval_ui/pages.py): Runs (status and progress of every run, and a form to upload
a CSV and start one), Decision (one pause: the facts, the agent's options with their reasons,
a parameter editor generated from the catalog, the full catalog, a chat with the agent, and
the decision buttons) and History (every pause of a run, told as a story). It reads the runs'
state and writes uploads and decisions to the mailbox (tools/mailbox.py), nothing else.
"""
import streamlit as st

st.set_page_config(page_title="MLOps pipeline · human in the loop", page_icon="🧭", layout="wide")

from approval_ui import pages  # noqa: E402

pages.main()
