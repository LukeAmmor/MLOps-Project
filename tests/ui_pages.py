"""Shared by the interface's page tests: Streamlit's AppTest on approval_ui/app.py, reading and
writing the in-process world's store (tests/mailbox_world.py). Imported only where Streamlit is
installed (the ui image)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.mailbox_world import World, scripted_world
from tests.test_flow import ScriptedLLM

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def world(tmp_path, mlflow_client, monkeypatch) -> World:
    import streamlit as st

    from approval_ui import agent_chat, pages

    st.cache_data.clear()
    st.cache_resource.clear()
    w = scripted_world(tmp_path, mlflow_client)
    monkeypatch.setattr(pages, "client", lambda: w.s3)
    monkeypatch.setattr(pages, "REFRESH_S", None)          # no timed reruns in tests
    monkeypatch.setattr(agent_chat, "LLM", lambda **_: w.llm)
    return w


def page(name: str = "runs", run_id: str | None = None, **session) -> AppTest:
    at = AppTest.from_file(str(ROOT / "approval_ui" / "app.py"), default_timeout=60)
    at.session_state["page"] = name
    if run_id:
        at.session_state["run_id"] = run_id
    for key, value in session.items():
        at.session_state[key] = value
    at.run()
    check(at)
    return at


def check(at: AppTest) -> AppTest:
    assert not at.exception, [e.message for e in at.exception] + [e.stack_trace for e in at.exception][:1]
    return at


def text(at: AppTest) -> str:
    """Everything written on the page, for assertions on wording."""
    kinds = ("title", "header", "subheader", "markdown", "caption", "info", "success", "warning", "error", "code")
    return "\n".join(str(e.value) for kind in kinds for e in getattr(at, kind))


def html_blocks(at: AppTest) -> str:
    """The HTML blocks of the page: the colored step bar and the result cards."""
    return "\n".join(element.proto.body for element in at.get("html"))


def click(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click().run()
    return check(at)


__all__ = ["ScriptedLLM", "World", "at_step", "check", "click", "frames", "items", "page", "text", "world"]


def items(world: World) -> list[dict]:
    """The mailbox items written so far for the run, oldest first."""
    from tools.storage import get_json

    prefix = f"decisions/{world.run().run_id}/"
    return [get_json(world.s3, "interface", k)[0] for k in sorted(world.s3.keys("interface")) if k.startswith(prefix)]


def at_step(world: World, step: str, script=None) -> tuple[AppTest, str]:
    """Start a run (if none), decide through the mailbox up to `step`, open its pause page."""
    from tests.test_flow import SCRIPT

    if not world.runs.exists():
        world.upload()
    world.advance_to(step, script or SCRIPT)
    return page("pause", world.run().run_id), world.view()["pending"]["decision_id"]


def frames(at: AppTest) -> list:
    return [d.value for d in at.dataframe]
