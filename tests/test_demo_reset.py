"""Unit tests (no network, no Docker, no cluster) for the demo reset (host/demo_reset.py): the plan
it makes from the demo state and the cluster's status, the order it applies it in, the snapshot,
and the committed demo state file."""
import json
from datetime import datetime, timezone

import pytest

from host import demo_reset
from host.containers import PipelineError

RUN_1, RUN_1_OLD, RUN_1_TEST = ("agentic-20261110T191219Z-70d268", "agentic-20261110T140030Z-40efb3",
                                "agentic-20261110T140701Z-aaf8ff")
RUN_2, RUN_3 = "agentic-20261110T152918Z-371a19", "agentic-20261112T142523Z-8c5d30"
SHA = "a" * 64


def version(run_id, family, replicas=3, ready=None, revision=1):
    return {"deployment": "d", "revision": revision, "replicas": replicas,
            "ready_replicas": replicas if ready is None else ready, "image": f"img-{run_id}", "model_run_id": run_id,
            "model_sha256": SHA, "deployment_id": "deploy-x", "git_commit": "c", "family": family}


def endpoint(number, stable=None, canary=None, history=()):
    serving = (stable if stable and stable["replicas"] else None) or (canary if canary and canary["replicas"] else None)
    return {"endpoint": number, "address": f"localhost:{8079 + number}", "service": f"model-api-{number}",
            "family": serving["family"] if serving else None, "stable": stable, "canary": canary, "pods": [],
            "history": [{"revision": i + 1, "model_run_id": run, "family": family, "image": f"img-{run}",
                         "model_sha256": SHA, "replicas": 0} for i, (run, family) in enumerate(history)]}


def demo(three=("bike", RUN_3)):
    entries = [(1, "breastcancer", RUN_1), (2, "credit", RUN_2), (3, *three)]
    return {"about": "", "recorded_at": "2026-11-12T15:00:00Z",
            "endpoints": [{"endpoint": n, "address": f"localhost:{8079 + n}", "family": f, "run_id": r,
                           "model_sha256": SHA if r else None} for n, f, r in entries]}


def in_demo_state():
    return {"namespace": "model-serving", "endpoints": [
        endpoint(1, version(RUN_1, "breastcancer", revision=3),
                 history=[(RUN_1_OLD, "breastcancer"), (RUN_1_TEST, "breastcancer"), (RUN_1, "breastcancer")]),
        endpoint(2, version(RUN_2, "credit"), history=[(RUN_2, "credit")]),
        endpoint(3, version(RUN_3, "bike"), history=[(RUN_3, "bike")])]}


def verdicts(lines):
    return [(line["endpoint"], line["verdict"]) for line in lines]


def test_the_demo_state_needs_nothing():
    lines = demo_reset.plan(demo(), in_demo_state())
    assert verdicts(lines) == [(1, "ok"), (2, "ok"), (3, "ok")] and demo_reset.in_demo_state(lines)
    assert all(not line["actions"] for line in lines)


def test_a_later_model_of_the_family_is_restored_to_the_demo_model():
    status = in_demo_state()
    status["endpoints"][0]["stable"] = version(RUN_1_TEST, "breastcancer", revision=4)
    [line, *_] = demo_reset.plan(demo(), status)
    assert line["verdict"] == "restore" and "serves agentic-20261110T140701Z-aaf8ff" in line["why"]
    assert line["actions"] == [{"command": "restore", "endpoint": 1, "family": "breastcancer", "run": RUN_1,
                                "why": line["why"]}]


def test_a_retired_family_is_restored():
    status = in_demo_state()
    status["endpoints"][1] = endpoint(2, version(RUN_2, "credit", replicas=0), history=[(RUN_2, "credit")])
    line = demo_reset.plan(demo(), status)[1]
    assert line["verdict"] == "restore" and "nothing (retired)" in line["why"]
    assert [a["command"] for a in line["actions"]] == ["restore"]


def test_missing_pods_are_restored():
    status = in_demo_state()
    status["endpoints"][1]["stable"]["ready_replicas"] = 2
    assert demo_reset.plan(demo(), status)[1]["verdict"] == "restore"


def test_a_family_that_took_a_demo_endpoint_is_retired_first():
    status = in_demo_state()
    status["endpoints"][2] = endpoint(3, version(RUN_1_TEST, "other", revision=2),
                                      history=[(RUN_3, "bike"), (RUN_1_TEST, "other")])
    line = demo_reset.plan(demo(), status)[2]
    assert [(a["command"], a["family"]) for a in line["actions"]] == [("retire", "other"), ("restore", "bike")]


def test_a_waiting_canary_blocks_its_endpoint_only():
    status = in_demo_state()
    status["endpoints"][0]["canary"] = version(RUN_1_TEST, "breastcancer", replicas=1)
    lines = demo_reset.plan(demo(), status)
    assert verdicts(lines) == [(1, "blocked"), (2, "ok"), (3, "ok")]
    assert "decide that run first" in lines[0]["why"] and not demo_reset.in_demo_state(lines)


def test_a_demo_model_kubernetes_no_longer_keeps_is_blocked():
    status = in_demo_state()
    status["endpoints"][0] = endpoint(1, version(RUN_1_TEST, "breastcancer"), history=[(RUN_1_TEST, "breastcancer")])
    line = demo_reset.plan(demo(), status)[0]
    assert line["verdict"] == "blocked" and "run its dataset again" in line["why"] and not line["actions"]


def test_an_endpoint_without_a_demo_model_is_left_alone():
    status = in_demo_state()
    status["endpoints"][2] = endpoint(3)
    lines = demo_reset.plan(demo(three=(None, None)), status)
    assert verdicts(lines)[2] == (3, "unset") and demo_reset.in_demo_state(lines)


def test_apply_retires_each_family_once_then_restores():
    status = in_demo_state()
    status["endpoints"][0]["stable"] = version(RUN_1_TEST, "breastcancer", revision=4)
    status["endpoints"][2] = endpoint(3, version(RUN_1_TEST, "other"), history=[(RUN_3, "bike"), (RUN_1_TEST, "other")])
    calls = []
    failures = demo_reset.apply(demo_reset.plan(demo(), status), reason="demo reset", by="Owner", no_notify=True,
                                operate=lambda args: calls.append(vars(args)) or 0)
    assert failures == []
    assert [(c["command"], c["family"]) for c in calls] == [("retire", "other"), ("restore", "breastcancer"),
                                                            ("restore", "bike")]
    assert calls[1] == {"command": "restore", "endpoint": 1, "family": "breastcancer", "run": RUN_1,
                             "reason": "demo reset", "by": "Owner", "out": None, "no_notify": True}


def test_apply_goes_on_after_a_refusal_and_reports_it():
    status = in_demo_state()
    status["endpoints"][0]["stable"] = version(RUN_1_TEST, "breastcancer", revision=4)
    status["endpoints"][1]["stable"]["ready_replicas"] = 1

    def operate(args):
        if args.endpoint == 1:
            raise PipelineError("release_restore failed")
        return 3

    failures = demo_reset.apply(demo_reset.plan(demo(), status), reason="r", by=None, no_notify=True, operate=operate)
    assert failures == [f"restore endpoint 1 to {RUN_1}: release_restore failed",
                        f"restore endpoint 2 to {RUN_2}: refused (exit code 3), see the report above"]


def test_a_snapshot_records_what_serves_now():
    status = in_demo_state()
    status["endpoints"][2] = endpoint(3)
    state = demo_reset.snapshot(status, now=datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc))
    assert state["recorded_at"] == "2026-11-12T15:00:00Z" and state["about"] == demo_reset.ABOUT
    assert [(e["endpoint"], e["family"], e["run_id"]) for e in state["endpoints"]] == [
        (1, "breastcancer", RUN_1), (2, "credit", RUN_2), (3, None, None)]


def test_no_snapshot_while_a_canary_waits():
    status = in_demo_state()
    status["endpoints"][1]["canary"] = version(RUN_1_TEST, "credit", replicas=1)
    with pytest.raises(PipelineError, match="decide that run"):
        demo_reset.snapshot(status)


def test_the_committed_demo_state_is_valid(tmp_path):
    state = demo_reset.load_state()
    assert [e["endpoint"] for e in state["endpoints"]] == [1, 2, 3]
    assert [e["address"] for e in state["endpoints"]] == ["localhost:8080", "localhost:8081", "localhost:8082"]
    broken = tmp_path / "state.json"
    broken.write_text(json.dumps({"endpoints": [{"endpoint": 1, "address": "a", "family": "f", "run_id": None,
                                                 "model_sha256": None}]}))
    with pytest.raises(ValueError, match="family without a run"):
        demo_reset.load_state(broken)


def test_apply_needs_a_reason(capsys):
    with pytest.raises(SystemExit):
        demo_reset.main(["--apply"])
    assert "--apply needs --reason" in capsys.readouterr().err


def test_by_from_the_command_line_reaches_the_actions(monkeypatch):
    """The operator named with --by is the one in every deployment report (2026-11-12: the live reset
    test was run without it, so its report named git user.name)."""
    status = in_demo_state()
    status["endpoints"][0]["stable"] = version(RUN_1_TEST, "breastcancer", revision=4)
    monkeypatch.setattr(demo_reset, "load_state", lambda: demo())
    monkeypatch.setattr(demo_reset, "read_status", lambda: status)
    seen = {}

    def apply(lines, *, reason, by, no_notify):
        seen.update(reason=reason, by=by, actions=[a["command"] for line in lines for a in line["actions"]])
        return []

    monkeypatch.setattr(demo_reset, "apply", apply)
    demo_reset.main(["--apply", "--reason", "before the recording", "--by", "Amine Ammor"])
    assert seen == {"reason": "before the recording", "by": "Amine Ammor", "actions": ["restore"]}
