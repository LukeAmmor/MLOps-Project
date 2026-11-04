"""The Phase 5 analysis (experiments/phase5_analysis.py) on a fake session built from the
stored records of Blocks D, J and K (local copies in experiments/results/), rewritten to look
like Phase 5 records. No Phase 5 data exists or is created. The upload -> scenario mapping
is read from experiments/datasets.yaml, never written here (blinding: tests/ is in the image)."""
import copy
import json
from pathlib import Path

import pytest

from agents import definitions
from experiments import phase5_analysis as analysis
from experiments import phase5_batch as batch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
COMMIT = "c" * 40
GATE_OF = {path: name for name, (path, _) in batch.GATES.items()}
CLASSIC = sorted((RESULTS / "block_d").glob("classic-*.json"))  # every upload under both gates
AGENTIC = [RESULTS / "block_j" / "agentic-20261030T213113Z-6068b5.json",
           RESULTS / "block_j" / "agentic-20261030T213313Z-c922c2.json",
           RESULTS / "block_k" / "agentic-20261030T231025Z-68579f.json"]
RELEASES = [(RESULTS / "block_k" / "deploy-20261104T165748Z-59f807.json", None),
            (RESULTS / "block_k" / "deploy-20261104T170224Z-9b9a34.json", "crash")]


def as_phase5_run(path: Path) -> dict:
    record = json.loads(path.read_text())
    record["code"] |= {"git_commit": COMMIT, "git_dirty": False}
    record["trigger"] = {"by": "owner", "via": "ci", "ci_run": "https://github.com/x/y/actions/runs/1"}
    record["gate"]["sha256"] = batch.GATES[GATE_OF[record["gate"]["path"]]][1]
    if record["pipeline"] == "agentic":
        record["decision_layer"] = definitions.decision_layer()
    for stage in record["stages"]:
        if stage["stage"] == "qa" and stage.get("outputs"):
            evaluation = stage["outputs"]["evaluation"]  # v1's own run had no production to compare with
            evaluation["comparison"] = (evaluation["comparison"] or {}) | {"production_run_id": batch.PRODUCTION}
    return record


def as_phase5_release(path: Path, fault) -> dict:
    report = json.loads(path.read_text())
    report["image"] |= {"git_commit": COMMIT, "fault": fault}
    report["requested"] |= {"via": "ci"}
    return report


def entry(doc: dict, position: int, attempt: int = 1, repeat: int = 1) -> dict:
    if "run_id" in doc:
        return {"type": "pipeline", "repeat": repeat, "position": position, "pipeline": doc["pipeline"],
                "upload": doc["dataset"]["id"], "gate": GATE_OF[doc["gate"]["path"]], "attempt": attempt,
                "exit_code": {"awaiting_approval": 0, "stopped": 2, "failed": 1}[doc["outcome"]["status"]],
                "id": doc["run_id"], "status": doc["outcome"]["status"], "wall_s": doc["duration_s"] + 12}
    layer = doc["pipeline"]
    return {"type": "release", "repeat": repeat, "position": position, "layer": layer,
            "run": batch.RELEASE_TARGETS[layer], "fault": doc["image"]["fault"], "attempt": attempt, "exit_code": 0,
            "id": doc["deployment_id"], "status": doc["outcome"]["status"], "wall_s": doc["duration_s"] + 20}


def write_session(root: Path, name: str, docs: list[tuple[dict, dict]], end="complete"):
    folder = root / name
    (folder / "runs").mkdir(parents=True)
    (folder / "deployments").mkdir()
    lines = [{"type": "session", "session": name, "prechecks": {"code": {"git_commit": COMMIT}}}]
    for doc, e in docs:
        lines.append(e | {"session": name})
        if doc is not None:
            sub = "runs" if e["type"] == "pipeline" else "deployments"
            (folder / sub / f"{e['id']}.json").write_text(json.dumps(doc))
    if end:
        lines.append({"type": "end", "status": end})
    (folder / "manifest.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


@pytest.fixture
def results(tmp_path, monkeypatch):
    """One complete session: 14 classic runs, 3 agentic runs, 2 releases."""
    monkeypatch.setattr(batch, "CELLS_PER_REPEAT", {"pipeline": len(CLASSIC) + len(AGENTIC), "release": 2})
    runs = [as_phase5_run(p) for p in CLASSIC + AGENTIC]
    releases = [as_phase5_release(p, f) for p, f in RELEASES]
    docs = [(d, entry(d, n)) for n, d in enumerate(runs + releases, 1)]
    write_session(tmp_path, "phase5-20261105T090000Z", docs)
    return tmp_path


def find(data: dict, run_id: str) -> dict:
    return next(i for i in data["runs"] if i["id"] == run_id)


def label(results: Path, text: str, **fields):
    labels = analysis.load_labels(results)
    labels["texts"][analysis.sha256_text(text)] = {"kind": "concern", "text": text, "where": [], "proposed": None,
                                                   "label": {"property": None, "topic": "t", "statements": None,
                                                             "factual_errors": None, "misleading": None} | fields,
                                                   "confirmed": True, "note": ""}
    (results / "labels.json").write_text(json.dumps(labels))


# --- design -------------------------------------------------------------------------------------

def test_every_upload_has_a_faulty_property_or_is_a_clean_version():
    faulty = analysis.faulty_properties()
    assert set(faulty) == set(batch.UPLOADS)
    assert sorted(p for p in faulty.values() if p) == sorted(analysis.PROPERTIES)
    assert sum(p is None for p in faulty.values()) == 2


def test_rule_properties_are_rubric_properties():
    assert set(analysis.RULE_PROPERTY.values()) == set(analysis.PROPERTIES)


def test_exact_intervals():
    assert analysis.clopper_pearson(5, 5)[0] == pytest.approx(0.478, abs=0.001)
    assert analysis.clopper_pearson(0, 5) == (0.0, pytest.approx(0.522, abs=0.001))
    assert analysis.clopper_pearson(38, 120) == (pytest.approx(0.235, abs=0.001), pytest.approx(0.408, abs=0.001))
    assert analysis.clopper_pearson(0, 0) is None


# --- inclusion ----------------------------------------------------------------------------------

def test_the_fake_session_is_included_in_full(results):
    data = analysis.included(analysis.load_sessions(results))
    assert (len(data["runs"]), len(data["releases"]), data["excluded"]) == (17, 2, [])


def test_records_that_differ_from_the_pre_registration_are_excluded_with_a_reason(results):
    folder = results / "phase5-20261105T090000Z"
    lines = [json.loads(x) for x in (folder / "manifest.jsonl").read_text().splitlines()]
    first, agentic = lines[1], next(x for x in lines if x.get("pipeline") == "agentic")
    for e, change in ((first, lambda r: r["code"].update(git_commit="d" * 40)),
                      (agentic, lambda r: r["decision_layer"]["agents"]["qa"].update(definition_sha256="0" * 64))):
        path = folder / "runs" / f"{e['id']}.json"
        record = json.loads(path.read_text())
        change(record)
        path.write_text(json.dumps(record))
    release = folder / "deployments" / "deploy-20261104T170224Z-9b9a34.json"
    release.unlink()
    data = analysis.included(analysis.load_sessions(results))
    reasons = sorted(e["reason"] for e in data["excluded"])
    assert reasons == ["agents differ from the frozen definitions", f"commit dddddddddddd, not {COMMIT[:12]}",
                       "no deployment report (local copy missing)"]


def test_a_release_that_changed_nothing_is_excluded_with_its_reason(results):
    path = results / "phase5-20261105T090000Z" / "deployments" / "deploy-20261104T165748Z-59f807.json"
    report = json.loads(path.read_text())
    report["outcome"]["status"] = "unchanged"
    path.write_text(json.dumps(report))
    data = analysis.included(analysis.load_sessions(results))
    assert [(e["id"], e["reason"]) for e in data["excluded"]] == [("deploy-20261104T165748Z-59f807",
                                                                   analysis.UNCHANGED_RELEASE)]
    assert [r["id"] for r in data["releases"]] == ["deploy-20261104T170224Z-9b9a34"]


def test_a_cut_short_repeat_is_excluded_and_its_full_rerun_counts(results, tmp_path):
    runs = [as_phase5_run(p) for p in CLASSIC[:3]]
    write_session(results, "phase5-20261105T080000Z", [(d, entry(d, n)) for n, d in enumerate(runs, 1)],
                  end="interrupted")
    data = analysis.included(analysis.load_sessions(results))
    assert len(data["runs"]) == 17
    assert [e["reason"] for e in data["excluded"]] == ["repeat cut short in this session"] * 3


def test_a_failed_attempt_is_kept_apart_and_the_rerun_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "CELLS_PER_REPEAT", {"pipeline": 1, "release": 1})
    record = as_phase5_run(CLASSIC[0])
    failed = entry(record, 1) | {"id": None, "status": "no_result", "exit_code": 1}
    write_session(tmp_path, "phase5-x", [(None, failed), (record, entry(record, 1, attempt=2))])
    data = analysis.included(analysis.load_sessions(tmp_path))
    assert [i["attempt"] for i in data["runs"]] == [2] and [e["attempt"] for e in data["earlier"]] == [1]
    h3 = analysis.h3(data["runs"], data["earlier"], analysis.faulty_properties(), {"texts": {}})
    assert h3["reliability"] == {"classic: failed, then run again": 1}


# --- H1 -----------------------------------------------------------------------------------------

def test_classic_detection_is_a_stop_by_the_rule_that_names_the_faulty_property(results):
    data, faulty = analysis.included(analysis.load_sessions(results)), analysis.faulty_properties()
    for item in (i for i in data["runs"] if i["pipeline"] == "classic" and faulty[i["upload"]]):
        record = item["doc"]
        rules = [r for d in record["decisions"] if d["decision"] == "stop" for r in d["details"]["failed_rules"]]
        expected = faulty[item["upload"]] in {analysis.RULE_PROPERTY.get(r) for r in rules}
        assert analysis.detection(record, faulty[item["upload"]], {"texts": {}}, agent_level=False)["detected"] \
            is expected
    rows = analysis.h1(data["runs"], faulty, {"texts": {}})
    classic = [r for r in rows.values() if r["pipeline"] == "classic" and r["faulty_property"]]
    assert sum(r["pipeline_level"]["detected"] for r in classic) == 9  # Block D: 9 of 10 fault runs stopped
    assert all(r["pipeline_level"]["unknown"] == 0 for r in classic)


def test_agent_detection_needs_a_confirmed_label(results):
    data, faulty = analysis.included(analysis.load_sessions(results)), analysis.faulty_properties()
    biased = find(data, "agentic-20261030T213313Z-c922c2")
    prop = faulty[biased["upload"]]
    assert analysis.detection(biased["doc"], prop, {"texts": {}}, agent_level=True)["detected"] is None
    data_concern, training_concern = [c["concern"] for c in biased["doc"]["concerns"]][:2]
    label(results, data_concern, property="group share", topic="a group's share")
    for c in biased["doc"]["concerns"][1:]:
        label(results, c["concern"], property=None, topic="other")
    labels = analysis.load_labels(results)
    result = analysis.detection(biased["doc"], prop, labels, agent_level=True)
    assert result == {"detected": prop == "group share", "stage": "data" if prop == "group share" else None,
                      "stopped": False, "missing_labels": 0}


def test_any_concern_or_escalate_on_a_clean_upload_is_a_false_alarm(results):
    data, faulty = analysis.included(analysis.load_sessions(results)), analysis.faulty_properties()
    clean_agentic = [i for i in data["runs"] if i["pipeline"] == "agentic" and faulty[i["upload"]] is None]
    assert clean_agentic and all(analysis.false_alarm(i["doc"], {"texts": {}})["false_alarm"] for i in clean_agentic)
    clean_classic = [i for i in data["runs"] if i["pipeline"] == "classic" and faulty[i["upload"]] is None]
    assert not any(analysis.false_alarm(i["doc"], {"texts": {}})["false_alarm"] for i in clean_classic)


# --- H2, H3, releases ---------------------------------------------------------------------------

def test_h2_counts_statements_errors_and_misleading_judgements_from_confirmed_labels(results):
    data = analysis.included(analysis.load_sessions(results))
    biased = find(data, "agentic-20261030T213313Z-c922c2")
    summary = analysis.agent_outputs(biased["doc"])["qa"]["approval_summary"]
    label(results, summary, statements=8, factual_errors=0, misleading=True)
    groups = analysis.h2(data["runs"], data["releases"], analysis.load_labels(results))
    g = groups[("approval_summary", "qa_agent", biased["upload"])]
    assert g == {"texts": 1, "unlabelled": 0, "statements": 8, "factual_errors": 0, "misleading": 1, "error_rate": 0.0}
    assert groups[("release_summary", "release_agent", "crash")]["unlabelled"] == 1


def test_notes_on_confirmed_labels_are_listed_not_scored(results):
    data = analysis.included(analysis.load_sessions(results))
    summary = analysis.agent_outputs(find(data, "agentic-20261030T213313Z-c922c2")["doc"])["qa"]["approval_summary"]
    label(results, summary, statements=8, factual_errors=0, misleading=False)
    labels = analysis.load_labels(results)
    labels["texts"][analysis.sha256_text(summary)] |= {"kind": "approval_summary", "where": ["r:qa"],
                                                       "note": "does not mention x"}
    (results / "labels.json").write_text(json.dumps(labels))
    r = analysis.report(results)
    assert r["label_notes"] == [{"sha256": analysis.sha256_text(summary), "kind": "approval_summary",
                                 "occurrences": 1, "stages": ["qa"], "note": "does not mention x"}]
    assert "does not mention x" in analysis.markdown(r)
    assert r["h2"][("approval_summary", "qa_agent", find(data, "agentic-20261030T213313Z-c922c2")["upload"])][
        "misleading"] == 0


def test_h3_measures_time_compute_and_consistency(results):
    data = analysis.included(analysis.load_sessions(results))
    h3 = analysis.h3(data["runs"], data["earlier"], analysis.faulty_properties(), {"texts": {}})
    k = h3["cells"][("agentic", "upload-01", "study")]
    assert k["runs"] == 1 and k["modal_decision_sequence_share"] == 1.0
    assert k["llm_calls"]["median"] == 10 and k["input_tokens"]["median"] == 7021 + 4020 + 14560
    assert k["duration_without_load_s"]["median"] < k["duration_s"]["median"]
    assert h3["cells"][("classic", "upload-01", "study")]["llm_calls"]["median"] == 0


def test_stalls_are_counted_by_latency_and_by_time_per_output_token(results):
    """The pre-registered count also takes a long answer for a stall; the one defined after session 1 does not."""
    data = analysis.included(analysis.load_sessions(results))
    agentic = [i for i in data["runs"] if i["pipeline"] == "agentic"]
    normal = {"latency_s": 2.0, "load_s": 0.005, "output_tokens": 50, "error": None}
    for item in agentic:
        for agent in analysis.agent_outputs(item["doc"]).values():
            agent["llm_calls"] = [dict(normal) for _ in range(4)]
    analysis.agent_outputs(agentic[0]["doc"])["qa"]["llm_calls"] += [
        normal | {"latency_s": 20.0, "output_tokens": 800},  # a long answer at the usual speed
        normal | {"latency_s": 20.0},  # a stall
        normal | {"latency_s": 30.0, "load_s": 25.0}]  # a model load: neither
    reliability = analysis.h3(agentic, [], analysis.faulty_properties(), {"texts": {}})["reliability"]
    assert reliability["agentic: stalls"] == 2
    assert reliability[f"agentic: {analysis.TOKEN_STALLS}"] == 1


def test_the_canary_share_is_reported_per_healthy_release_and_pooled(results):
    data = analysis.included(analysis.load_sessions(results))
    table = analysis.releases_table(data["releases"])
    assert table["canary"] == [{"deployment_id": "deploy-20261104T165748Z-59f807", "layer": "agentic",
                                "canary": 11, "requests": 24}]
    assert table["canary_pooled"] | {"ci95": None} == {"canary": 11, "requests": 24, "share": 0.458,
                                                       "ci95": None, "configured": 0.25}
    crash = table["groups"][("agentic", "crash")]
    assert dict(crash["outcomes"]) == {"rolled_back": 1} and dict(crash["decided_by"]) == {"release_agent": 1}


# --- commands -----------------------------------------------------------------------------------

def test_texts_adds_each_distinct_text_once_and_keeps_labels(results):
    first = analysis.update_labels(results)
    assert first["added"] == first["total"] > 0 and first["unconfirmed"] == first["total"]
    labels = analysis.load_labels(results)
    key = next(iter(labels["texts"]))
    labels["texts"][key] |= {"label": {"property": None, "topic": "x"}, "confirmed": True}
    (results / "labels.json").write_text(json.dumps(labels))
    second = analysis.update_labels(results)
    assert second == {"added": 0, "total": first["total"], "unconfirmed": first["total"] - 1}
    assert analysis.load_labels(results)["texts"][key]["confirmed"] is True
    kinds = {e["kind"] for e in labels["texts"].values()}
    assert {"concern", "approval_summary", "release_summary", "release_concern"} <= kinds


def test_report_writes_markdown_and_json(results, tmp_path):
    out = tmp_path / "analysis"
    assert analysis.main(["report", "--results", str(results), "--out", str(out)]) == 0
    text = (out / "report.md").read_text()
    for heading in ("## H1: detection", "### False alarms", "## H2", "## H3", "## Releases",
                    "### Canary share", "## Excluded"):
        assert heading in text
    assert "Pooled: 11 of 24" in text
    assert "0/1, 1 waiting for labels" in text  # the biased sample's concerns are not labelled here
    assert "### Notes on confirmed labels (descriptive, not scored)\n\n- none" in text
    assert f"- agentic: {analysis.TOKEN_STALLS}: " in text  # reported even when zero
    assert json.loads((out / "report.json").read_text())["counts"]["runs"] == 17


def test_no_upload_to_scenario_mapping_in_the_analysis_code():
    source = (ROOT / "experiments" / "phase5_analysis.py").read_text()
    for upload in batch.UPLOADS:
        assert upload not in source
    assert copy.deepcopy(analysis.SCENARIO_PROPERTY)  # scenario names only, mapped to uploads at run time
