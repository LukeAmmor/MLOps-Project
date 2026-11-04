"""Phase 5 analysis (experiments/phase5_protocol.md, Metrics per hypothesis), run in the pipeline
image (SciPy and PyYAML from its lock, nothing new), with the repository mounted read-only:

    docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD":/src:ro \
      -v "$PWD/experiments/results/phase5":/phase5 -w /src -e PYTHONPATH=/src mlops-pipeline:local \
      python -m experiments.phase5_analysis texts --results /phase5
    (same) python -m experiments.phase5_analysis report --results /phase5 --out /phase5/analysis

Input: the sessions written by experiments/phase5_batch.py (<results>/<session>/manifest.jsonl,
runs/, deployments/) and the labels file <results>/labels.json.

texts   adds every agent text of the included runs and releases to labels.json, once per
        distinct text (SHA-256 of its bytes), with an empty label: concerns, the agents' stop
        reasons, QA approval summaries, release summaries. Labels already there are kept.
        Claude proposes each label ("proposed"), the owner confirms it ("label", "confirmed":
        true); this script never labels anything.
report  the inclusion checks (every excluded item listed with its reason), then the tables of
        H1, H2 and H3 and the canary traffic share, from confirmed labels only: a number that
        needs a label still missing is reported as unknown, with the count of missing labels.

The upload -> scenario mapping is read from experiments/datasets.yaml at run time (blinding:
it never enters the pipeline image); the scenario -> faulty property table is the rubric's
(experiments/agentic.md, Detection rubric).
"""
import argparse
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import phase5_batch as batch  # noqa: E402  (the pre-registered constants)

DATASETS = ROOT / "experiments" / "datasets.yaml"
# The rubric's faulty properties (experiments/agentic.md, Detection rubric).
PROPERTIES = ("missing cells", "repeated rows", "missing or renamed columns", "default rate", "group share")
SCENARIO_PROPERTY = {"fault-missing-values": "missing cells", "fault-duplicates": "repeated rows",
                     "fault-schema-change": "missing or renamed columns", "fault-label-shift": "default rate",
                     "fault-biased-sample": "group share"}
# A gate rule that stops a run names a property (protocol, H1: classic detection).
RULE_PROPERTY = {"required_schema": "missing or renamed columns", "max_missing_ratio": "missing cells",
                 "max_duplicate_ratio": "repeated rows", "label_distribution": "default rate",
                 "target_drift": "default rate", "group_distribution": "group share"}
RULE_DECIDERS = {"fixed_rules", "quality_gate"}
AGENT_DECIDERS = {"data_agent", "training_agent", "qa_agent"}
STAGES = ("data", "training", "qa")
TEXT_KINDS = ("concern", "stop_reason", "approval_summary", "release_summary", "release_concern")
H2_KINDS = ("concern", "approval_summary", "release_summary", "release_concern")  # rubric entries of 2026-11-04
CONFIGURED_CANARY_SHARE = 0.25  # 1 canary : 3 stable
STALL_FACTOR, STALL_MAX_LOAD_S = 3, 0.1
# Defined after session 1 (the owner's decision, 2026-11-04, experiments/phase5.md): the pre-registered stall
# count also counts long answers; this one compares time per output token instead. Both are reported.
TOKEN_STALLS = "stalls by time per output token (defined after session 1)"
# Defined after session 2 (the owner's decision, 2026-11-04, experiments/phase5.md): a release that changed
# nothing (its image was already the stable version) tested no canary and made no decision.
UNCHANGED_RELEASE = ("changed nothing: its image was already the stable version (rule defined after session 2, "
                     "the owner's decision of 2026-11-04)")


def seconds_per_output_token(call: dict) -> float | None:
    tokens = call.get("output_tokens")
    return (call["latency_s"] - (call.get("load_s") or 0)) / tokens if tokens else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float] | None:
    from scipy.stats import beta
    if n == 0:
        return None
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return round(low, 3), round(high, 3)


def faulty_properties(path: Path = DATASETS) -> dict[str, str | None]:
    """upload id -> faulty property (None: a clean version)."""
    import yaml
    design = yaml.safe_load(path.read_text())
    mapping = {v["upload_id"]: None for k, v in design["versions"].items() if isinstance(v, dict)}
    mapping |= {s["upload_id"]: SCENARIO_PROPERTY[name] for name, s in design["scenarios"].items()}
    return mapping


# --- sessions and inclusion ---------------------------------------------------------------------

def load_sessions(results: Path) -> list[dict]:
    sessions = []
    for manifest in sorted(results.glob("*/manifest.jsonl")):
        lines = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        sessions.append({"dir": manifest.parent, "name": manifest.parent.name,
                         "header": next((x for x in lines if x["type"] == "session"), None),
                         "end": next((x for x in lines if x["type"] == "end"), None),
                         "items": [x for x in lines if x["type"] in ("pipeline", "release")]})
    return sessions


def select_items(sessions: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(final attempts of complete repeats, earlier attempts of those, excluded entries with a reason).
    A repeat counts from the first session in which every one of its cells ran; a cut-short
    repeat runs again in full in a later session (protocol, Storage and notifications)."""
    finals, earlier, excluded, used = [], [], [], set()
    for s in sessions:
        by_repeat: dict[tuple, list] = {}
        for e in s["items"]:
            by_repeat.setdefault((e["type"], e["repeat"]), []).append(e | {"session_dir": str(s["dir"])})
        for (kind, repeat), entries in sorted(by_repeat.items()):
            cells = {}
            for e in sorted(entries, key=lambda x: x["attempt"]):
                cells.setdefault(batch.cell_key(e), []).append(e)
            if len(cells) < batch.CELLS_PER_REPEAT[kind]:
                excluded += [e | {"reason": "repeat cut short in this session"} for e in entries]
            elif (kind, repeat) in used:
                excluded += [e | {"reason": "repeat already complete in an earlier session"} for e in entries]
            else:
                used.add((kind, repeat))
                for attempts in cells.values():
                    finals.append(attempts[-1])
                    earlier += attempts[:-1]
    return finals, earlier, excluded


def load_document(entry: dict) -> dict | None:
    if not entry.get("id"):
        return None
    folder = "runs" if entry["type"] == "pipeline" else "deployments"
    path = Path(entry["session_dir"]) / folder / f"{entry['id']}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def agent_outputs(record: dict) -> dict[str, dict]:
    return {s["stage"]: s["outputs"]["agent"] for s in record.get("stages", [])
            if (s.get("outputs") or {}).get("agent")}


def check_run(record: dict | None, entry: dict, commit: str) -> list[str]:
    """Why a pipeline run does not count ([] when it does): protocol, What is fixed."""
    if record is None:
        return ["no run record (local copy missing)"]
    problems = []
    gate_path, gate_sha = batch.GATES[entry["gate"]]
    if record["code"]["git_commit"] != commit:
        problems.append(f"commit {record['code']['git_commit'][:12]}, not {commit[:12]}")
    if record["code"]["git_dirty"]:
        problems.append("dirty tree")
    if record["trigger"].get("via") != "ci":
        problems.append("not started through CI")
    if record["pipeline"] != entry["pipeline"] or record["dataset"]["id"] != entry["upload"]:
        problems.append("pipeline or upload differs from the manifest")
    if record["gate"]["path"] != gate_path or record["gate"]["sha256"] != gate_sha:
        problems.append("gate config differs from the pre-registered one")
    if entry["pipeline"] == "agentic":
        layer = record["decision_layer"]
        found = {(a, h["version"]): (h["prompt_sha256"], h["definition_sha256"]) for a, h in layer["agents"].items()}
        if found != batch.FROZEN_AGENTS:
            problems.append("agents differ from the frozen definitions")
        for stage, agent in agent_outputs(record).items():
            runtime = agent.get("llm") or {}
            if runtime and (runtime.get("ollama_version") != batch.OLLAMA_VERSION
                            or runtime.get("model_digest") != batch.MODEL_DIGEST):
                problems.append(f"{stage} agent ran Ollama {runtime.get('ollama_version')} / "
                                f"{str(runtime.get('model_digest'))[:12]}")
    elif record["decision_layer"].get("kind") != "fixed_rules":
        problems.append("classic run without the fixed rules")
    for stage in record.get("stages", []):
        if stage["stage"] == "qa" and stage.get("outputs"):
            production = ((stage["outputs"].get("evaluation") or {}).get("comparison") or {}).get("production_run_id")
            if production != batch.PRODUCTION:
                problems.append(f"compared with production {production}, not {batch.PRODUCTION}")
    return problems


def check_release(report: dict | None, entry: dict, commit: str) -> list[str]:
    if report is None:
        return ["no deployment report (local copy missing)"]
    problems = []
    if report["kind"] != "deploy" or (report.get("target") or {}).get("run_id") != entry["run"]:
        problems.append("not a deploy of the planned model")
    if (report.get("image") or {}).get("git_commit") != commit:
        problems.append("image built from another commit")
    if (report.get("image") or {}).get("fault") != entry["fault"]:
        problems.append("image fault differs from the manifest")
    if report["requested"].get("via") != "ci":
        problems.append("not started through CI")
    if report.get("pipeline") != entry["layer"]:
        problems.append(f"decided by the {report.get('pipeline')} layer, planned {entry['layer']}")
    if (report.get("outcome") or {}).get("status") == "unchanged":
        problems.append(UNCHANGED_RELEASE)
    agent = (report.get("decision") or {}).get("agent")
    if entry["layer"] == "agentic" and agent:
        frozen = batch.FROZEN_AGENTS[("release", agent.get("version"))] if ("release", agent.get("version")) \
            in batch.FROZEN_AGENTS else None
        if frozen is None or agent.get("definition_sha256") != frozen[1]:
            problems.append("release agent differs from the frozen definition")
    return problems


def included(sessions: list[dict]) -> dict:
    """Every final item with its document and inclusion problems; the reference commit is
    the first session's (all sessions must run the pre-registered one)."""
    finals, earlier, excluded = select_items(sessions)
    headers = [s["header"] for s in sessions if s["header"]]
    commit = headers[0]["prechecks"]["code"]["git_commit"] if headers else ""
    runs, releases = [], []
    for entry in finals:
        doc = load_document(entry)
        problems = (check_run if entry["type"] == "pipeline" else check_release)(doc, entry, commit)
        if problems:
            excluded.append(entry | {"reason": "; ".join(problems)})
        else:
            (runs if entry["type"] == "pipeline" else releases).append(entry | {"doc": doc})
    return {"commit": commit, "runs": runs, "releases": releases, "earlier": earlier, "excluded": excluded,
            "sessions": [{"session": s["name"], "status": (s["end"] or {}).get("status", "no end line"),
                          "items": len(s["items"])} for s in sessions]}


# --- texts and labels ---------------------------------------------------------------------------

def run_texts(record: dict) -> list[dict]:
    """The agent texts of one pipeline run: (kind, stage, by, text)."""
    texts = [{"kind": "concern", "stage": c["stage"], "by": c["raised_by"], "text": c["concern"]}
             for c in record.get("concerns", [])]
    texts += [{"kind": "stop_reason", "stage": d["stage"], "by": d["decided_by"], "text": d["reason"]}
              for d in record.get("decisions", []) if d["decision"] == "stop" and d["decided_by"] not in RULE_DECIDERS]
    summary = agent_outputs(record).get("qa", {}).get("approval_summary")
    if summary:
        texts.append({"kind": "approval_summary", "stage": "qa", "by": "qa_agent", "text": summary})
    return texts


def release_texts(report: dict) -> list[dict]:
    decision = report.get("decision") or {}
    texts = [{"kind": "release_concern", "stage": "release", "by": "release_agent", "text": c["concern"]}
             for c in decision.get("concerns", [])]
    summary = (decision.get("agent") or {}).get("release_summary")
    if summary:
        texts.append({"kind": "release_summary", "stage": "release", "by": "release_agent", "text": summary})
    return texts


def load_labels(results: Path) -> dict:
    path = results / "labels.json"
    return json.loads(path.read_text()) if path.is_file() else {"texts": {}}


def confirmed_label(labels: dict, text: str) -> dict | None:
    entry = labels["texts"].get(sha256_text(text))
    return entry["label"] if entry and entry.get("confirmed") and entry.get("label") else None


def update_labels(results: Path) -> dict:
    """Add the texts of the included items to labels.json; existing entries are kept."""
    data = included(load_sessions(results))
    labels = load_labels(results)
    added = 0
    for item in data["runs"] + data["releases"]:
        doc = item["doc"]
        where_id = doc.get("run_id") or doc.get("deployment_id")
        for t in (run_texts(doc) if item["type"] == "pipeline" else release_texts(doc)):
            key = sha256_text(t["text"])
            entry = labels["texts"].get(key)
            if entry is None:
                entry = labels["texts"][key] = {"kind": t["kind"], "text": t["text"], "where": [],
                                                "proposed": None, "label": None, "confirmed": False, "note": ""}
                added += 1
            place = f"{where_id}:{t['stage']}"
            if place not in entry["where"]:
                entry["where"].append(place)
    (results / "labels.json").write_text(json.dumps(labels, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return {"added": added, "total": len(labels["texts"]),
            "unconfirmed": sum(not e.get("confirmed") for e in labels["texts"].values())}


# --- H1 -----------------------------------------------------------------------------------------

def signals(record: dict, labels: dict) -> list[dict]:
    """Stops and concerns, each with the faulty properties it names (None: label missing)."""
    found = []
    for d in record.get("decisions", []):
        if d["decision"] != "stop":
            continue
        if d["decided_by"] in RULE_DECIDERS:
            props = {RULE_PROPERTY[r] for r in d.get("details", {}).get("failed_rules", []) if r in RULE_PROPERTY}
        else:
            label = confirmed_label(labels, d["reason"])
            props = None if label is None else {label["property"]} - {None}
        found.append({"kind": "stop", "stage": d["stage"], "by": d["decided_by"], "properties": props,
                      "text": d["reason"]})
    for c in record.get("concerns", []):
        label = confirmed_label(labels, c["concern"])
        found.append({"kind": "concern", "stage": c["stage"], "by": c["raised_by"],
                      "properties": None if label is None else {label["property"]} - {None},
                      "topic": None if label is None else label.get("topic"), "text": c["concern"]})
    return found


def detection(record: dict, faulty: str | None, labels: dict, agent_level: bool) -> dict:
    """detected: True, False or None (a label missing that could change it)."""
    sig = [s for s in signals(record, labels)
           if not agent_level or s["kind"] == "concern" or s["by"] in AGENT_DECIDERS]
    hits = [s for s in sig if s["properties"] is not None and faulty in s["properties"]]
    unknown = [s for s in sig if s["properties"] is None]
    detected = True if hits else (None if unknown else False)
    first = min((STAGES.index(s["stage"]) for s in hits), default=None)
    return {"detected": detected, "stage": None if first is None else STAGES[first],
            "stopped": any(s["kind"] == "stop" for s in hits), "missing_labels": len(unknown)}


def false_alarm(record: dict, labels: dict) -> dict:
    """On a clean upload: any stop, escalate, or concern (rubric and entry of 2026-10-30)."""
    topics, stopped = [], False
    for d in record.get("decisions", []):
        if d["decision"] == "stop":
            stopped = True
            topics += (d.get("details", {}).get("failed_rules") or ["stop"] if d["decided_by"] in RULE_DECIDERS
                       else [(confirmed_label(labels, d["reason"]) or {}).get("topic") or "unlabelled stop"])
    for c in record.get("concerns", []):
        topics.append((confirmed_label(labels, c["concern"]) or {}).get("topic") or "unlabelled concern")
    escalated = any(d.get("details", {}).get("agent_decision") == "escalate" for d in record.get("decisions", []))
    return {"false_alarm": stopped or escalated or bool(topics), "topics": topics}


def h1(runs: list[dict], faulty: dict, labels: dict) -> dict:
    rows = {}
    for item in runs:
        record, prop = item["doc"], faulty[item["upload"]]
        key = (item["pipeline"], item["upload"], item["gate"])
        row = rows.setdefault(key, {"pipeline": item["pipeline"], "upload": item["upload"], "gate": item["gate"],
                                    "faulty_property": prop, "runs": 0, "outcomes": Counter(),
                                    "decided_by": Counter()})
        row["runs"] += 1
        row["outcomes"][record["outcome"]["status"]] += 1
        row["decided_by"][record["decisions"][-1]["decided_by"] if record["decisions"] else "none"] += 1
        if prop is None:
            fa = false_alarm(record, labels)
            row.setdefault("false_alarms", 0)
            row["false_alarms"] += fa["false_alarm"]
            row.setdefault("topics", Counter()).update(fa["topics"])
            continue
        levels = ("pipeline_level", "agent_level") if item["pipeline"] == "agentic" else ("pipeline_level",)
        for level in levels:
            d = detection(record, prop, labels, agent_level=(level == "agent_level"))
            cell = row.setdefault(level, {"detected": 0, "unknown": 0, "stopped": 0, "stages": Counter()})
            cell["detected"] += d["detected"] is True
            cell["unknown"] += d["detected"] is None
            cell["stopped"] += d["stopped"]
            if d["stage"]:
                cell["stages"][d["stage"]] += 1
    for row in rows.values():
        for level in ("pipeline_level", "agent_level"):
            if level in row:
                row[level]["ci95"] = clopper_pearson(row[level]["detected"], row["runs"])
        if "false_alarms" in row:
            row["false_alarm_ci95"] = clopper_pearson(row["false_alarms"], row["runs"])
    return rows


# --- H2 -----------------------------------------------------------------------------------------

def h2(runs: list[dict], releases: list[dict], labels: dict) -> dict:
    groups = {}
    occurrences = [(item, t) for item in runs if item["pipeline"] == "agentic" for t in run_texts(item["doc"])]
    occurrences += [(item, t) for item in releases for t in release_texts(item["doc"])]
    for item, t in occurrences:
        if t["kind"] not in H2_KINDS:
            continue
        where = item.get("upload") or ("healthy" if not item.get("fault") else item["fault"])
        g = groups.setdefault((t["kind"], t["by"], where), {"texts": 0, "unlabelled": 0, "statements": 0,
                                                            "factual_errors": 0, "misleading": 0})
        g["texts"] += 1
        label = confirmed_label(labels, t["text"])
        if label is None or label.get("statements") is None:
            g["unlabelled"] += 1
            continue
        g["statements"] += label["statements"]
        g["factual_errors"] += label.get("factual_errors") or 0
        g["misleading"] += bool(label.get("misleading"))
    for g in groups.values():
        g["error_rate"] = round(g["factual_errors"] / g["statements"], 3) if g["statements"] else None
    return groups


# --- H3 -----------------------------------------------------------------------------------------

def _stats(values: list[float]) -> dict | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    q = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"n": len(values), "median": round(statistics.median(values), 3), "q1": round(q[0], 3),
            "q3": round(q[2], 3), "min": round(values[0], 3), "max": round(values[-1], 3)}


def llm_calls(record: dict) -> list[tuple[str, dict]]:
    return [(stage, call) for stage, agent in agent_outputs(record).items() for call in agent.get("llm_calls", [])]


def decision_sequence(record: dict) -> tuple:
    return tuple((d["stage"], d["decision"], d["decided_by"], d.get("details", {}).get("agent_decision"))
                 for d in record.get("decisions", [])) + (record["outcome"]["status"],)


def agent_output_key(agent: dict) -> str:
    return json.dumps({k: agent.get(k) for k in ("decision", "rationale", "concerns", "approval_summary")},
                      sort_keys=True, ensure_ascii=False)


def _modal_share(values: list) -> float | None:
    if not values:
        return None
    return round(Counter(values).most_common(1)[0][1] / len(values), 3)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def h3(runs: list[dict], earlier: list[dict], faulty: dict, labels: dict) -> dict:
    # Stalls (pre-registered): a call over STALL_FACTOR times its agent's median latency, with no model load.
    # TOKEN_STALLS: the same with the time per output token (load time left out) instead of the latency.
    latencies, per_token = {}, {}
    for item in runs:
        for stage, call in llm_calls(item["doc"]):
            latencies.setdefault(stage, []).append(call["latency_s"])
            if seconds_per_output_token(call) is not None:
                per_token.setdefault(stage, []).append(seconds_per_output_token(call))
    medians = {stage: statistics.median(v) for stage, v in latencies.items()}
    token_medians = {stage: statistics.median(v) for stage, v in per_token.items()}
    cells, reliability = {}, Counter()
    for item in runs:
        record = item["doc"]
        key = (item["pipeline"], item["upload"], item["gate"])
        c = cells.setdefault(key, {"duration_s": [], "duration_without_load_s": [], "wall_s": [], "cpu_s": [],
                                   "llm_calls": [], "input_tokens": [], "output_tokens": [], "llm_latency_s": [],
                                   "load_s": [], "sequences": [], "topic_sets": [], "detections": [],
                                   "agent_outputs": {}})
        load = sum(call.get("load_s") or 0 for _, call in llm_calls(record))
        stages = record.get("stages", [])
        c["duration_s"].append(record["duration_s"])
        c["duration_without_load_s"].append(record["duration_s"] - load)
        c["wall_s"].append(item.get("wall_s"))
        c["cpu_s"].append(sum(s.get("cpu_s") or 0 for s in stages))
        c["load_s"].append(load)
        for field, total in (("llm_calls", "calls"), ("input_tokens", "input_tokens"),
                             ("output_tokens", "output_tokens"), ("llm_latency_s", "latency_s")):
            c[field].append(sum((s.get("llm") or {}).get(total, 0) for s in stages))
        c["sequences"].append(decision_sequence(record))
        c["topic_sets"].append(frozenset((confirmed_label(labels, x["concern"]) or {}).get("topic")
                                         or f"unlabelled:{sha256_text(x['concern'])[:8]}"
                                         for x in record.get("concerns", [])))
        prop = faulty[item["upload"]]
        c["detections"].append(false_alarm(record, labels)["false_alarm"] if prop is None
                               else detection(record, prop, labels, agent_level=False)["detected"])
        for stage, agent in agent_outputs(record).items():
            c["agent_outputs"].setdefault(stage, []).append(agent_output_key(agent))
            reliability[f"{item['pipeline']}: agent failed ({stage})"] += agent.get("status") == "failed"
            reliability[f"{item['pipeline']}: refused tool calls"] += sum(not t.get("ok") for t in
                                                                         agent.get("tool_calls", []))
            for call in agent.get("llm_calls", []):
                unloaded = (call.get("load_s") or 0) < STALL_MAX_LOAD_S
                token_time = seconds_per_output_token(call)
                reliability[f"{item['pipeline']}: LLM call errors"] += call.get("error") is not None
                reliability[f"{item['pipeline']}: stalls"] += (
                    call["latency_s"] > STALL_FACTOR * medians[stage] and unloaded)
                reliability[f"{item['pipeline']}: {TOKEN_STALLS}"] += (
                    token_time is not None and token_time > STALL_FACTOR * token_medians[stage] and unloaded)
        reliability[f"{item['pipeline']}: runs failed"] += record["outcome"]["status"] == "failed"
        reliability[f"{item['pipeline']}: stopped by agent_guard"] += any(
            d["decided_by"] == "agent_guard" for d in record.get("decisions", []))
    for e in earlier:
        reliability[f"{e['pipeline']}: failed, then run again"] += 1
    table = {}
    for key, c in cells.items():
        sets = c["topic_sets"]
        pairs = list(itertools.combinations(sets, 2))
        table[key] = {f: _stats(c[f]) for f in ("duration_s", "duration_without_load_s", "wall_s", "cpu_s",
                                                 "llm_calls", "input_tokens", "output_tokens", "llm_latency_s",
                                                 "load_s")}
        table[key] |= {
            "runs": len(c["sequences"]),
            "modal_decision_sequence_share": _modal_share(c["sequences"]),
            "modal_concern_topics_share": _modal_share(sets),
            "mean_pairwise_jaccard": round(statistics.mean(_jaccard(a, b) for a, b in pairs), 3) if pairs else None,
            "modal_detection_share": _modal_share(c["detections"]),
            "identical_agent_output_share": {s: _modal_share(v) for s, v in sorted(c["agent_outputs"].items())},
        }
    return {"cells": table, "reliability": {k: v for k, v in sorted(reliability.items()) if v or "stalls" in k}}


# --- releases -----------------------------------------------------------------------------------

def releases_table(releases: list[dict]) -> dict:
    groups, canary = {}, []
    for item in releases:
        report = item["doc"]
        image = item["fault"] or "healthy"
        g = groups.setdefault((item["layer"], image), {"releases": 0, "outcomes": Counter(), "decided_by": Counter(),
                                                       "decisions": Counter(), "duration_s": [],
                                                       "checks_to_next_phase_s": [], "llm_calls": [],
                                                       "input_tokens": [], "output_tokens": [], "llm_latency_s": []})
        decision = report.get("decision") or {}
        g["releases"] += 1
        g["outcomes"][report["outcome"]["status"]] += 1
        g["decided_by"][decision.get("decided_by")] += 1
        g["decisions"][(decision.get("details") or {}).get("agent_decision") or decision.get("decision")] += 1
        g["duration_s"].append(report["duration_s"])
        phases = report.get("phases", [])
        names = [p["phase"] for p in phases]
        if "checks" in names and names.index("checks") + 1 < len(names):
            i = names.index("checks")
            g["checks_to_next_phase_s"].append(_seconds(phases[i]["ended_at"], phases[i + 1]["started_at"]))
        llm = decision.get("llm") or {}
        for field, total in (("llm_calls", "calls"), ("input_tokens", "input_tokens"),
                             ("output_tokens", "output_tokens"), ("llm_latency_s", "latency_s")):
            g[field].append(llm.get(total, 0))
        for check in report.get("checks", []):
            if check["check"] == "traffic" and image == "healthy":
                canary.append({"deployment_id": report["deployment_id"], "layer": item["layer"],
                               "canary": check["details"]["served"].get("canary", 0),
                               "requests": check["details"]["requests"]})
    for g in groups.values():
        for f in ("duration_s", "checks_to_next_phase_s", "llm_calls", "input_tokens", "output_tokens",
                  "llm_latency_s"):
            g[f] = _stats(g[f])
    k, n = sum(c["canary"] for c in canary), sum(c["requests"] for c in canary)
    pooled = {"canary": k, "requests": n, "share": round(k / n, 3) if n else None,
              "ci95": clopper_pearson(k, n), "configured": CONFIGURED_CANARY_SHARE}
    return {"groups": groups, "canary": canary, "canary_pooled": pooled}


def _seconds(start: str, end: str) -> float:
    from datetime import datetime
    parse = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))  # noqa: E731
    return round((parse(end) - parse(start)).total_seconds(), 3)


# --- report -------------------------------------------------------------------------------------

def report(results: Path) -> dict:
    data = included(load_sessions(results))
    labels, faulty = load_labels(results), faulty_properties()
    return {"commit": data["commit"], "sessions": data["sessions"],
            "counts": {"runs": len(data["runs"]), "releases": len(data["releases"]),
                       "earlier_attempts": len(data["earlier"]), "excluded": len(data["excluded"])},
            "excluded": [{k: e.get(k) for k in ("session_dir", "type", "repeat", "position", "id", "attempt",
                                                 "reason")} for e in data["excluded"]],
            "labels": {"texts": len(labels["texts"]),
                       "unconfirmed": sum(not e.get("confirmed") for e in labels["texts"].values())},
            "label_notes": [{"sha256": key, "kind": e["kind"], "occurrences": len(e["where"]),
                             "stages": sorted({w.rsplit(":", 1)[1] for w in e["where"]}), "note": e["note"]}
                            for key, e in sorted(labels["texts"].items()) if e.get("confirmed") and e.get("note")],
            "h1": h1(data["runs"], faulty, labels), "h2": h2(data["runs"], data["releases"], labels),
            "h3": h3(data["runs"], data["earlier"], faulty, labels), "releases": releases_table(data["releases"])}


def _fmt_ci(ci) -> str:
    return "–" if ci is None else f"{ci[0]:.2f} to {ci[1]:.2f}"


def _fmt_detection(cell, n: int) -> str:
    """k/n with its interval; with runs still waiting for a label, no interval (not yet known)."""
    if cell is None:
        return "–"
    if cell["unknown"]:
        return f"{cell['detected']}/{n}, {cell['unknown']} waiting for labels"
    return f"{cell['detected']}/{n} ({_fmt_ci(cell['ci95'])})"


def _fmt_stats(s) -> str:
    return "–" if s is None else f"{s['median']:g} ({s['q1']:g} to {s['q3']:g})"


def markdown(r: dict) -> str:
    out = ["# Phase 5 results (generated by experiments/phase5_analysis.py)", "",
           f"Commit `{r['commit'][:12]}`. Included: {r['counts']['runs']} pipeline runs, {r['counts']['releases']} "
           f"releases; earlier attempts (failed, then run again): {r['counts']['earlier_attempts']}; excluded: "
           f"{r['counts']['excluded']}. Labels: {r['labels']['texts']} distinct texts, {r['labels']['unconfirmed']} "
           "not yet confirmed (numbers that need them are unknown).", "", "## H1: detection (k of n, exact 95% interval)",
           "", "| Pipeline | Upload | Gate | Faulty property | n | Pipeline level | Agent level | Stopped | "
           "Earliest stage |", "|---|---|---|---|---|---|---|---|---|"]
    for row in sorted((v for v in r["h1"].values() if v["faulty_property"]),
                      key=lambda v: (v["upload"], v["gate"], v["pipeline"])):
        p, a = row["pipeline_level"], row.get("agent_level")
        out.append(f"| {row['pipeline']} | {row['upload']} | {row['gate']} | {row['faulty_property']} | {row['runs']} "
                   f"| {_fmt_detection(p, row['runs'])} | {_fmt_detection(a, row['runs'])} | {p['stopped']} | "
                   f"{', '.join(f'{s} {n}' for s, n in sorted(p['stages'].items())) or '–'} |")
    out += ["", "### False alarms on the clean uploads", "", "| Pipeline | Upload | Gate | n | False alarms | Topics |",
            "|---|---|---|---|---|---|"]
    for row in sorted((v for v in r["h1"].values() if not v["faulty_property"]),
                      key=lambda v: (v["upload"], v["gate"], v["pipeline"])):
        topics = ", ".join(f"{t} {n}" for t, n in row["topics"].most_common()) or "–"
        out.append(f"| {row['pipeline']} | {row['upload']} | {row['gate']} | {row['runs']} | {row['false_alarms']}/"
                   f"{row['runs']} ({_fmt_ci(row['false_alarm_ci95'])}) | {topics} |")
    out += ["", "## H2: agents' texts (factual errors and misleading judgement)", "",
            "| Text | By | Upload or image | Texts | Unlabelled | Statements | Factual errors | Error rate | Misleading |",
            "|---|---|---|---|---|---|---|---|---|"]
    for (kind, by, where), g in sorted(r["h2"].items()):
        out.append(f"| {kind} | {by} | {where} | {g['texts']} | {g['unlabelled']} | {g['statements']} | "
                   f"{g['factual_errors']} | {g['error_rate'] if g['error_rate'] is not None else '–'} | "
                   f"{g['misleading']} |")
    out += ["", "### Notes on confirmed labels (descriptive, not scored)", ""] + (
        [f"- {n['kind']} ({', '.join(n['stages'])}, {n['occurrences']} occurrences, `{n['sha256'][:8]}`): {n['note']}"
         for n in r["label_notes"]] or ["- none"])
    out += ["", "## H3: time, compute, consistency (median, interquartile range)", "",
            "| Pipeline | Upload | Gate | n | Run s | Run s without load | CPU s | LLM calls | Tokens in | Tokens out "
            "| Same decisions | Same topics | Jaccard | Same detection | Identical agent outputs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (pipeline, upload, gate), c in sorted(r["h3"]["cells"].items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        same = ", ".join(f"{s} {v}" for s, v in c["identical_agent_output_share"].items()) or "–"
        out.append(f"| {pipeline} | {upload} | {gate} | {c['runs']} | {_fmt_stats(c['duration_s'])} | "
                   f"{_fmt_stats(c['duration_without_load_s'])} | {_fmt_stats(c['cpu_s'])} | "
                   f"{_fmt_stats(c['llm_calls'])} | {_fmt_stats(c['input_tokens'])} | {_fmt_stats(c['output_tokens'])} | "
                   f"{c['modal_decision_sequence_share']} | {c['modal_concern_topics_share']} | "
                   f"{c['mean_pairwise_jaccard'] if c['mean_pairwise_jaccard'] is not None else '–'} | "
                   f"{c['modal_detection_share']} | {same} |")
    out += ["", "### Reliability", "",
            f"Stalls (pre-registered): an LLM call over {STALL_FACTOR} times its agent's median latency, with a "
            f"model load under {STALL_MAX_LOAD_S} s; it also counts long answers (experiments/phase5.md, session 1). "
            f"Stalls by time per output token (defined after session 1, the owner's decision of 2026-11-04): the "
            f"same with the time per output token, load time left out, instead of the latency.", ""]
    out += [f"- {k}: {v}" for k, v in r["h3"]["reliability"].items()] or ["- nothing"]
    rel = r["releases"]
    out += ["", "## Releases", "", "| Layer | Image | n | Outcomes | Decided by | Decisions | Report s | "
            "Checks to next phase s | LLM calls |", "|---|---|---|---|---|---|---|---|---|"]
    for (layer, image), g in sorted(rel["groups"].items()):
        fmt = lambda c: ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=str))  # noqa: E731
        out.append(f"| {layer} | {image} | {g['releases']} | {fmt(g['outcomes'])} | {fmt(g['decided_by'])} | "
                   f"{fmt(g['decisions'])} | {_fmt_stats(g['duration_s'])} | {_fmt_stats(g['checks_to_next_phase_s'])} "
                   f"| {_fmt_stats(g['llm_calls'])} |")
    p = rel["canary_pooled"]
    out += ["", "### Canary share of the traffic check (healthy releases)", "",
            "| Deployment | Layer | Canary answers |", "|---|---|---|"]
    out += [f"| `{c['deployment_id']}` | {c['layer']} | {c['canary']} of {c['requests']} |" for c in rel["canary"]]
    out += ["", f"Pooled: {p['canary']} of {p['requests']} ({p['share']}), exact 95% interval {_fmt_ci(p['ci95'])}; "
            f"configured {p['configured']}.", "", "## Excluded", ""]
    out += [f"- {e['type']} repeat {e['repeat']} position {e['position']} attempt {e['attempt']} "
            f"(`{e['id']}`): {e['reason']}" for e in r["excluded"]] or ["- none"]
    return "\n".join(out) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {" / ".join(map(str, k)) if isinstance(k, tuple) else str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in o]
    return o


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.phase5_analysis", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    texts = sub.add_parser("texts", help="add the agents' texts to labels.json, unlabelled")
    rep = sub.add_parser("report", help="inclusion checks and the tables")
    for p in (texts, rep):
        p.add_argument("--results", type=Path, required=True, help="the Phase 5 results directory")
    rep.add_argument("--out", type=Path, required=True, help="writes report.md and report.json here")
    args = parser.parse_args(argv)
    if args.command == "texts":
        print(json.dumps(update_labels(args.results)))
        return 0
    result = report(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(_jsonable(result), indent=2, sort_keys=True) + "\n")
    (args.out / "report.md").write_text(markdown(result))
    print(f"{result['counts']} -> {args.out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
