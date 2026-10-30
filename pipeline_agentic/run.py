"""Agentic pipeline orchestrator, run on the host (standard library only).

Phase 4 Block I: only the data stage has its agent, so a run covers the data stage only:

    python3 -m pipeline_agentic.run --upload upload-01 --stage data --out experiments/results/block_i

A run is prepared exactly as in the classic pipeline (pipeline_classic/run.py: committed
tree, image built from that commit, healthy services, gate named by path and SHA-256).
The data stage runs in the data container, with the data identity, as
`python -m pipeline_agentic.steps data`. The orchestrator then checks that the agent ran
the definition this commit records (agents/definitions.py hashes, in decision_layer).

The result is the run record so far, built with the shared run-record code
(tools/run_record.py, pipeline_classic/run.py record_stage), its outcome not set, written
to --out only. It is not stored in reports/runs/, which holds complete runs and is
write-once, and nothing is announced. Full runs, stored and announced like classic ones,
come with the training and QA agents (Block J).

Exit code: 0 the upload goes on (proceed, or escalate), 2 stopped by a decision, 1 failed.
"""
import argparse
import json
import sys
from pathlib import Path

from agents import definitions
from pipeline_classic import run as classic

PIPELINE = "agentic"
STEPS_MODULE = "pipeline_agentic.steps"
STAGES = {"data": "data"}  # stage -> step; Block I
SCOPE = ("data stage only (Phase 4 Block I): the run record so far, not a complete run, "
         "not stored in reports/runs/")


def check_definition(record: dict, stage: str) -> None:
    """The agent in the image ran the definition this commit records, or the run fails."""
    agent = record["stages"][-1]["outputs"].get("agent") or {}
    expected = record["decision_layer"]["agents"][agent.get("agent", stage)]
    if agent.get("definition_sha256") != expected["definition_sha256"]:
        raise classic.PipelineError(f"{stage}: the agent ran definition {agent.get('definition_sha256')}, "
                                    f"this commit records {expected['definition_sha256']}")


def execute_stage(*, stage: str, upload_id: str, gate: dict, author: str, via: str, code: dict,
                  runner=None, ci_run: str | None = None) -> tuple[dict, dict]:
    """Run one stage of a new agentic run: (run record so far, stage result).
    `runner(stage, step, inputs)` runs it in its container; tests pass a fake."""
    if runner is None:
        def runner(name, step, inputs):
            return classic.run_stage(name, step, inputs, module=STEPS_MODULE)
    record = classic.start_record(pipeline=PIPELINE, decision_layer=definitions.decision_layer(),
                                  upload_id=upload_id, gate=gate, author=author, via=via, code=code, ci_run=ci_run)
    inputs = {"run_id": record["run_id"], "upload_id": upload_id, "gate": gate}
    ok, result = classic.record_stage(record, stage, STAGES[stage], runner(stage, STAGES[stage], inputs))
    if ok:
        check_definition(record, stage)
    return record, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", required=True, help="upload id, e.g. upload-01")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES), help="the stage to run (Block I: data)")
    parser.add_argument("--gate", default=classic.DEFAULT_GATE,
                        help=f"gate config under configs/ (default {classic.DEFAULT_GATE})")
    parser.add_argument("--author", default=None, help="who triggers the run (default: git user.name)")
    parser.add_argument("--out", type=Path, required=True, help="directory for the run record so far")
    parser.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (recorded)")
    args = parser.parse_args()
    if not classic.UPLOAD_ID_PATTERN.match(args.upload):
        raise classic.PipelineError(f"invalid upload id {args.upload!r}")
    started_by = classic.trigger(args.author)
    commit, dirty = classic.git_state()
    if dirty and not args.allow_dirty:
        raise classic.PipelineError("uncommitted changes in files that go into the image: commit them or pass "
                                    "--allow-dirty")
    gate = classic.gate_ref(args.gate)
    image_id = classic.build_image(commit)
    classic.check_services()

    record, result = execute_stage(stage=args.stage, upload_id=args.upload, gate=gate, author=started_by["by"],
                                   via=started_by["via"], ci_run=started_by.get("ci_run"),
                                   code={"git_commit": commit, "git_dirty": dirty, "image_id": image_id})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{record['run_id']}.json"
    path.write_text(json.dumps({"scope": SCOPE, "record": record}, indent=2, sort_keys=True) + "\n")

    stage = record["stages"][-1]
    if stage["status"] != "completed":
        print(f"\n{record['run_id']}: {args.stage} failed: {stage['error'].splitlines()[-1]}", file=sys.stderr)
        code = 1
    else:
        decision = result["decision"]
        print(f"\n{record['run_id']}: {args.stage}: {decision['decision']} ({decision['decided_by']}): "
              f"{decision['reason']}", file=sys.stderr)
        for concern in record["concerns"]:
            print(f"  concern: {concern['concern']}", file=sys.stderr)
        code = 2 if decision["decision"] == "stop" else 0
    print(json.dumps({"run_id": record["run_id"], "stage": args.stage, "status": stage["status"],
                      "decision": (result.get("decision") or {}).get("decision"), "llm": stage["llm"],
                      "written": str(path)}))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except classic.PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
