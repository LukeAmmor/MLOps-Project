"""Ask the agent a question at a paused run (standard library only). Streamlit's chat box
replaces this in Block M; the answer comes from the same place (pipeline/flow.py chat).

    python -m host.chat <run_id> "Which option is easiest to explain?" [--by NAME]

The question goes to the container of the step the run waits at, which asks the agent with
the pause's facts, catalog and the chat so far. The agent answers, and may return a new or
re-ranked list of options, validated like its recommendation. It runs nothing: the person
still decides with host.decide. The transcript (runs/<run_id>/chat.json) goes into the
pause's audit record when the decision is applied.
"""
import argparse
import sys

from host import containers
from host.runs import RUNS_DIR, DockerRunner, RunDir


def ask(run: RunDir, question: str, by: str, runner) -> dict:
    view = run.read("view.json")
    if not view or view["status"] != "waiting_decision":
        raise ValueError(f"run {run.run_id} is not waiting for a decision")
    history = [t for t in run.read("chat.json", []) if t.get("decision_id") == view["pending"]["decision_id"]]
    result = runner.chat(view["identity"], {"run_id": run.run_id, "question": question, "history": history})
    if result["status"] != "completed":
        raise containers.PipelineError(f"the chat failed to run: {result['error']}")
    turn = result["result"]["outputs"] | {"by": by}
    run.write("chat.json", history + [turn])
    run.event(f"chat at {view['step']} ({by}): {question[:120]}")
    return turn


def render(turn: dict) -> str:
    if turn.get("error"):
        return f"The agent could not answer: {turn['error']}"
    lines = [f"Agent: {turn['answer']}"]
    for i, option in enumerate(turn.get("options") or [], 1):
        lines.append(f"  {i}. {option['option']} {option['params']}: {option['reason']}")
    for d in turn.get("dropped") or []:
        lines.append(f"  (dropped, invalid: {d.get('option')} - {'; '.join(d['errors'])})")
    for flag in turn.get("number_flags") or []:
        lines.append(f"  ! {flag['number']} ({flag['where']}): {flag.get('message', 'not found in the facts, please verify')}")
    for flag in turn.get("leakage_flags") or []:
        lines.append(f"  ! {flag['where']}: {flag['message']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m host.chat", description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("question")
    parser.add_argument("--by", help="who asks (default: git user.name)")
    args = parser.parse_args(argv)
    try:
        turn = ask(RunDir(RUNS_DIR, args.run_id), args.question, args.by or containers.git_user(), DockerRunner())
    except (ValueError, containers.PipelineError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(render(turn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
