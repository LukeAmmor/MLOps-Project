"""Audit summary (Block O): how the person decided at each step, from the audit records of the
runs that were not tests (tools/audit.py load leaves the test runs out). For the report.

    docker compose --env-file .env -f infra/docker-compose.yml run --rm -T setup \\
        python -m tools.audit_summary [--include-tests]          (markdown on stdout)

It reads reports/runs/*/audit/ with the operator's setup credentials: the recorder may only write
there and every step identity is denied that prefix. It writes nothing.

One row per step, then all steps together. Counts of decisions, with their share of the row:
  Followed            followed_agent "yes": the agent's top option, with its parameters
  Edited              the top option's tool, with other parameters
  Overrode            "no": another option the agent ranked, or another catalog tool (stop_run too)
  No recommendation   nothing was ranked: always at a step where the agent explains (train to
                      promote, by design), and at a recommending step on the fail-safe path
  Fail-safe           the agent failed (timeout, invalid output, every option refused twice): the
                      full catalog was shown unranked and the person decided alone
  Retries             the one retry, after every option of the agent's first answer was refused, or
                      (from schema 7) after a first answer that could not be read
  Custom requests     requests in the person's own words that no catalog tool does (logged, never run)
  Chat turns          questions the person asked the agent at the pause
  Followed, first ranking   "yes" judged against the agent's ranking before any chat (a chat may
                      re-rank; the Followed column judges against the latest ranking)
Records written before a field existed count it as absent (no retry before schema 5; the first
ranking is the ranking itself before schema 4).

Approver names are compared ignoring case and spacing ("Amine AMMOR" and "Amine Ammor" are one
person), shown in the spelling used most often; the records keep the name as typed, and the
summary lists the other spellings it merged.
"""
import argparse
import sys
from collections import Counter

from tools.audit import STEPS

RECOMMENDING = ("ingest", "cleaning", "split", "model")   # the agent ranks options; the other steps it explains
COLUMNS = ("Step", "Agent", "Decisions", "Followed", "Edited", "Overrode", "No recommendation", "Fail-safe", "Retries",
           "Custom requests", "Chat turns", "Followed, first ranking")


def count(records: list[dict]) -> dict:
    """The counts of one row (a step, or every step)."""
    followed = Counter(r["followed_agent"] for r in records)
    first = Counter((r.get("first_ranking") or {}).get("followed_agent", r["followed_agent"]) for r in records)
    return {"decisions": len(records), "yes": followed["yes"], "edited": followed["edited"], "no": followed["no"],
            "no_recommendation": followed["no_recommendation"],
            "fail_safe": sum(r["recommendation"]["source"] == "fail_safe" for r in records),
            "retries": sum(bool(r["recommendation"].get("retry")) for r in records),
            "custom": sum(a.get("followed_agent") == "custom" for r in records for a in r.get("rejected") or []),
            "chat": sum(len(r.get("chat") or []) for r in records),
            "first_yes": first["yes"]}


def summarize(records: list[dict]) -> list[dict]:
    """One row per step that has decisions, in the pipeline's order, then the total."""
    rows = [{"step": step, "agent": "recommends" if step in RECOMMENDING else "explains"} | count(of_step)
            for step in STEPS if (of_step := [r for r in records if r["step"] == step])]
    return rows + ([{"step": "All steps", "agent": ""} | count(records)] if records else [])


def person(name: str | None) -> str:
    """What two approver names are compared by: case and spacing ignored."""
    return " ".join((name or "").split()).casefold()


def approvers(records: list[dict]) -> list[dict]:
    """One entry per person: the spelling used most often (ties: the first seen), the other
    spellings, and how many decisions."""
    out = {}
    for name, n in Counter(r["decision"]["by"] for r in records).most_common():
        entry = out.setdefault(person(name), {"name": name, "also_written": [], "decisions": 0})
        entry["decisions"] += n
        if name != entry["name"]:
            entry["also_written"].append(name)
    return list(out.values())


def runs(records: list[dict]) -> list[dict]:
    """The runs read: their dataset, how many decisions, and who decided (one spelling per person)."""
    shown = {person(a["name"]): a["name"] for a in approvers(records)}
    out = {}
    for r in records:
        run = out.setdefault(r["run_id"], {"run_id": r["run_id"], "dataset": None, "decisions": 0, "by": set(),
                                           "is_test": r.get("is_test", False)})
        run["decisions"] += 1
        run["by"].add(shown[person(r["decision"]["by"])])
        if r["step"] == "ingest":
            run["dataset"] = ((r["profile"].get("facts") or {}).get("dataset") or {}).get("name")
    return [run | {"by": sorted(run["by"])} for run in out.values()]


def _share(n: int, total: int) -> str:
    return f"{n} ({n / total:.0%})" if total else "0"


def markdown(records: list[dict], include_tests: bool = False) -> str:
    rows, read = summarize(records), runs(records)
    lines = [f"Audit summary: {len(records)} decisions in {len(read)} runs"
             + (" (test runs included)." if include_tests else " (test runs left out)."), ""]
    if not rows:
        return "\n".join(lines + ["No audit records."]) + "\n"
    lines += ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for row in rows:
        n = row["decisions"]
        cells = [row["step"], row["agent"], str(n), _share(row["yes"], n), _share(row["edited"], n), _share(row["no"], n),
                 _share(row["no_recommendation"], n), str(row["fail_safe"]), str(row["retries"]), str(row["custom"]),
                 str(row["chat"]), _share(row["first_yes"], n)]
        if row["step"] == "All steps":
            cells = [f"**{c}**" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "At a step where the agent explains, nothing is ranked by design: every decision there counts as "
                  "no recommendation.", "", "Runs read:", ""]
    lines += [f"- {r['run_id']}: {r['dataset'] or 'dataset not recorded'}, {r['decisions']} "
              f"decision{'s' if r['decisions'] != 1 else ''}, decided by "
              f"{', '.join(r['by'])}" + (" (test run)" if r["is_test"] else "") for r in read]
    lines += ["", "Approvers (names compared ignoring case and spacing):", ""]
    lines += [f"- {a['name']}: {a['decisions']} decision{'s' if a['decisions'] != 1 else ''}"
              + (f" (also written: {', '.join(a['also_written'])})" if a["also_written"] else "")
              for a in approvers(records)]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.audit_summary", description=__doc__.split("\n\n")[0])
    parser.add_argument("--include-tests", action="store_true", help="count the test runs too")
    args = parser.parse_args(argv)
    from tools.audit import load
    from tools.storage import s3_client

    sys.stdout.write(markdown(load(s3_client(), include_tests=args.include_tests), args.include_tests))
    return 0


if __name__ == "__main__":
    sys.exit(main())
