"""Block O: the audit summary (tools/audit_summary.py), on hand-made audit records."""
from tools import audit_summary as summary

RUN_A = "agentic-20261110T100000Z-aaaaaa"
RUN_B = "agentic-20261110T110000Z-bbbbbb"
RUN_C = "agentic-20261110T120000Z-cccccc"


def record(run, step, followed, *, source="agent", retry=None, first=None, rejected=(), chat=(), by="Owner",
           dataset=None, seq=1):
    """The fields the summary reads, as tools/audit.py writes them (schema 5 unless a field is left out)."""
    rec = {"run_id": run, "seq": seq, "step": step, "is_test": False, "followed_agent": followed,
           "recommendation": {"source": source, "retry": retry}, "rejected": list(rejected), "chat": list(chat),
           "decision": {"by": by}, "profile": {"facts": {"dataset": {"name": dataset}} if dataset else {}}}
    if first is not None:
        rec["first_ranking"] = {"followed_agent": first, "chosen_rank": None}
    return rec


RECORDS = [
    record(RUN_A, "ingest", "yes", first="yes", dataset="credit.csv"),
    record(RUN_A, "cleaning", "edited", first="edited", retry={"reason": "all dropped"}),
    record(RUN_A, "split", "no", first="no", rejected=[{"followed_agent": "custom"}, {"followed_agent": None}]),
    record(RUN_A, "model", "yes", first="no", chat=[{"question": "why?"}, {"question": "and RF?"}]),  # re-ranked by chat
    record(RUN_A, "train", "no_recommendation", first="no_recommendation"),
    record(RUN_B, "ingest", "yes", dataset="bikes.csv", by="Someone"),            # schema 3: no first_ranking
    record(RUN_B, "cleaning", "no_recommendation", source="fail_safe", by="Someone"),
]


def test_each_step_counts_how_the_person_decided():
    rows = {r["step"]: r for r in summary.summarize(RECORDS)}
    assert list(rows) == ["ingest", "cleaning", "split", "model", "train", "All steps"]   # pipeline order, total last
    assert rows["ingest"] == {"step": "ingest", "agent": "recommends", "decisions": 2, "yes": 2, "edited": 0, "no": 0,
                              "no_recommendation": 0, "fail_safe": 0, "retries": 0, "custom": 0, "chat": 0,
                              "first_yes": 2}   # a record without first_ranking: its ranking was the first
    assert rows["cleaning"]["edited"] == 1 and rows["cleaning"]["fail_safe"] == 1 and rows["cleaning"]["retries"] == 1
    assert rows["split"]["no"] == 1 and rows["split"]["custom"] == 1
    assert rows["model"]["yes"] == 1 and rows["model"]["first_yes"] == 0 and rows["model"]["chat"] == 2
    assert rows["train"]["agent"] == "explains" and rows["train"]["no_recommendation"] == 1
    total = rows["All steps"]
    assert total["decisions"] == 7 and total["yes"] == 3 and total["first_yes"] == 2 and total["fail_safe"] == 1


def test_the_markdown_table_gives_counts_and_shares():
    text = summary.markdown(RECORDS)
    assert text.startswith("Audit summary: 7 decisions in 2 runs (test runs left out).")
    lines = text.splitlines()
    header = lines.index("| " + " | ".join(summary.COLUMNS) + " |")
    assert lines[header + 2] == "| ingest | recommends | 2 | 2 (100%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 | 0 | 0 | 0 | 2 (100%) |"
    assert lines[header + 3] == "| cleaning | recommends | 2 | 0 (0%) | 1 (50%) | 0 (0%) | 1 (50%) | 1 | 1 | 0 | 0 | 0 (0%) |"
    assert "| **All steps** |  | **7** | **3 (43%)** |" in text
    assert f"- {RUN_A}: credit.csv, 5 decisions, decided by Owner" in text
    assert f"- {RUN_B}: bikes.csv, 2 decisions, decided by Someone" in text
    assert "1 decision, decided by" in summary.markdown(RECORDS[:1])


def test_no_records_says_so():
    assert summary.markdown([]).endswith("No audit records.\n")


def test_approver_names_are_compared_ignoring_case_and_spacing():
    records = RECORDS + [record(RUN_B, "split", "yes", by="someone"),
                         record(RUN_C, "ingest", "yes", by="OWNER", dataset="x.csv")]
    text = summary.markdown(records)
    assert f"- {RUN_B}: bikes.csv, 3 decisions, decided by Someone" in text      # one person, not two
    assert f"- {RUN_C}: x.csv, 1 decision, decided by Owner" in text             # the spelling used most often
    assert "- Owner: 6 decisions (also written: OWNER)" in text                  # the recorded spellings stay visible
    assert "- Someone: 3 decisions (also written: someone)" in text
    assert summary.person("  Amine   AMMOR ") == summary.person("Amine Ammor")
    assert "- Owner: 5 decisions\n" in summary.markdown(RECORDS)                # one spelling: nothing to add
