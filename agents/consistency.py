"""Consistency flags: an agent's option that contradicts the step's own facts, shown to the person
as a warning on that option and recorded in the audit (recommendation.leakage_flags, schema 6;
turn.leakage_flags in a chat). A warning only, never a refusal: the option stays valid (the
catalog accepts it) and the person decides.

Added after the Bike Sharing test run (2026-11-10): the agent's top cleaning plan kept casual and
registered, which the profiler had flagged as leakage (casual + registered = cnt), while its own
analysis said they leak and its reason said the plan dropped them.

Leakage: a cleaning plan keeps a column the profiler flagged as suspected leakage (the cleaning
facts' target.leakage, any severity) when no drop_columns item of the plan lists it and it was not
already left out (dropped at ingest, or an identifier, left out automatically). Standard library
only, like agents/numbers.py: the step containers, the interface and the host all import it."""

LEAKAGE_MESSAGE = "keeps leakage-flagged columns"


def kept_leakage_columns(facts: dict | None, params: dict | None) -> list[str]:
    """The leakage-flagged columns a cleaning plan keeps, in the profiler's order."""
    facts = facts or {}
    flagged = []
    for flag in (facts.get("target") or {}).get("leakage") or []:
        if flag.get("column") and flag["column"] not in flagged:
            flagged.append(flag["column"])
    left_out = set(facts.get("dropped_at_ingest") or []) | set(facts.get("id_columns_dropped_automatically") or [])
    for item in (params or {}).get("transforms") or []:
        if isinstance(item, dict) and item.get("tool") == "drop_columns":
            left_out |= set((item.get("params") or {}).get("columns") or [])
    return [column for column in flagged if column not in left_out]


def leakage_flags(facts: dict | None, options: list[dict] | None, where: str = "option") -> list[dict]:
    """[{"rank", "where", "columns", "message"}]: one per cleaning plan among the options (1, 2, 3 in
    the order shown) that keeps a leakage-flagged column."""
    flags = []
    for rank, option in enumerate(options or [], 1):
        if option.get("option") != "cleaning_plan":
            continue
        kept = kept_leakage_columns(facts, option.get("params"))
        if kept:
            flags.append({"rank": rank, "where": f"{where} {rank} ({option['option']})", "columns": kept,
                          "message": f"{LEAKAGE_MESSAGE}: {', '.join(kept)}"})
    return flags
