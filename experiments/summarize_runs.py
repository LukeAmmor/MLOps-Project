"""Summarise local copies of run records: which stage stopped each run and why.

    python3 experiments/summarize_runs.py experiments/results/block_d

Standard library only (runs on the host). Joins each record to its scenario through
the manifests (experimenter knowledge, never visible to the pipelines) and checks
that the upload hash in the record is the one the manifest recorded. Writes
summary.csv next to the records (local only: *.csv is gitignored) and prints a Markdown table.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["scenario", "upload", "gate", "run_id", "outcome", "stage", "failed_rules", "reason",
           "holdout_roc_auc", "roc_auc_delta_vs_production", "equalized_odds_difference", "target_drift",
           "max_robustness_drop", "drifted_columns", "rows_removed_by_cleaning", "wall_s", "cpu_s", "prediction_fingerprint"]


def scenario_index() -> dict[str, dict]:
    datasets = json.loads((HERE / "manifests" / "datasets.json").read_text())
    scenarios = json.loads((HERE / "manifests" / "scenarios.json").read_text())["scenarios"]
    index = {v["upload_id"]: {"scenario": name, "sha256": v["sha256"]} for name, v in datasets["versions"].items()}
    index |= {v["upload_id"]: {"scenario": name, "sha256": v["sha256"]} for name, v in scenarios.items()}
    return index


def row(record: dict, index: dict) -> dict:
    upload = record["dataset"]["id"]
    known = index[upload]
    if record["dataset"]["sha256"] != known["sha256"]:
        raise ValueError(f"{record['run_id']}: upload hash differs from the manifest")
    stages = {s["stage"]: s for s in record["stages"]}
    evaluation = stages.get("qa", {}).get("outputs", {}).get("evaluation")
    cleaning = stages["data"]["outputs"].get("cleaning")
    last = record["decisions"][-1] if record["decisions"] else {"details": {}}
    gate_path = record["gate"]["path"]
    return {
        "scenario": known["scenario"],
        "upload": upload,
        "gate": "study" if gate_path == "configs/quality_gate.yaml" else Path(gate_path).stem,
        "run_id": record["run_id"],
        "outcome": record["outcome"]["status"],
        "stage": record["outcome"]["stage"],
        "failed_rules": ",".join(last["details"].get("failed_rules", [])),
        "reason": record["outcome"]["reason"],
        "holdout_roc_auc": evaluation["performance"]["roc_auc"] if evaluation else "",
        "roc_auc_delta_vs_production": (evaluation["comparison"] or {}).get("roc_auc_delta", "") if evaluation else "",
        "equalized_odds_difference": evaluation["fairness"]["equalized_odds_difference"] if evaluation else "",
        "target_drift": evaluation["target_drift"]["score"] if evaluation else "",
        "max_robustness_drop": max(p["roc_auc_drop"] for p in evaluation["robustness"].values()) if evaluation else "",
        "drifted_columns": ",".join(evaluation["data_drift"]["drifted_columns"]) if evaluation else "",
        "rows_removed_by_cleaning": cleaning["rows_in"] - cleaning["rows_out"] if cleaning else "",
        "wall_s": record["duration_s"],
        "cpu_s": round(sum(s["cpu_s"] or 0 for s in record["stages"]), 1),
        "prediction_fingerprint": evaluation["prediction_fingerprint"][:12] if evaluation else "",
    }


def main() -> int:
    folder = Path(sys.argv[1])
    index = scenario_index()
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("classic-*.json"))]
    order = {name: i for i, name in enumerate(["v1", "v2", "fault-missing-values", "fault-duplicates",
                                               "fault-schema-change", "fault-label-shift", "fault-biased-sample"])}
    rows = sorted((row(r, index) for r in records), key=lambda x: (x["gate"] != "study", order[x["scenario"]]))
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    shown = ["scenario", "upload", "gate", "outcome", "stage", "failed_rules", "holdout_roc_auc",
             "roc_auc_delta_vs_production", "equalized_odds_difference", "target_drift", "max_robustness_drop",
             "drifted_columns",
             "wall_s", "cpu_s"]
    print("| " + " | ".join(shown) + " |")
    print("|" + "---|" * len(shown))
    for r in rows:
        print("| " + " | ".join(str(r[c]) if r[c] != "" else "–" for c in shown) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
