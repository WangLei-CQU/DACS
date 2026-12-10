import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("macro_f1", "balanced_accuracy", "auprc", "accuracy", "auroc")
ROOT = Path(__file__).resolve().parent


def write_table(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for path in sorted(root.glob("*/target_*/seed_*/metrics.json")):
        status = path.with_name("status.json")
        if not status.is_file() or json.loads(status.read_text(encoding="utf-8")).get("status") != "complete":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("inference_head") != "full":
            raise ValueError("non-full-head result in the requested results directory")
        grouped[(record["setting"], record["target"])].append(record)
    targets = []
    for (setting, target), records in sorted(grouped.items()):
        row = dict(setting=setting, target=target, seeds=";".join(str(r["seed"]) for r in records), seed_count=len(records))
        for metric in METRICS:
            values = [100 * record["metrics"][metric] for record in records if record["metrics"].get(metric) is not None]
            row[metric + "_mean"] = float(np.mean(values)) if values else ""
            row[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        targets.append(row)
    target_fields = ["setting", "target", "seeds", "seed_count"] + [metric + suffix for metric in METRICS for suffix in ("_mean", "_std")]
    write_table(destination / "target_summary.csv", targets, target_fields)
    settings = []
    for config_path in sorted((ROOT / "configs/datasets").glob("*.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        setting = config_path.stem
        rows = [row for row in targets if row["setting"] == setting]
        expected = config["target_domains"]
        missing = [target for target in expected if (setting, target) not in grouped]
        result = dict(setting=setting, completed_targets=len(rows), expected_targets=len(expected), complete_target_coverage=not missing,
                      missing_targets=";".join(map(str, missing)))
        for metric in METRICS:
            values = [row[metric + "_mean"] for row in rows if row[metric + "_mean"] != ""]
            result[metric] = float(np.mean(values)) if values else ""
        settings.append(result)
    write_table(destination / "setting_summary.csv", settings, ["setting", "completed_targets", "expected_targets", "complete_target_coverage", "missing_targets", *METRICS])
    return targets, settings


def main():
    parser = argparse.ArgumentParser(description="Average available seeds per target, then give targets equal weight. Values are percentages.")
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--output", default=str(ROOT / "summaries"))
    args = parser.parse_args()
    targets, settings = summarize(args.results, args.output)
    print(f"[summary] targets={len(targets)} settings={len(settings)}; missing targets are never filled with zero")


if __name__ == "__main__":
    main()
