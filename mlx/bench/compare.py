"""Compare complete mirrored HTTP runs, varying one parameter at a time."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

from report import percentile, process_names, require, validate


def compare(folders, parameter):
    baseline = None
    outputs = {}
    for folder in folders:
        require(
            (folder / "timing").read_text().strip() == "0", "Exclude profiling runs"
        )
        plan = None
        reference = {}
        names = process_names(folder)
        engine = names[1].split("-")[1]
        records = {"mac": [], engine: []}
        for name in names:
            meta, *rows = map(
                json.loads, (folder / (name + ".jsonl")).read_text().splitlines()
            )
            require(meta["workload"] == "http", "Expected HTTP records")
            if plan is None:
                plan = meta
            require(plan == meta, "Inconsistent process settings")
            fixed = {k: v for k, v in meta.items() if k != parameter}
            fixed["engine"] = engine
            fixed["model"] = (folder / "plan").read_text().splitlines()[0]
            revision = folder / "model-revision"
            fixed["revision"] = (
                revision.read_text().strip() if revision.exists() else None
            )
            if baseline is None:
                baseline = fixed
            require(fixed == baseline, "Different workloads or models")
            side = name.split("-")[1]
            measured = []
            for row in validate(plan, rows):
                if not row["trial"]:
                    continue
                ids = tuple((r["output"], r["text_hash"]) for r in row["requests"])
                expected = outputs.setdefault(row["trial"], ids)
                same_setting = reference.setdefault(row["trial"], ids)
                measured.append((row, ids == expected, ids == same_setting))
            records[side].append(measured)
        for side, runs in records.items():
            rows = [row for run in runs for row, _, _ in run]
            delays = [
                [1000 * row["requests"][i]["first"] for row in rows]
                for i in range(len(plan["spec"]))
            ]
            first = delays[0]
            rates = [
                median(sum(row["output"]) / row["seconds"] for row, _, _ in run)
                for run in runs
            ]
            hits = [r["cached"] for row in rows for r in row["requests"]]
            yield {
                "model": fixed["model"],
                "side": side,
                parameter: plan[parameter],
                "waves": len(rows),
                "first_client_p50_ms": round(percentile(first, 0.5), 2),
                "first_client_max_ms": round(max(first), 2),
                "input_tokens_by_client": json.dumps([n for n, _ in plan["spec"]]),
                "first_p50_ms_by_client": json.dumps(
                    [round(percentile(v, 0.5), 2) for v in delays]
                ),
                "output_tokens_min": min(sum(r["output"]) for r in rows),
                "output_tokens_max": max(sum(r["output"]) for r in rows),
                "output_tps": round(median(rates), 2),
                "process_1_tps": round(rates[0], 2),
                "process_2_tps": round(rates[1], 2),
                "cached_min": min(hits) if None not in hits else None,
                "cached_max": max(hits) if None not in hits else None,
                "changed_waves_vs_first_mac": sum(
                    not ok for run in runs for _, ok, _ in run
                ),
                "changed_vs_same_setting_mac": sum(
                    not ok for run in runs for _, _, ok in run
                ),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parameter", choices=["prefill", "cache"])
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.folders, args.parameter))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
