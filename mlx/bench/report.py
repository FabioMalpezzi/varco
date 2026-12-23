"""Validate the mirrored run and summarize per-process medians."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def validate(plan, rows):
    n = plan["trials"]
    spec = plan["spec"]
    if plan["workload"] == "apple":
        require(len(rows) == 1 and rows[0]["mode"] == "apple", "Missing Apple output")
        trials = [line for line in rows[0]["lines"] if line.startswith("Trial ")]
        require(len(trials) == n, "Missing Apple trial")
        return [
            {
                "mode": "apple",
                "trial": i,
                "seconds": float(re.search(r"total_time=([0-9.]+)", line)[1]),
                "output": [m for _, m in spec],
            }
            for i, line in enumerate(trials, 1)
        ]
    modes = ["http"] if plan["workload"] == "http" else ["serial", "batch"]
    expected = [(k, i) for k in modes for i in range(n + 1)]
    require(
        sorted((r["mode"], r["trial"]) for r in rows) == sorted(expected),
        "Incomplete trial set",
    )
    for row in rows:
        require(
            math.isfinite(row["seconds"]) and row["seconds"] > 0, "Invalid duration"
        )
        if row["mode"] == "http":
            requests = row["requests"]
            require(
                [r["index"] for r in requests] == list(range(len(spec))),
                "Missing client",
            )
            for r, (size, limit) in zip(requests, spec):
                require(
                    r["input"] == size and 0 < r["output"] <= limit, "Bad token count"
                )
                require(
                    0 < r["first"] <= r["seconds"] and r["first"] == r["events"][0],
                    "Invalid timing",
                )
                require(
                    r["events"] == sorted(r["events"])
                    and r["events"][-1] <= r["seconds"],
                    "Invalid stream timestamps",
                )
                cached = r["cached"]
                require(
                    cached is None or (type(cached) is int and 0 <= cached <= size),
                    "Invalid cached token count",
                )
                require(plan["cache"] or not cached, "Unexpected cached tokens")
            row["output"] = [r["output"] for r in requests]
        else:
            require(
                row["output"] == [m for _, m in spec] and len(row["ids"]) == len(spec),
                "Invalid output",
            )
    return rows


def bridge_totals(path):
    """Sum connection summaries, including startup and warm-up."""
    totals = defaultdict(int)
    for line in path.read_text().splitlines():
        if not re.match(r"conn [0-9]+ closed:", line):
            continue
        for key in ("graphs", "syncs", "uploads", "reads", "loads"):
            match = re.search(rf"\b{key}=([0-9]+)(?: \(([0-9]+) B)?", line)
            if match:
                totals[key] += int(match[1])
                if match[2]:
                    totals[key + "_bytes"] += int(match[2])
    return dict(totals)


def process_names(folder):
    marker = folder / "engine"
    engine = marker.read_text().strip() if marker.exists() else "kiri"
    require(engine in ("kiri", "docker"), "Unknown engine")
    return "1-mac", f"2-{engine}", f"3-{engine}", "4-mac"


def summarize(folder, first_limit=None, total_limit=None):
    reference = None
    seen = defaultdict(set)
    samples = defaultdict(list)
    clients = defaultdict(list)
    for name in process_names(folder):
        side = name.split("-")[1]
        log = folder / (name + ".server")
        if log.exists():
            print(name, "including startup and warm-up", bridge_totals(log))
        plan, *rows = map(
            json.loads, (folder / (name + ".jsonl")).read_text().splitlines()
        )
        if reference is None:
            reference = plan
        require(plan == reference and plan["mode"] == "plan", "Different plans")
        local = defaultdict(list)
        for row in validate(plan, rows):
            mode = row["mode"]
            if mode == "http":
                key = f"http-{row['trial']}" if plan.get("system_tokens") else mode
                seen[key].add(tuple(r["text_hash"] for r in row["requests"]))
            elif mode != "apple":
                seen[mode].add(tuple(row["ids"]))
            if not row["trial"]:
                continue
            seconds = row["seconds"]
            values = [
                seconds,
                sum(row["output"]) / seconds,
                len(row["output"]) / seconds,
            ]
            if mode == "http":
                for r in row["requests"]:
                    clients[side, r["index"]].append(r)
                if first_limit is not None:
                    values.append(
                        sum(
                            r["first"] <= first_limit and r["seconds"] <= total_limit
                            for r in row["requests"]
                        )
                        / seconds
                    )
            local[mode].append(values)
        for mode, values in local.items():
            samples[side, mode].append(list(map(median, zip(*values))))
    print(
        "Distinct output sets including warmup:", {k: len(v) for k, v in seen.items()}
    )
    for (side, mode), values in samples.items():
        stats = list(map(median, zip(*values)))
        print(
            side,
            mode,
            f"{stats[0]:.4f} s, {stats[1]:.2f} output tokens/s, {stats[2]:.2f} requests/s",
            f", goodput {stats[3]:.2f} requests/s" if len(stats) > 3 else "",
        )
    for (side, i), rows in clients.items():
        metrics = {
            "first": [r["first"] for r in rows],
            "total": [r["seconds"] for r in rows],
            "tpot_est": [
                (r["seconds"] - r["first"]) / (r["output"] - 1)
                for r in rows
                if r["output"] > 1
            ],
            "chunk_gap": [
                b - a for r in rows for a, b in zip(r["events"], r["events"][1:])
            ],
        }
        print(
            side,
            i,
            "n",
            len(rows),
            "input",
            rows[0]["input"],
            "median user tokens/s",
            round(median(r["output"] / r["seconds"] for r in rows), 2),
            "output range",
            min(r["output"] for r in rows),
            max(r["output"] for r in rows),
        )
        for key, vals in metrics.items():
            if vals:
                print(
                    " ",
                    key,
                    "ms",
                    *(
                        f"p{p}={1000 * percentile(vals, p / 100):.2f}"
                        for p, minimum in [(50, 1), (95, 100), (99, 1000)]
                        if len(rows) >= minimum
                    ),
                )
    if len(seen["serial"]) == len(seen["batch"]) == 1:
        print(
            "Changed outputs between modes (zero-based)",
            [
                i
                for i, (a, b) in enumerate(
                    zip(next(iter(seen["serial"])), next(iter(seen["batch"])))
                )
                if a != b
            ],
        )
    for mode in ("serial", "batch"):
        require(len(seen[mode]) <= 1, f"Token mismatch within {mode}")
    if reference.get("system_tokens"):
        for (side, i), rows in clients.items():
            print(side, i, "cached tokens per turn", [r["cached"] for r in rows])
    if any(len(values) > 1 for key, values in seen.items() if key.startswith("http")):
        print(
            "HTTP outputs varied. Check scheduling and token counts before comparing rates."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--slo", nargs=2, type=float, metavar=("FIRST_S", "TOTAL_S"))
    args = parser.parse_args()
    summarize(args.folder, *(args.slo or []))
