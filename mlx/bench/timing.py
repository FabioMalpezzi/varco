"""Summarize the two ends independently. Timers may overlap or nest."""

import json
import math
import re
import sys
from pathlib import Path
from statistics import median

CLIENT = re.compile(
    r"\[remote gpu\] stats: (\d+) graphs, (\d+) nodes, (\d+) writes, (\d+) B; "
    r"record (\d+) \(of which primitives (\d+)\), flush (\d+), write (\d+), "
    r"wait for sync (\d+), read (\d+), since the first node (\d+) us"
)
SERVER = re.compile(
    r"timing (?:sync|read|told): (\d+) messages, (\d+) B, (\d+) graphs, (\d+) nodes; "
    r"receive (\d+), queued (\d+), key (\d+), inputs (\d+), parse (\d+) "
    r"\((\d+) new primitives (\d+)\), build (\d+), store (\d+), start gpu (\d+), "
    r"other messages (\d+), this (\d+), idle before (\d+) us"
)
DONE = re.compile(
    r"timing done \d+: the GPU finished (\d+) us after the main thread, written after (\d+) us"
)


PHASES = re.compile(
    r"timing done \d+: ready (\d+) us, packed (\d+) us, written (\d+) us, "
    r"lock (\d+) us, write (\d+) us"
)
CACHE = re.compile(
    r"timing cache: hits (\d+), misses (\d+), clears (\d+), hit bytes (\d+)"
)


def distribution(samples):
    ordered = sorted(samples)
    return {
        "median": median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "p99": ordered[math.ceil(0.99 * len(ordered)) - 1],
        "max": ordered[-1],
        "over_1ms": sum(gap > 1000 for gap in ordered),
    }


def totals(text, pattern, keys):
    rows = [tuple(map(int, m.groups())) for m in pattern.finditer(text)]
    if not rows:
        raise ValueError(f"No complete samples for {keys}")
    if len(keys.split()) != pattern.groups:
        raise ValueError("Mismatched timing columns")
    result = {"samples": len(rows)}
    for key, values in zip(keys.split(), zip(*rows)):
        # Nested jobs can make the server print a negative interval as
        # unsigned nanoseconds. Suppress that entire total, never wrap it.
        invalid = (
            sum(v >= (2**63 // 1000) for v in values) if key.endswith("_us") else 0
        )
        result[key] = None if invalid else sum(values)
        if invalid:
            result[key + "_invalid"] = invalid
    return result


def profile(folder, name):
    client = (folder / (name + ".err")).read_text()
    server = (folder / (name + ".server")).read_text()
    c = totals(
        client,
        CLIENT,
        "graphs nodes writes bytes record_us primitive_us flush_us write_us sync_wait_us read_us span_us",
    )
    s = totals(
        server,
        SERVER,
        "messages bytes graphs nodes receive_us queued_us key_us inputs_us parse_us imports import_us build_us store_us submit_us other_us boundary_us idle_us",
    )
    c["unparsed"] = client.count("[remote gpu] stats:") - c["samples"]
    s["unparsed"] = (
        len(re.findall(r"timing (?:sync|read|told):", server)) - s["samples"]
    )
    legacy = [tuple(map(int, m.groups())) for m in DONE.finditer(server)]
    phases = [tuple(map(int, m.groups())) for m in PHASES.finditer(server)]
    valid = [r for r in phases if r[0] <= r[1] <= r[2]]
    done = [(a, b) for a, b in legacy if a <= b] + [(r[1],r[2]) for r in valid]
    parsed = len(legacy) + len(phases)
    info = {
        "samples": parsed,
        "unparsed": server.count("timing done ") - parsed,
        "invalid_order": parsed - len(done),
    }
    result = {"client": c, "server": s, "async": info}
    if CACHE.search(server):
        result["cache"] = totals(server, CACHE, "hits misses capacity_clears hit_bytes")
    if done:
        info["after_pack_us"] = distribution(b - a for a, b in done)
        info["median_written_after_handoff_us"] = median(b for a, b in done)
    if legacy:
        # Legacy logs called the timestamp after packing "GPU finished".
        info["median_gpu_after_handoff_us"] = median(a for a, b in legacy)
    if valid:
        info["ready_us"] = distribution(r[0] for r in valid)
        info["packing_us"] = distribution(r[1] - r[0] for r in valid)
        info["lock_us"] = distribution(r[3] for r in valid)
        info["write_us"] = distribution(r[4] for r in valid)
    return result


if __name__ == "__main__":
    from report import process_names

    folder = Path(sys.argv[1])
    print(
        json.dumps(
            {name: profile(folder, name) for name in process_names(folder)[1:3]},
            indent=2,
        )
    )
