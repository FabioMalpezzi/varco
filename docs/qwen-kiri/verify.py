"""Check the recorded observations and print the summary as CSV."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

if not __debug__:
    sys.exit("Run without -O so the checks are enabled.")

block = ["1-mac", "2-kiri", "3-kiri", "4-mac"]
twice = block + ["5-mac", "6-kiri", "7-kiri", "8-mac"]


def verify(model, rows):
    def series(key, order):
        runs = [r for r in rows if key in r]
        assert [r["process"] for r in runs] == order, (model, key)
        return runs

    experimental = model == "qwen4"
    streams = series("stream", block if experimental else twice)
    groups = series("four", block)
    checks = series("steps", block if experimental else ["logits-kiri", "logits-mac"])
    reference = streams[0]["stream"][0]["ids"]
    for run in streams:
        assert len(run["stream"]) == 2
        for item in run["stream"]:
            assert item["ids"] == reference and item["count"] == len(reference)
    for run in checks:
        steps = run["steps"]
        assert len(steps) == 60 and steps == checks[0]["steps"]
        assert [int(s.split()[1]) for s in steps] == list(range(60))
        assert [int(s.split()[3]) for s in steps] == reference[:60]
    outputs = {}
    for run in groups:
        modes = ["single", "batch", "single", "batch", "batch", "single"]
        assert [r["mode"] for r in run["four"]] == modes
        for r in run["four"]:
            assert list(map(len, r["ids"])) == r["counts"] == [60] * 4
            assert outputs.setdefault(r["mode"], r["ids"]) == r["ids"]
    changed = sum(a != b for a, b in zip(outputs["single"], outputs["batch"]))
    for side in ("mac", "kiri"):
        singles = [r for r in streams if r["process"].endswith(side)]
        warm = [r["stream"][1] for r in singles]
        first = [r["stream"][0] for r in singles]
        runs = [r for r in groups if r["process"].endswith(side)]

        def seconds(mode, runs):
            return median(
                median(r["wall"] for r in run["four"][2:] if r["mode"] == mode)
                for run in runs
            )

        seq, batch = seconds("single", runs), seconds("batch", runs)
        yield [
            model,
            side,
            len(warm),
            len(reference),
            *[
                round(median(r[k] for r in warm), 4)
                for k in ("first_ms", "tps", "wall")
            ],
            round(median(r["load_s"] for r in singles), 2),
            round(median(r["wall"] for r in first), 4),
            round(min(r["tps"] for r in warm), 2),
            round(max(r["tps"] for r in warm), 2),
            round(seq, 4),
            round(batch, 4),
            round(240 / batch, 2),
            round(seq / batch, 3),
            changed,
        ]


path = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).parent / "data/runs.jsonl"
)
data = [json.loads(line) for line in path.read_text().splitlines()]
assert len(data) == 32
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "model",
        "side",
        "n_warm",
        "tokens",
        "first_ms",
        "decode_tps",
        "wall_s",
        "load_s",
        "first_call_s",
        "min_tps",
        "max_tps",
        "serial_s",
        "batch_s",
        "batch_tps",
        "speedup",
        "changed_of_four",
    ]
)
for name in ("small", "large", "qwen4"):
    writer.writerows(verify(name, [r for r in data if r["model"] == name]))
