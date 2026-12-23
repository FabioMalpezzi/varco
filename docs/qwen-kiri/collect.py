"""Extract only measurement fields from the two benchmark runners."""

import json
import re
import sys
from pathlib import Path


def records(path):
    text = path.read_text()
    row = {}
    for key, prefix in [("stream", "MEASURE "), ("four", "FOUR ")]:
        values = [
            json.loads(line[len(prefix) :])
            for line in text.splitlines()
            if line.startswith(prefix)
        ]
        if values:
            row[key] = values
    if "stream" in row:
        row["load_s"] = float(re.search(r"loaded in ([.0-9]+) s", text)[1])
    steps = [line for line in text.splitlines() if line.startswith("step ")]
    if steps:
        row["steps"] = steps
    if "ENDMEM" in text:
        if path.name.endswith("mac"):
            row["peak_host_bytes"] = int(
                re.search(r"(\d+)  peak memory footprint", text)[1]
            )
        else:
            row["peak_host_bytes"] = int(
                path.with_suffix(".mem").read_text().split()[1]
            )
            row["peak_container_bytes"] = int(re.search(r"BOXPEAK (\d+)", text)[1])
            log = path.with_suffix(".server").read_text()
            row["weight_bytes"] = int(re.search(r" loads=[1-9]\d* \((\d+) B", log)[1])
    return row


def processes(root):
    for model in ("qwen4", "small", "large"):
        folders = (
            ["results"]
            if model == "qwen4"
            else ["others/" + model, "others/four-" + model]
        )
        for folder in folders:
            for path in sorted((root / folder).glob("*")):
                if re.fullmatch(r"([1-8]|logits)-(mac|kiri)", path.name):
                    yield dict(model=model, process=path.name, **records(path))


if __name__ == "__main__":
    for record in processes(Path(sys.argv[1])):
        print(json.dumps(record, separators=(",", ":")))
