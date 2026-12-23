import json
import runpy
import time
from pathlib import Path

import mlx_lm

original = mlx_lm.stream_generate


def observe(*args, **kwargs):
    ids = []
    start = time.perf_counter()
    for response in original(*args, **kwargs):
        now = time.perf_counter()
        if not ids:
            first = now
        ids.append(int(response.token))
        yield response
    print(
        "MEASURE",
        json.dumps(
            {
                "first_ms": (first - start) * 1000,
                "wall": now - start,
                "tps": response.generation_tps,
                "prompt": response.prompt_tokens,
                "count": response.generation_tokens,
                "ids": ids,
                "finish": response.finish_reason,
            }
        ),
        flush=True,
    )


mlx_lm.stream_generate = observe
runpy.run_path(str(Path(__file__).with_name("qwen.py")), run_name="__main__")
