"""Compare four sequential MLX-LM requests with one batch on the same weights."""

import json
import sys
import time

import mlx.core as mx
from mlx_lm import batch_generate, load, stream_generate

model, tokenizer = load(sys.argv[1])
prompts = []
for word in ("Linux", "Docker", "Windows", "Python"):
    message = [
        {
            "role": "user",
            "content": f"Spiega in tre frasi che cos'è un container {word}.",
        }
    ]
    prompts.append(
        tokenizer.apply_chat_template(
            message, add_generation_prompt=True, enable_thinking=False
        )
    )
print("LENGTHS", list(map(len, prompts)), flush=True)


def run(mode):
    mx.synchronize()
    start = time.perf_counter()
    if mode == "batch":
        rows = batch_generate(
            model,
            tokenizer,
            [list(p) for p in prompts],
            max_tokens=60,
            return_token_ids=True,
        ).token_ids
    else:
        rows = [
            [
                int(r.token)
                for r in stream_generate(model, tokenizer, p, max_tokens=60)
                if r.finish_reason != "stop"
            ]
            for p in prompts
        ]
    mx.synchronize()
    wall = time.perf_counter() - start
    print(
        "FOUR",
        json.dumps(
            {"mode": mode, "wall": wall, "counts": list(map(len, rows)), "ids": rows}
        ),
        flush=True,
    )


for m in ("single", "batch", "single", "batch", "batch", "single"):
    run(m)
