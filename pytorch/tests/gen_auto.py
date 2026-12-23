"""Measure four queued GPT-2 requests and one isolated request against direct calls."""
import hashlib
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bridge.batching import TokenBatcher

hub = os.environ.get("MODELS", os.path.expanduser("~/.cache/huggingface/hub"))
folder = f"{hub}/models--openai-community--gpt2/snapshots"
path = f"{folder}/{sorted(os.listdir(folder))[0]}"
if not torch.backends.mps.is_available():
    raise RuntimeError("The benchmark requires MPS.")
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).eval().to("mps")
texts = [f"The {noun} runs on the Mac and" for noun in ("container", "model", "program", "server")]
rows = tokenizer(texts)["input_ids"]
tokens = 60
pad = tokenizer.eos_token_id


@torch.no_grad()
def direct(ids, count):
    x = torch.tensor([ids], dtype=torch.long, device=model.device)
    output = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=count,
                            min_new_tokens=count, do_sample=False, pad_token_id=pad)
    return tuple(output.cpu()[0, x.size(1):].tolist())


def run(mode, size):
    start = time.perf_counter()
    if mode == "direct":
        outputs = [direct(ids, tokens) for ids in rows[:size]]
    else:
        futures = [queue.submit(ids, tokens) for ids in rows[:size]]
        outputs = [f.result(timeout=60) for f in futures]
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(torch.tensor(outputs, dtype=torch.long).numpy().tobytes()).hexdigest()
    print(mode, size, elapsed, digest, flush=True)
    if outputs != expected[:size]:
        raise RuntimeError("Different token IDs or incorrect response order")


with TokenBatcher.greedy(model, pad_token_id=pad) as queue:
    for ids, count in [([model.config.vocab_size], 1), (rows[0], model.config.max_position_embeddings)]:
        try:
            queue.submit(ids, count)
        except ValueError:
            pass
        else:
            raise RuntimeError("Invalid request entered the queue")
    expected = [direct(ids, tokens) for ids in rows]
    for size in (1, 4):
        run("auto", size)
        for _ in range(3):
            for mode in ("direct", "auto", "auto", "direct"):
                run(mode, size)
    # Different lengths and generation budgets must stay separate.
    mixed = [(rows[0], 5), (rows[1][:-1], 5), (rows[2], 7), (rows[3], 5)]
    pending = [queue.submit(ids, count) for ids, count in mixed]
    if [f.result(timeout=60) for f in pending] != [direct(ids, count) for ids, count in mixed]:
        raise RuntimeError("Mixed requests differed")
