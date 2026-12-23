"""Generate four continuations sequentially and in a batch on MPS.

Each line gives the batch size, seconds for all four prompts, aggregate
tokens per second and the digest of the complete output in prompt order.
The first two lines are warm-ups. Compare digests with the native Mac run.
"""
import hashlib
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

hub = os.environ.get("MODELS", os.path.expanduser("~/.cache/huggingface/hub"))
folder = f"{hub}/models--openai-community--gpt2/snapshots"
path = f"{folder}/{sorted(os.listdir(folder))[0]}"
if not torch.backends.mps.is_available():
    raise RuntimeError("The benchmark requires MPS.")
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).eval().to("mps")
texts = [f"The {noun} runs on the Mac and" for noun in ("container", "model", "program", "server")]
inputs = tokenizer(texts, return_tensors="pt").to("mps")
single = [{k: v[i:i + 1].clone() for k, v in inputs.items()} for i in range(len(texts))]
batched = [inputs]
tokens = 60


def run(prompts):
    start = time.perf_counter()
    outputs = [model.generate(**prompt, max_new_tokens=tokens, min_new_tokens=tokens,
                              do_sample=False, pad_token_id=tokenizer.eos_token_id).cpu() for prompt in prompts]
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(torch.cat(outputs).numpy().tobytes()).hexdigest()
    print(len(prompts[0]["input_ids"]), elapsed, len(texts) * tokens / elapsed, digest, flush=True)
    return digest


with torch.no_grad():
    reference = run(single)
    for prompts in [batched] + [single, batched, batched, single] * 3:
        if run(prompts) != reference:
            raise RuntimeError("The token IDs differ from the first sequential run.")
