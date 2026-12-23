"""Time greedy GPT-2 generation on new and repeated prompt lengths in one process."""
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
lengths = [64, 128, 192, 256, 320, 384]
with torch.no_grad():
    for phase, sizes in [("warmup", [0, 0]), ("new", lengths), ("repeat", lengths)]:
        for extra in sizes:
            text = "The container runs on the Mac and" + " more" * extra
            prompt = tokenizer(text, return_tensors="pt").to("mps")
            start = time.perf_counter()
            out = model.generate(**prompt, max_new_tokens=60, min_new_tokens=60, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id).cpu()
            elapsed = time.perf_counter() - start
            digest = hashlib.sha256(out.numpy().tobytes()).hexdigest()
            print(phase, prompt["input_ids"].shape[1], elapsed, digest, flush=True)
