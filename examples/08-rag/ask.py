"""One short text file per passage. Keep the index in memory."""
import json
import sys
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_embeddings.utils import load

question = " ".join(sys.argv[1:]) or "Where does the astronomy club meet?"
notes = sorted(Path("/app/notes").glob("*.txt"))
texts = [p.read_text().strip() for p in notes]
if not texts or not all(texts):
    sys.exit("Provide short, nonempty .txt files in notes/.")

model, tokenizer = load("/models/mlx-community/bge-m3-mlx-fp16")
inputs = tokenizer.batch_encode_plus([question] + texts, padding=True, return_tensors="mlx")
if inputs["input_ids"].shape[1] > 512:
    sys.exit("Keep each note and the question within 512 BGE tokens.")
out = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
vectors = np.array(out.text_embeds.astype(mx.float32))
best = int(np.argmax(vectors[1:] @ vectors[0]))

prompt = f"""Note: The ferry leaves from pier 12.
Question: Where does the ferry leave from?
Answer: Pier 12.

Note: {texts[best]}
Question: {question}
Answer:"""
body = {"prompt": prompt, "temperature": 0, "max_tokens": 40, "stop": ["\n", "Note:", "Question:"]}
request = urllib.request.Request("http://llm:8080/v1/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=120) as response:
    answer = json.load(response)["choices"][0]["text"].strip()
print(f"Question: {question}\nAnswer: {answer}\nSource: {notes[best].name} — {texts[best]}")
