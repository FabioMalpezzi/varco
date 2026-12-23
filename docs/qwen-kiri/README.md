# Qwen text generation on Kiri 0.3.4

23 December 2026 · Varco 2.0 development build · Apple M4 Max, 128 GiB

Mac and Kiri produced the same token IDs for each model and generation
method in this series. The first 60 log-probability fingerprints also
matched for each model. Switching from serial generation to a batch
changed some answers on both systems.

**Qwen4 required experimental MLX-LM code.** The version pinned by
Varco rejects this model. Qwen3.5 and Qwen3.6 used the pinned version.
See the [environment, model revisions and method](method.md).

## One request with the model loaded

The table gives medians for the second generation in each process.
The range covers all warm decode rates. Times start at the call to
stream the response. Decode speed excludes prompt processing.

| Model | Runtime | Runs | Output tokens | First token (ms) | Decode (tokens/s) | Range (tokens/s) | Total (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B-Base | Native | 4 | 120 | 18.09 | 228.62 | 225.77–229.83 | 0.543 |
| Qwen3.5-0.8B-Base | Varco on Kiri | 4 | 120 | 19.79 | 229.75 | 226.66–232.12 | 0.542 |
| Qwen3.6-35B-A3B-4bit | Native | 4 | 93 | 53.08 | 132.86 | 132.39–134.19 | 0.753 |
| Qwen3.6-35B-A3B-4bit | Varco on Kiri | 4 | 93 | 51.65 | 140.83 | 140.28–141.19 | 0.712 |
| Qwen4-35B-A3B-8bit | Native | 2 | 118 | 110.20 | 60.43 | 59.69–61.18 | 2.063 |
| Qwen4-35B-A3B-8bit | Varco on Kiri | 2 | 118 | 113.89 | 65.69 | 65.68–65.7 | 1.910 |

For Qwen4, Kiri had higher warm decode rates in both pairs. Starting a
new process cost more. Median loading time was 16.70 s on Kiri and
11.35 s on the Mac. The first generation after loading took 11.82 s on
Kiri and 5.28 s on the Mac. Cache state was uncontrolled.

The Qwen4 server read 59.88 GB of weights from the Mac. Peak physical
footprint reached 83.43 GB for the Mac server and 74.72 GB for the native
process. The largest Linux container peak was 496 MB. The container
counter alone cannot describe the host memory requirement.

## Four requests ready together

Each request produced 60 tokens. The ratio compares elapsed time for
four serial calls with one batch on the same runtime. The last column
counts the answers whose token IDs changed between these methods.

| Model | Runtime | Serial (s) | Batch (s) | Batch (tokens/s) | Serial / batch | Changed |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B-Base | Native | 1.249 | 0.431 | 557.27 | 2.90× | 3/4 |
| Qwen3.5-0.8B-Base | Varco on Kiri | 1.364 | 0.541 | 443.72 | 2.52× | 3/4 |
| Qwen3.6-35B-A3B-4bit | Native | 2.405 | 1.397 | 171.77 | 1.72× | 3/4 |
| Qwen3.6-35B-A3B-4bit | Varco on Kiri | 2.525 | 1.576 | 152.24 | 1.60× | 3/4 |
| Qwen4-35B-A3B-8bit | Native | 4.900 | 2.038 | 117.78 | 2.40× | 4/4 |
| Qwen4-35B-A3B-8bit | Varco on Kiri | 4.131 | 1.595 | 150.42 | 2.59× | 4/4 |

The last native Qwen4 process took 1.80 s and 3.03 s for its two timed
batches. Both samples are included. With two processes per runtime,
that variation can move the median substantially. The results describe
one Mac, these prompts and this run.

[Summary CSV](data/summary.csv) · [Per-process observations](data/runs.jsonl) ·
[Verification script](verify.py) · [Reproduction steps](method.md#reproduction)
