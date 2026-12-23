# How to check or repeat the Qwen measurements

## Environment

The host was an Apple M4 Max with 128 GiB of unified memory on macOS 27.2.1
(build 26B131). Kiri 0.3.4 ran the Linux container. Both sides used MLX
0.32.4. Varco was a local development build based on
`121d438a571a9e6f3323f502d124b7e94035e1bb` with changes to the server
and its launcher. [Source checksums](data/source.sha256) identify the
files used. Run `shasum -a 256 -c docs/qwen-kiri/data/source.sha256`
from the repository root to compare a checkout.

The model IDs and revisions come from the local download metadata for
the configuration and all weight shards.

| Key | Model | Revision |
|---|---|---|
| small | Qwen/Qwen3.5-0.8B-Base | dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 |
| large | mlx-community/Qwen3.6-35B-A3B-4bit | 38740b847e4cb78f352aba30aa41c76e08e6eb46 |
| qwen4 | mlx-community/Qwen4-35B-A3B-8bit | b53e4e4ca4baad8b669c019e3d84f5235bbc3f91 |

Qwen3.5 and Qwen3.6 ran with MLX-LM 0.32.2. That version rejects
`qwen4_moe`. For Qwen4 we used the same experimental MLX-LM
[source](https://github.com/ml-explore/mlx-lm/commit/e3ddb0ae8692f87b9be319845b59aba692bbd373)
from [PR 2141](https://github.com/ml-explore/mlx-lm/pull/2141) on both sides.
Transformers was 5.23.0 on the Mac and 5.27.1 in the container. The Mac
reported a model configuration warning for Qwen4. The comparison checks
agreement between these two executions. It does not evaluate answer
quality, multimodal inputs or the oMLX HTTP service.

## Measurement protocol

The series started again from scratch after another application stopped.
Earlier runs are excluded. Each block ran one process at a time in the
order Mac, Kiri, Kiri, Mac. The host server read mapped weights directly.
Only the container used the Unix socket. The desktop remained active. GPU utilization
samples before Qwen4, Qwen3.5 single, Qwen3.5 four, Qwen3.6 single and
Qwen3.6 four were 0%, 83%, 0%, 0% and 48%, respectively. The samples
were taken as one workload followed another. They cannot establish
whether other work overlapped the timed calls.

* **One request.** [observe.py](workload/observe.py) records both calls
  made by [qwen.py](../../mlx/tests/qwen.py) with a 120-token limit.
  The prompt was “Spiega in tre frasi che cos'è un container Linux.”
  The first response and the last response are timed from the start of
  streaming. Loading and prompt formatting are excluded. Decode speed
  comes from MLX-LM. We take each metric's median over the second call
  per process. Qwen3.5 and Qwen3.6 each ran two blocks, Qwen4 one.
* **Four requests.** [four.py](workload/four.py) substitutes Linux,
  Docker, Windows and Python in that prompt. Each model ran one block.
  Each process warmed up both methods and then ran serial, batch, batch,
  serial. The timer includes prompt processing and GPU synchronization.
  We take the median time per method within each process, then the median
  across processes. Aggregate speed is 240 tokens divided by batch time.
  The two methods also use different APIs, `stream_generate` and
  `batch_generate`. This trial cannot isolate the effect of batch size.
* **Agreement.** [logits.py](../../mlx/tests/logits.py) records 60 token
  IDs and the first 12 hex digits of SHA-256 for each float32
  log-probability vector. These fingerprints are a limited check.
  [verify.py](verify.py) also compares the full output ID lists within
  each mode, including warm-ups. It reports how many of the four outputs
  change when switching modes.
* **Qwen4 memory.** [all.py](workload/all.py) reused the same model for
  all three workloads. The native high-water mark comes from macOS
  `time -l`. [usage.c](workload/usage.c) reads the dedicated Mac server's
  lifetime peak physical footprint. The container's cgroup peak includes
  cache and excludes the rest of the VM. These counters cover different
  resources and should be read separately.

## Reproduction

[The observations](data/runs.jsonl) contain the measurement fields only.
Each line represents a process. For Qwen3.5 and Qwen3.6 the process
numbers restart for the four-request block. The checks run with Python 3
and the standard library from the repository root.

```sh
python3 docs/qwen-kiri/verify.py | diff - docs/qwen-kiri/data/summary.csv
```

For a new measurement, use an idle Mac with Kiri running, the Varco
MLX environment built on the host and the matching `varco-mlx-lm:latest`
image in Kiri. Leave the GPU socket free. The runners enable custom
Metal kernels on the Mac, so only run with trusted containers and code.
Place the three local model directories under `$HOME/models` using the
IDs above as relative paths.

Run `bash docs/qwen-kiri/prepare.sh` from the repository root. Set
`R` to the absolute repository root, `T` to the temporary directory
printed by the script and `M` to the absolute Qwen4 model directory.
Export all three variables. Place the experimental MLX-LM checkout at
`$T/lm`. Its generated `mlx_lm/_version.py` contained
`__version__ = "0.0.0+e3ddb0a"` for this test.

From that temporary directory run `bash run` for Qwen4. In a subshell
change to its `others` directory and export `T=$PWD` there. Run
`bash bench small`, `bash batch small`, `bash bench large` and
`bash batch large` in order. The [runners](runners) record server
and client logs locally. From the repository root with the original
value of `T`, use `python3 docs/qwen-kiri/collect.py "$T"` to extract
the measurements to standard output. Save them to a new JSONL file and
pass its path to `verify.py` to check the run and print a new CSV.
