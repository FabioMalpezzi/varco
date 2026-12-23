# Qwen4 on the Mac, Docker Desktop and Kiri

On this M4 Max, Docker and Kiri decoded within 0.1% of each other.
The second native process reached the same range. The first native
process slowed down during generation, lowering the native average.
These runs do not establish a general speed advantage over the Mac.

A [separate Wi-Fi trial](wifi.md) ran the same model from Docker on
Omarchy with the weights stored on the Mac. It includes concurrent
network measurements. The tables here cover local execution.

## MLX-LM benchmark

The [30 measured trials](trials.csv) exclude six warm-ups. Each row
covers ten measured trials across two fresh processes. Prompt and
generation rates are tokens per second. Time covers a single request
with 512 prompt tokens and 1,024 generated tokens.

| Environment | Prompt, tokens/s | Generation, tokens/s | Time, s |
|---|---:|---:|---:|
| Native Mac | 1,255.79 | 54.83 | 19.23 |
| Varco on Docker Desktop | 1,305.01 | 58.52 | 17.89 |
| Varco on Kiri | 1,367.02 | 58.57 | 17.86 |

The table below gives the two halves in execution order. Each line
is a fresh process with five measured trials.

| Order | Environment | Prompt, tokens/s | Generation, tokens/s |
|---:|---|---:|---:|
| 1 | Native Mac | 1,140.93 | 51.15 |
| 2 | Docker | 1,311.54 | 58.60 |
| 3 | Kiri | 1,367.08 | 58.66 |
| 4 | Kiri | 1,366.97 | 58.48 |
| 5 | Docker | 1,298.48 | 58.44 |
| 6 | Native Mac | 1,370.65 | 58.51 |

All six processes started at the nominal macOS thermal state. The runner
waited 60 to 90 seconds between processes for that state to return.
During the first native process, generation went from 57.63 tokens/s
on trial one to 48.10 on trial five. Thermal sampling started partway
through that process and recorded state 1. Samples during the second
native process stayed at 0. The cause of the variation is unresolved.
Both native results are included. Each container process sent 30,791
graphs and the Mac bridge loaded 59,882,697,720 bytes of weights.

## How the runs were made

The Mac was an M4 Max with 128 GiB on macOS 27.2.1, power mode 2,
on 23 December 2026. Docker Desktop used Engine 29.10.1 and the Mac
bridge over TCP. Kiri 0.3.4 used the external Unix socket. Both runtimes
used the same Linux image layers and Varco input label `1f28287a7c48aa04`.
Existing Docker services stayed up. The benchmark used one GPU workload
at a time. Both container runs used the Mac GPU through Varco.

The model was `mlx-community/Qwen4-35B-A3B-8bit`, revision
`b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`. All three environments
used MLX 0.32.4 and the same [experimental MLX-LM checkout](https://github.com/ml-explore/mlx-lm/commit/e3ddb0ae8692f87b9be319845b59aba692bbd373)
from [PR 2141](https://github.com/ml-explore/mlx-lm/pull/2141).
The pinned MLX-LM 0.32.2 does not support this model. Transformers
issued a model configuration warning on the Mac. The benchmark measures
text generation speed and does not establish model quality.

The command in each environment was `python -u -m mlx_lm.benchmark`
with `--model` pointing to the model directory. The script seeds MLX
with zero, generates a synthetic prompt and disables early stopping.
Each fresh process runs one full warm-up and five timed trials. The
defaults are 512 input tokens, 1,024 generated tokens, batch size one
and a prefill step of 2,048 tokens. Loading is outside the timer.
The order was Mac, Docker, Kiri, Kiri, Docker, Mac. Each reported rate
is the mean of the two process averages. Time is the mean of the ten
printed trial durations. Prompt throughput and decode throughput
measure different phases.

MLX-LM's peak memory counter in Linux excludes the Mac bridge and
its weights. The values in the raw logs cannot be compared to native
Mac memory usage. The benchmark does not report generated token IDs.

The Varco working tree was based on `121d438`. The SHA-256 of
`mlx/server/mlx_remote_server.cpp` was
`b8b48819a9fd2026e73f37daa145a7a1b9a22ea3df2c42f0371a40c679cd090a`.
The SHA-256 of the upstream benchmark was
`0ef83adbe09c75873fd69435cdeef559656a85f4dae5d607927931edba1d16b3`.

## Separate check with four different prompt lengths

The [engine workload](../../mlx/bench/workload.py) ran the smoke profile
with 32, 64, 128 and 256 input tokens, generating 16 tokens for each
prompt. The table shows seconds to finish all four, excluding loading,
tokenization and one warm-up per mode. It is a separate test from the
upstream benchmark. There were no HTTP clients.

| Environment | Serial, s | Batch, s |
|---|---:|---:|
| Native Mac | 1.679 | 1.082 |
| Varco on Docker Desktop | 1.584 | 1.143 |
| Varco on Kiri | 1.553 | 1.068 |

Each runtime ran in its own Mac, container, container, Mac block.
The table takes the median of five trials in each process, then the
median of the [process medians](control.csv) for each environment.
The Mac has four processes, each container runtime two. The native
batch median was 1.112 s in the Docker block and 1.074 s in the Kiri
block. One second of stack sampling overlapped the first Docker
process. These short runs primarily check output agreement.

Within each mode, SHA-256 digests of the generated token IDs matched
across all eight processes, including warm-ups. Switching from serial
to batch changed the last three outputs on all three systems.
