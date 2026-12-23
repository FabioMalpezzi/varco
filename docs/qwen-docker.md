# Qwen3.5 on Docker Desktop

On 23 December 2026 the [benchmark runner](../mlx/bench/README.md)
compared native execution with a Linux container using Varco over TCP.
The GPU ran on the Mac. The host was an M4 Max with 128 GiB, macOS
27.2.1, power mode 2, Docker Desktop with Engine 29.10.1, MLX 0.32.4
and MLX-LM 0.32.2. Other Docker services stayed up. All thermal readings
between processes and at the end were nominal.

Each row gives milliseconds for the whole group. Each run started fresh
processes in Mac, Docker, Docker, Mac order. The figures are medians
of the two process medians per side, each from five trials after one
warm-up. Two equal-length prompts had 128 input and 64 output tokens
each. Four unequal prompts had 32, 64, 128 and 256 input tokens and
16 output tokens each. The prefill step was 2,048 tokens.

| Group | Execution | Native Mac, ms | Docker, ms |
|---|---|---:|---:|
| Two equal | Serial | 599.6 | 595.1 |
| Two equal | Batch | 331.2 | 332.8 |
| Four unequal | Serial | 370.9 | 362.4 |
| Four unequal | Batch | 187.9 | 189.2 |
| Four unequal | HTTP burst | 209.9 | 185.9 |
| Four unequal | HTTP burst repeated | 210.2 | 186.4 |

HTTP used four independent simultaneous clients and disabled prompt
caching. Clients and MLX-LM shared the same environment on each side.
Only the GPU bridge crossed the VM boundary. The HTTP result includes
scheduling and streaming. It cannot establish a GPU speed advantage.
Per-client median time to first text across the two runs ranged from
113.91 to 114.45 ms natively and 109.59 to 110.81 ms in Docker.

Within each engine mode the token ID digests matched across sides and
trials. Serial and batch differed on the second equal-length prompt and
the first two unequal prompts on both sides. HTTP text hashes matched
across both runs, including warm-up. These measurements use the same
model revision and revised server source as the [Kiri comparison](qwen-kiri/server.md).
The two runtimes were measured in separate sessions.

The working tree was based on `121d438`. The image ID was
`sha256:196aa54b171cc0a9c48878989585a12ec7c7f6747e64ab7510a6ad8b69082c51`.
The commands below ran from the repository root. The HTTP command ran twice.

```sh
ENGINE=docker BENCH_COOLDOWN=1 mlx/bench/run.sh engine smoke --trials 5
ENGINE=docker BENCH_COOLDOWN=1 mlx/bench/run.sh engine 128x64 --width 2 --trials 5
ENGINE=docker BENCH_COOLDOWN=1 mlx/bench/run.sh http smoke --trials 5
```
