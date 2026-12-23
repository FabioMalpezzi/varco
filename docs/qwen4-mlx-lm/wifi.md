# Experimental Qwen4 from Docker on Linux over Wi-Fi

A 32 GiB Linux machine ran Qwen4-35B-A3B-8bit with a 3 GiB container limit.
The Mac stored the 55.77 GiB of weight files and ran the GPU work. Linux
read less than 0.1% of the size of the shards through a temporary mount.
That percentage describes file reads only. MLX graphs and replies also
crossed the network.

## Results on the M4 Max

| Mac server | Prompt tokens/s | Generated tokens/s | Mean seconds per trial |
|---|---:|---:|---:|
| Standard | 280.41 | 37.86 | 29.23 |
| Custom kernel | 1,186.72 | 43.39 | 24.21 |

The first process used the default kernel policy and verbose bridge
logging. The second allowed the same custom Metal kernel used in the
[local Docker and Kiri study](README.md) and ran without verbose logging.
It used a dedicated server and a trusted container. See the
[custom kernel restrictions](../security.md#custom-metal-kernels).
The series ran sequentially, with one process each. Logging, network
conditions and kernel settings differed. These results do not isolate
the cost of Wi-Fi or the effect of the kernel.

| Mac server | Container peak (MiB) | File bytes read by Linux | Share of shard size |
|---|---:|---:|---:|
| Standard | 556.4 | 45,957,790 | 0.077% |
| Custom kernel | 319.8 | 45,957,790 | 0.077% |

The container peak comes from the Linux cgroup memory counter before
process exit. The file counter includes all reads served by the mount,
including metadata and tokenizer files, across initialization, warm-up
and five timed trials. Both Mac server logs recorded 12 accepted files,
zero refusals and 59,882,697,720 bytes loaded directly on the Mac.

## Network during the timed trials

| Mac server | Ping replies/probes | Median RTT (ms) | p95 (ms) | Max (ms) | Linux to Mac (Mbit/s) | Mac to Linux (Mbit/s) |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 560/560 | 3.545 | 548.0 | 7080.0 | 11.79 | 6.97 |
| Custom kernel | 482/482 | 3.36 | 533.0 | 1323.0 | 13.01 | 8.44 |

The last two columns show duration-weighted SSH traffic rates. All 1,042
probes in the timed windows received replies. Across the entire first
session, including setup and teardown, two final probes were still
unanswered when monitoring stopped (793 of 795 received). The second
session received 697 of 697. The timed windows exclude these other phases.

A short median round trip coexisted with long delays. The samples cannot identify
whether an individual pause came from Wi-Fi, host scheduling or another
part of the path.

| Mac server | Trial | Generated tokens/s | Seconds | Median RTT (ms) | p95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 1 | 30.398 | 35.336 | 3.495 | 1076.0 | 7080.0 |
| Standard | 2 | 39.156 | 28.251 | 3.35 | 548.0 | 1077.0 |
| Standard | 3 | 41.356 | 27.046 | 3.66 | 403.0 | 912.0 |
| Standard | 4 | 39.448 | 27.599 | 3.475 | 504.0 | 1059.0 |
| Standard | 5 | 38.945 | 27.939 | 3.74 | 602.0 | 1253.0 |
| Custom kernel | 1 | 44.547 | 23.370 | 3.27 | 581.0 | 1323.0 |
| Custom kernel | 2 | 42.971 | 24.216 | 3.27 | 767.0 | 1279.0 |
| Custom kernel | 3 | 48.112 | 21.681 | 3.33 | 12.2 | 716.0 |
| Custom kernel | 4 | 44.162 | 23.664 | 3.36 | 520.0 | 1128.0 |
| Custom kernel | 5 | 37.177 | 28.111 | 3.6 | 682.0 | 1191.0 |

[Trial data](wifi-trials.csv) · [Ping observations](wifi-latency.csv) ·
[SSH counters and Linux radio samples](wifi-link.csv)

The CSV series labels are `full` for standard and `parity` for the
custom kernel. Timestamps are relative to the start of timed generation
in each series.

## How the model reached the Mac GPU

On 23 December 2026 a Docker container on a GEEKOM A5 running Omarchy
started MLX-LM and generated tokens with Qwen4-35B-A3B-8bit. The Linux
host had 32 GiB of RAM. The 12 safetensors files totalled 59,883,154,624
bytes (55.77 GiB). The full weight set exceeded both physical RAM and
the free disk space on that machine. There was no attempt to run an
alternative Linux implementation with swapping, offloading or a smaller
quantization.

Docker limited the client to four CPU cores' worth of time and 3 GiB
of memory with no additional swap. The container had no GPU device
request and used Docker's `none` network. The Linux host handled Wi-Fi
and SSH outside the container. Host processes and filesystem caches
are outside the scope of the container memory figures.

The model files stayed on the Mac. A temporary read-only FUSE mount
presented them to Linux. An auxiliary Unix socket over SSH served
requested byte ranges from a fixed list of files. The MLX client could
read configuration, tokenizer, tensor headers and sampled file contents.
The Varco server on the Mac opened its local shards and loaded weights
directly. A second private socket carried MLX traffic through the
[experimental Zstandard relay](../../mlx/bench/README.md#experimental-wi-fi-transport).
Linux kept no persistent copy of the shards. This private filesystem setup is outside the release
installer. The [hardware and Wi-Fi configuration](../use-cases/linux-wifi.md#test-computers-and-wireless-links)
also applies to this test.

## Workload and instrumentation

The same [model revision and experimental MLX-LM source](README.md#how-the-runs-were-made)
as the local Qwen4 benchmark ran with MLX 0.32.4 in a Linux x86-64 image.
A wrapper called the unmodified upstream benchmark's main function. Each
process ran one warm-up followed by five timed trials, each with a
synthetic 512-token prompt, 1,024 generated tokens, batch size one and
a 2,048-token prefill step. MLX-LM disabled early stopping. Its prompt
and generation rates cover different phases. Total time excludes model
loading. The reported generation rate is the arithmetic mean of the five
trial rates.

Linux recorded network activity during inference. The following
measurements cover only the timed trials. The observer timestamped
MLX-LM's unbuffered timing and trial lines on Linux. Boundaries therefore
include a small uncertainty from process scheduling and output delivery.

- Linux sent 56-byte ICMP payloads to the Mac over Wi-Fi at a target
  interval of 250 ms. Each sample is assigned by estimated send time
  (reply timestamp minus reported RTT). Loss counts missing sequence
  numbers between the first and last observed probes. The 95th percentile
  uses the nearest rank. Host scheduling can affect these times.
- Linux sampled TCP counters for the dedicated SSH connection with
  `ss` and radio statistics with `iw` approximately every half second.
  Rates use byte differences between samples nearest the boundaries,
  divided by the actual sampling intervals. They include SSH framing,
  forwarded file reads and control traffic. Linux transmit counters can
  include retransmissions. Rates measure traffic generated by this
  workload, not maximum link capacity. No bulk speed test ran alongside
  generation.

## Output verification

A separate run with the custom kernel used the [engine workload](../../mlx/bench/workload.py)
with 32, 64, 128 and 256 input tokens. It generated 16 tokens for each
prompt, both serially and as a batch. All 48 output sequences, including
warm-ups, matched the SHA-256 digests of the local native, Docker Desktop
and Kiri runs for the corresponding mode. These repeated checks used
four distinct prompts. The comparison does not imply equality across
modes or verify the 1,024-token throughput trials.

The median of five timed groups was 1.985 s serially and 1.358 s
in a batch. [Output digests and times](wifi-control.csv) include trial
zero, the warm-up.

## Scope and reproducibility

These are single-host-pair experimental results. Both runs ended with
a client reset and an incomplete Zstandard frame after MLX-LM printed
all results. This is the same [shutdown limitation](../use-cases/linux-wifi.md#experimental-compression-test)
seen with the smaller models. The benchmarks establish completed
generation requests. They do not establish clean connection teardown.

The Linux image ID was
`854b9ef53e8e1468ab633c686424becf4a6d4cd4eb4b7b21f6785d4c3742aeb8`.
The Mac server binary SHA-256 was
`6fb57410b6f26026695cff501c4fa612c14aac2a1cfe641357777379a5f303c7`.
The relay SHA-256 was
`0e0cd9963796cbef4ac40276bdfabc803bcb0b68e720c6e0ba465f2f77f6964d`.
The custom kernel run recorded 30,791 graphs and 36,354,453 nodes,
matching the local Docker benchmark. The standard run recorded 30,809
graphs and 43,544,013 nodes. The benchmark reports speed without
returning generated token IDs.
