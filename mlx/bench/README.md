# MLX inference benchmark protocol for Varco 2.0

This protocol separates engine performance, independent HTTP requests and
saturation. Compare the same model and workload across runtimes. A group
of four prompts submitted to one Python function measures a different
operation from four clients connecting to a server.

## Workloads

| Profile | Input tokens per prompt | Maximum output tokens per prompt |
|---|---:|---:|
| Short | 32 | 128 |
| Chat | 512 | 256 |
| Generation | 512 | 1024 |
| Code input | 2048 | 512 |
| Document | 8192 | 256 |
| Long | 16384 | 128 |
| Very long | 32768 | 128 |
| Mixed | 32, 512, 2048, 8192 | 128, 512, 256, 128 |
| Smoke | 32, 64, 128, 256 | 16, 16, 16, 16 |

Use a numeric profile such as `512x256` for uniform lengths. The two
named profiles `mixed` and `smoke` always have four clients. Check model
context and available memory before increasing length or concurrency.
The target models are the three [local Qwen revisions](../../docs/qwen-kiri/method.md).
Start with the 0.8B model. Qwen4 needs the experimental MLX-LM checkout
on both sides and its results belong in a separate table.

### Engine

* `apple` calls the installed MLX-LM benchmark with uniform lengths.
  The reference configuration uses width 1, 512 input tokens, 1024
  output tokens and five timed trials. Preserve its printed results,
  including prompt and decode rates. Its rounded total times give
  approximate wall rates. It provides no output identity check.
* `engine` processes the same list serially with `stream_generate` and
  together with `batch_generate`. Alternate their order after warm-up.
  The token budget is fixed by disabling EOS in this process only.
  Synchronize the GPU before and after each measurement. Exclude loading
  and tokenization. Record separate prompt and generation rates in that
  order, plus SHA-256 digests of the generated token IDs. Fail on any
  difference within a mode across trials or sides. Compare modes
  separately because they may choose different tokens.

### Serving

* `http` sends real streaming requests to a single local MLX-LM server
  over loopback. On Kiri and Docker Desktop both client and server run in the same container.
  Only the MLX bridge crosses the VM boundary. No HTTP port is published.
  Each client uses a separate connection to `/v1/completions`. The client
  releases all requests together (`burst`), at fixed intervals
  (`stagger`) or with seeded exponential gaps (`poisson`). The rate is
  in requests per second. Each trial is a finite wave and drains before
  the next wave. Compare scheduled and actual send times.
* The engine and HTTP workloads use deterministic synthetic words selected
  with seed 42. They check actual token counts. This controls lengths and
  does not measure linguistic quality. HTTP uses greedy decoding and honors
  EOS. Record actual output lengths, visible text hashes and cache hits.
  Scheduling can change which requests run together. Flag text variation
  and investigate before claiming equal work. A text hash cannot establish
  token identity.
* Default prompt cache capacity is zero. Repeat separately with a positive
  capacity and the same prompts to measure reuse. Keep the warm-up in
  the raw records. Check reported cached tokens before claiming a hit.
* For every request time the first nonempty text, the gaps between visible
  chunks and the end of the stream from the beginning of the HTTP call.
  A chunk can contain several tokens. TPOT is estimated as elapsed time
  after first text divided by reported completion tokens minus one.
  Exclude single-token responses from that estimate. Exact token arrival
  gaps require server instrumentation.
* Report nearest-rank percentiles by client position and input length.
  Publish p95 only from 100 measured requests per position and p99 from
  1000. These are reporting thresholds chosen for this project. A timeout,
  missing usage, incomplete stream or wrong count invalidates the run.
  Goodput counts completions meeting both predeclared first-text and
  end-to-end limits, divided by wave duration. Limits are in seconds.

### Saturation and diagnosis

Sweep uniform widths 1, 2, 4, 8 and 16. At each width repeat the same
profile with cache disabled, then repeat with caching if relevant.
Plot aggregate output tokens/s against first-text and end-to-end latency.
Compare the short client alone and in the mixed wave, with simultaneous
and delayed arrivals. A finite wave measures burst capacity. Sustained
queue growth needs a separate continuous load test.

The Mac bridge logs per-connection graph counts, uploads, reads, weight
loads and synchronizations. These include startup and warm-up. Never
divide those counts by measured tokens alone. Collect queue wait,
shape changes, exact token intervals and comparable host memory peaks
in a separate instrumented pass before attributing overhead to them.

## Collection and acceptance

Use the [Kiri launcher](../../kiri/README.md) with the official release,
a matching Varco image and server, a free GPU socket and trusted
containers. The runner enables custom Metal kernels. Run one job at a
time on an idle GPU. Use `MODEL` relative to `MODELS` (default
`$HOME/models`). For an experimental checkout set `LM_SOURCE` to its
absolute root. The runner mounts it read-only and uses it on both sides.

The default is Kiri. For Docker Desktop, set `ENGINE=docker` to use
the local Desktop socket and the Mac server over TCP through
`host.docker.internal` (default port 47800). Use a matching server
and image and trusted containers on either runtime.

Each run starts four fresh processes in order Mac, container, container, Mac.
Exclude trial zero, take medians within each process, then across the
two processes per side. Inspect both adjacent pairs and the raw spread.
For HTTP, pool the measured requests per position for percentiles.
Aggregate throughput divides actual output tokens by elapsed wall time
from the first send to the last completion, including arrival gaps.
Report first-text latency separately from throughput.

Keep raw logs under the printed local results directory. Before publishing,
record model revisions, host, memory, OS, runtime version, build changes,
cache configuration and any interference. Remove private paths from
diagnostics. Use at least five measured trials per process for release
tables and label shorter runs as pilots. The suite does not produce an
official MLPerf submission.

## Pilot commands

From the repository root with Qwen3.5-0.8B-Base in the default model
directory, the following commands exercise the three paths.

```sh
python3 mlx/bench/test_bench.py
mlx/bench/run.sh apple 32x16 --width 1 --trials 2
mlx/bench/run.sh engine mixed --trials 2
mlx/bench/run.sh http 32x128 --width 1 --trials 2
mlx/bench/run.sh http 32x128 --width 4 --trials 2
mlx/bench/run.sh http mixed --trials 2
```

[report.py](report.py) accepts the printed directory and, optionally,
`--slo FIRST_S TOTAL_S`. Compare the first client across the three HTTP
runs. Its prompt and output budget are identical. The uniform four-client
control separates the effect of adding clients from the effect of changing
the other three requests. In the mixed profile both input lengths and
output budgets vary.

[MLX-LM benchmark](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py)
provides the engine baseline. The arrival patterns follow the conventions
of [vLLM](https://docs.vllm.ai/en/latest/cli/bench/serve/). The
[AIPerf metrics](https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference)
and [MLPerf Endpoints](https://docs.mlcommons.org/endpoints-submission-docs/understand/what-is-mlperf-endpoints/)
inform the distinction between user latency and system throughput.

## Prefill, profiling and prefix reuse

The `--prefill` option controls the maximum number of prompt tokens
per sequence and step. It is passed to the MLX-LM server, the two engine
methods and the upstream benchmark. The default stays at 2048. For the
mixed four-client wave, check the 32-token client's first text alongside
the whole wave's output rate and the longest client's delay. A smaller
step can move work from one client to another. The pilot target is a
short-client p50 below 200 ms with at least 95% of baseline throughput.

[compare.py](compare.py) takes one parameter and complete run directories,
with the baseline first. It rejects different plans, model revisions and
timing-enabled runs. Each CSV row reports the first client's nearest-rank
p50 and maximum, process rates, the median of those rates, the range of
cached token counts and the number of waves whose text or token counts
changed. The two comparisons use the same trial number from the first
native process of the baseline and of the current setting, respectively.
Timing numbers alone do not establish equal work. Different scheduling
can affect the generated text. Check the engine path separately.

For the cache comparison, the HTTP client uses chat completions with a
fixed system message and a different user message on every turn, including
warm-up. Each turn starts a fresh chat with no previous answers. The
numeric profile sets the user message length and output cap. The
`--system-tokens` value counts the system content alone. Server usage
includes the chat template, so the shared token count can exceed the
system content length. Verify the total with the local tokenizer. Only
width one is supported for this controlled comparison. Cache capacity is
a count of entries. A value of zero disables reuse.

### Timing fields

Set `BENCH_TIMING=1` for a separate diagnostic pass. The runner enables
`MLX_REMOTE_STATS` inside the container and `--timing` on the Mac bridge.
[timing.py](timing.py) reads both streams and writes one record per
container process to `timing.json`. All times ending in `_us` are
microseconds. The totals cover complete logged intervals, including
startup and warm-up. Incomplete lines are counted separately.

* Client intervals cover graph recording, primitive serialization,
  flushing, socket writes, synchronization waits and reads. Primitive
  time is part of recording. The elapsed span includes application work.
* Host intervals end at a read, sync or asynchronous handoff. They cover
  reception, time queued, key handling, inputs, parsing, graph building,
  storage and GPU submission. Import time is part of parsing. The boundary
  timer can include work counted elsewhere. A queue time summed over jobs
  can exceed wall time. Idle time is sampled only at the boundary.
* Asynchronous completion samples report elapsed time from the main
  thread's handoff. They include time before the notification is handled.
  `ready_us` ends after waiting for the arrays. `packing_us` measures
  preparation of the first frame. `lock_us` and `write_us` include both
  frames when large arrays follow separately. `after_pack_us` also
  includes work between writes. Older logs only identify the end of
  packing and the end of writing. Each distribution uses nearest-rank
  p95 and p99 and counts samples strictly above one millisecond.
* Program cache counts cover lookups, including early CPU replies.
  `hit_bytes` sums header and node lengths on hits. The server still
  builds the header and compares bytes. Only the node copy is avoided.
  Capacity clears exclude cleanup when the last connection closes.

  The two ends overlap. Never add these timers to estimate wall time or
  treat GPU submission time as kernel execution time.

### Pilot on 23 December 2026

Qwen3.5-0.8B-Base at revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, M4 Max with 128 GiB, macOS
27.2.1, Kiri 0.3.4, MLX 0.32.4, MLX-LM 0.32.2. The local Varco build
was based on `121d438` with the [server source recorded here](../../docs/qwen-kiri/data/source.sha256).
The GPU bridge used a Unix socket, mapped weights and custom kernels.

For the mixed profile, the runner used two timed waves per process with
cache disabled. These are exploratory measurements. Rows follow run
order. First text is the 32-token client's nearest-rank p50 across four
timed waves per side. Rates include all four clients.

| Prefill step | Native first text (ms) | Kiri first text (ms) | Native tokens/s | Kiri tokens/s |
|---:|---:|---:|---:|---:|
| 2048 | 1224 | 1215 | 221 | 241 |
| 512 | 444 | 458 | 222 | 230 |
| 128 | 166 | 208 | 182 | 188 |
| 1024 | 1611 | 1790 | 155 | 147 |
| 256 | 610 | 552 | 173 | 173 |
| 2048 repeated | 2421 | 2145 | 164 | 166 |

Repeating the baseline exposed substantial variation on both sides.
These data cannot establish the throughput cost of a step change. All
four alternative step sizes changed at least one answer from the first
baseline. At 512 one of four measured Kiri waves also returned different
text for the shortest request compared with native at the same setting.
The example keeps its existing defaults.

For the cache test, the 2048-token system content and 32-token user
message became 2097 tokens after formatting. The warm-up populated the
cache. Each side ran ten measured single-client requests per setting
across two processes. The table uses first visible text and the
server's usage counters.

| Cache entries | Tokens reused per request | Native p50 (ms) | Kiri p50 (ms) |
|---:|---:|---:|---:|
| 0 | 0 | 253.87 | 281.14 |
| 10 | 2056 | 36.81 | 33.40 |

Text hashes and completion lengths matched for corresponding requests
with and without reuse. This measures a repeated system message on
a warm server. It gives no estimate for unrelated prompts.

[study.sh](study.sh) runs each phase separately. The prefill phase
automates the six runs below. The cache phase compares capacities 0 and
10. The instrumented engine phase uses a 512-token step. The helper uses
five timed trials per process unless `TRIALS` is set.

```sh
mlx/bench/run.sh http mixed --prefill 2048 --trials 2
mlx/bench/run.sh http mixed --prefill 512 --trials 2
mlx/bench/run.sh http mixed --prefill 128 --trials 2
mlx/bench/run.sh http mixed --prefill 1024 --trials 2
mlx/bench/run.sh http mixed --prefill 256 --trials 2
mlx/bench/run.sh http mixed --prefill 2048 --trials 2
TRIALS=5 mlx/bench/study.sh cache
TRIALS=1 mlx/bench/study.sh timing
```

The timing pilot stopped during the final native process for cooling.
The two Kiri profiles are available locally. Exclude this run from
mirrored comparisons. The parser marks a time total as unavailable if
a negative interval appears as a wrapped unsigned counter.

## Thermal checks and interpretation

On macOS the runner samples the system thermal state before each process
and once after the block. The local `thermal.tsv` stores UTC time, phase
and the raw state (0 nominal, 1 fair, 2 serious, 3 critical). The host
file records the active power mode when available. These are spot checks
of the whole machine. They cannot establish CPU temperature or detect
a transient slowdown between samples.

By default the runner records the samples. Set `BENCH_COOLDOWN=1` to wait
for nominal before starting each process. The runner checks every 30
seconds, stops after five minutes above nominal and fails if the state
is unknown. It never interrupts a timed generation. Keep the repeated
baseline even when the thermal check passes.

The comparison CSV includes prompt lengths and first-text p50s in client
order, plus the minimum and maximum number of output tokens across waves.
For a performance claim, compare corresponding positions and check the
output lengths and hashes. The timing summary counts incomplete
asynchronous notifications separately from malformed server intervals.

For each complete notification, `after_pack_us` subtracts the timestamp
after packing the first response frame from the later timestamp on that
same line. The difference includes locking, writing, optional follow-up
frames and part of the log output. It cannot isolate socket time or
lock contention. Inspect incomplete counts before interpreting the tail.

## Experimental Wi-Fi transport

[ssh_zstd.py](ssh_zstd.py) is a benchmark tool for trusted hosts with
Python 3.14 and `compression.zstd`. It runs outside both MLX endpoints.
Docker Desktop and Kiri need no change. The tool has no TCP listener and
does not start SSH, authenticate users, or change the Varco protocol.

For a Linux client and a Mac server, the tested path was

```text
Linux container -> encode -> SSH Unix socket forward -> decode -> Mac MLX server
```

Each process takes a mode, a listening Unix socket path and a target Unix
socket path, in that order. On the Mac, the decoder targets the GPU
server's private Unix socket. An SSH remote forward from the Mac makes the
decoder reachable at a private path on Linux. On Linux, the encoder targets
that forwarded path. Bind-mount the encoder socket as the container's
`MLX_REMOTE` Unix socket. Use a fresh owner-only directory on each host,
keep SSH host key verification enabled and disable SSH compression so that
only the encoder compresses data. The baseline uses the same SSH path
directly to the GPU server, omitting both relays.

Each connection has its own level-1 Zstandard stream towards the Mac.
The encoder flushes a block after each read, including short requests
that wait for a reply. Replies pass through unchanged. The decoder caps
the window at 4 MiB and processes output in blocks of at most 64 KiB.
Use isolated test data. Compression can expose information through packet
sizes and the relay has no total byte or connection quota.

Compare sequential runs in mirrored order. Keep the GPU server, model,
prompt set and sampling settings fixed. Exclude warm-up requests, check
the generated text against the baseline and record disconnects separately.
The Docker clients in the Wi-Fi trial reset connections on exit after
returning results. The encoder reports the reset and the decoder rejects
the missing frame trailer. Such sessions do not establish clean shutdown.
Invalid streams terminate the connection. Already forwarded bytes cannot
be recalled. Do not retry requests automatically.

The transport tests exercise temporary Unix sockets without a GPU.

```sh
python3 mlx/bench/test_ssh_zstd.py
```
