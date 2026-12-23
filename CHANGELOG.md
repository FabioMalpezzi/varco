# Changelog

## 2.0.0 (23 December 2026)

- Document [experimental MLX over local Wi-Fi](docs/use-cases/linux-wifi.md)
  from a separate Linux host, with an optional Zstandard benchmark relay.
- Add a [two-container RAG example](examples/08-rag/README.md) with
  BGE-M3 and Qwen, including a [trace of both GPU connections](docs/use-cases/rag.md).
- Add [MLX inference benchmarks](mlx/bench/README.md) for Docker Desktop
  and Kiri, with [Qwen4 results](docs/qwen4-mlx-lm/README.md) from
  the upstream MLX-LM benchmark using an experimental model implementation.
- The MLX server now looks up cached programs without copying node bytes,
  bounds initial allocations from graph counts and applies the primitive
  cache limit to compiled entries too. The [Qwen tests](docs/qwen-kiri/server.md)
  found lower parsing times and little change in generation time.
- Add [optional automatic batching](pytorch/README.md#automatic-batching-for-text-generation)
  for independent PyTorch prompts in one process. A worker groups requests
  with matching input and output lengths and returns a future for each.
- Reduce the time to generate 60 tokens with GPT-2 on new prompt lengths
  by 8.9% in [a Kiri 0.3.4 test on an M4 Max](docs/benchmarks.md#gpt-2-with-changing-prompt-lengths-on-kiri-034).
  PyTorch can infer the layout for a single query and a dense float32
  cache without running the full meta kernels. Repeated prompts showed
  no consistent gain.
- Preserve files and sockets already at the configured path. After a
  crash, [check for a stale socket](kiri/README.md#if-the-server-stops-unexpectedly)
  before restarting. The PyTorch launcher now waits for its own server
  to listen even when an unrelated TCP port is open.
- Apply the MLX disconnect test's timeout to the initial greeting too.
- Use [Kiri 0.3.4](kiri/README.md) on Apple silicon without rebuilding
  the engine. Start the daemon with `kiri/daemon.sh`. Both Linux clients connect to the Unix socket mounted by
  `--gpus all`. The external Varco server runs on the Mac.
- Leave the GPU driver unspecified in the Compose examples. Kiri rejects
  an explicit NVIDIA driver on Apple silicon.
- Keep Docker Desktop and the earlier patched Kiri TCP addresses. The
  wire protocols stay at MLX 11 and PyTorch 3. Report a connection reset
  during connect in the same way as a reset before the greeting.
- Upgrade pip in the embeddings image to parse the mlx-audio metadata.
  Rebuild images from this checkout when upgrading. If setup reports a
  stale `mlx/upstream`, save local changes and move that directory aside
  before rerunning setup.

## 0.2.0 (20 November 2026)

- Added an opt-in native Mac HTTP server for MLX-LM. Two queues share one
  model and one GPU stream. Short prompts get priority between blocks of
  up to 512 tokens. A long request gets a turn after at most four short
  turns when both queues have work.
- Added an HTTP check for streaming, client disconnects and sustained short
  traffic, and a repeatable burst comparison. See the [native server guide](docs/native-priority.md)
  for the command and measurements on an M4 Max.

## 0.1.2 (18 November 2026)

- The two Kiri patches are against Kiri's commit `69dc0b7`, its `main` of
  18 November 2026 (they were against `260cf66`). On a Kiri built from that
  commit the channel, the refusals, the diagnosis and the seven examples
  were run again.
- Kiri does not plan to include the channel (its issue 356, closed as not
  planned): the patch stays in this repository.

## 0.1.1 (16 November 2026)

- The two Kiri patches are against Kiri's commit `260cf66` (they were
  against `baa2d41`). On a Kiri built from that commit the channel, the
  installation, the diagnosis and one example per bridge were run again.

## 0.1.0 (16 November 2026)

The first release.

varco lets MLX and PyTorch programs in Linux containers on a Mac compute on
the Mac's Apple GPU, unchanged. It is an experimental prototype, written by
one person and measured on one machine (Apple M4 Max, 128 GB).

- MLX bridge: a remote gpu backend for MLX 0.32.4 on Linux, as a patch
  against the upstream tag, and a C++ server for the Mac. Protocol version
  11. The server checks every node of a graph against a rule for its
  primitive before it runs it, reads weight files itself under the
  directories it is started with, answers small reads ahead of its queue,
  and takes custom Metal kernels only when started with `--custom-kernels`.
- PyTorch bridge: an MPS backend for PyTorch 2.15.0 on Linux, and a server
  for the Mac with a process per program. Protocol version 3. The Mac end
  runs only the operators of a list made from PyTorch's own declarations.
- Kiri: two patches against `baa2d41`, the GPU channel for `--gpus`
  containers and a change to the memory balloon's headroom. With
  `ENGINE=kiri` the installation, the diagnosis, the examples and the
  tests that need one server run through that channel.
- Seven runnable examples, the tests of both bridges with comparisons by
  the SHA-256 of the results' bytes, and the measurements with their method.
- Installation in one command (`scripts/setup-mac.sh`), a diagnosis
  (`scripts/doctor.sh`), and optional launchd agents that keep the servers
  running from login (`scripts/autostart.sh`). The container images are
  built on the user's Mac.

The two wire protocols are described in
[docs/protocol-mlx.md](docs/protocol-mlx.md) and
[docs/protocol-pytorch.md](docs/protocol-pytorch.md), and what the release
runs and does not run in [docs/compatibility.md](docs/compatibility.md).
