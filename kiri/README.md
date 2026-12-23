# Varco on Kiri 0.3.4

Use the [Apple silicon release](https://github.com/libracoder/kiri/releases/tag/v0.3.4).
Kiri provides the channel. Varco provides the MLX or PyTorch server.
The GPU feature must remain enabled. Kiri normally starts its own Metal
HTTP service, which cannot answer Varco's binary requests.

## Start the daemon

Save work in running containers and quit any existing Kiri instance normally.
From the Varco checkout, run the launcher in its own terminal.

```sh
kiri/daemon.sh
```

The launcher runs the executable inside `/Applications/Kiri.app` in the
foreground and sets `KIRI_GPU_SOCK=$HOME/.kiri/run/gpu.sock` **for the
daemon**. If the app is elsewhere, set `KIRI_BIN` to the full path of
its `Contents/MacOS/kiri` executable. The launcher leaves Kiri's image
store unchanged. The release tests used a separate `KIRI_DATA_DIR`.

Keep the daemon running. Setting the variable in a container or in the
shell that runs setup cannot change a running daemon. Leave the host
socket free for setup, which tries each server in turn. Use the
[quick start](../docs/quickstart.md#kiri) in a second terminal. Kiri's
HTTP self-test expects a different server. Check Varco with
`ENGINE=kiri scripts/doctor.sh` instead.

### If the server stops unexpectedly

Use a private directory for the host socket. The servers refuse to replace
an existing path. After a crash, even an automatic restart can fail if the
socket remains. Stop the affected agent and check who owns the path.
Move the socket aside only after confirming that it belonged to the
stopped server and has no listener. Alternatively, choose an unused path
and set the same `WHERE` for the daemon launcher and the bridge.

## Container interface

Kiri mounts `/run/kiri/gpu.sock` and sets `KIRI_GPU_BRIDGE` to its path
for Docker GPU requests. The clients also accept the earlier TCP address.
A Compose reservation should use `count: all` and `capabilities: [gpu]`.
Omit the driver because Kiri rejects the NVIDIA driver on Apple silicon.

## Release checks

On 22 December 2026 on an Apple M4 Max running macOS 27.2.1, the
official arm64 build of Kiri 0.3.4 ran with its default VM and an external
GPU socket. Both servers used the same host path, one at a time.
The tests checked correctness. The [November benchmarks](../docs/benchmarks.md)
used the earlier patches.

| Run with `ENGINE=kiri` | Result |
|---|---|
| `scripts/setup-mac.sh` | Both images returned 87.0 on the GPU, as on the Mac. |
| `scripts/test-all.sh mlx` | All five Kiri stages passed. Of 58 coverage cases, 57 matched byte for byte and one had the declared CPU difference. Both BGE-M3 outputs matched byte for byte. All eight generation results matched. |
| `scripts/test-all.sh pytorch` | All 47 inference cases matched exactly. Of 68 training cases, 62 matched exactly, four met their existing tolerances and two raised the expected errors on both sides. |
| Examples 1–7 | All seven completed, including the Compose GPU requests, two concurrent containers and the opt-in Metal kernel. |

On 23 December, [example 8](../docs/use-cases/rag.md) also ran on Kiri 0.3.4.
Both services requested the GPU and the answer cited the correct note.

Without a GPU request, a container received neither the mount nor
`KIRI_GPU_BRIDGE`. PyTorch reported MPS unavailable. The Docker and
Compose tests used the external server. They do not cover Kubernetes,
the built-in HTTP service, Windows or Linux hosts.

## Historical patches

The rest of this page describes the November prototype against Kiri
`69dc0b7`. Both patches are Apache-2.0 ([license](LICENSE-APACHE-2.0)).
Keep them for reproducing the earlier measurements only. The channel was
proposed on 16 November in [issue 356](https://github.com/libracoder/kiri/issues/356).
Kiri reopened it on 21 December and shipped its own implementation on
22 December. The maintainer [credited the prototype and measurements](https://github.com/libracoder/kiri/issues/356#issuecomment-7959658996).
The release isolates access through a mount instead of a
TCP listener in the container's network namespace.

The memory change was reported in Kiri's
[issue 210](https://github.com/libracoder/kiri/issues/210), which tracks the
same cause and was fixed separately in [PR 608](https://github.com/libracoder/kiri/pull/608).

| Patch | What it does |
|---|---|
| [`0001-gpu-bridge-channel.patch`](patches/0001-gpu-bridge-channel.patch) | The channel. On an Apple-silicon Mac, a container created with a GPU request gets its end of the bridge. Nine files. |
| [`0002-memory-headroom-after-shortage.patch`](patches/0002-memory-headroom-after-shortage.patch) | A fix to the memory balloon, found while measuring. One file. Independent of the first. |

Each applies alone to `69dc0b7`, and both apply together.

## The channel

Kiri at that commit refuses `--gpus`: it has no GPU to give. With the patch, on an
Apple-silicon Mac:

- A container created with a device request whose capabilities name `gpu`
  (`docker run --gpus all`, or Compose's
  `deploy.resources.reservations.devices` with `capabilities: [gpu]`, with
  any driver name) is accepted. Any other device request is still refused,
  and so is a GPU request on any other host.
- Kiri's guest agent opens a listener at `127.0.0.1:47700` inside that
  container's network namespace, before the program starts.
- Each connection to it is relayed over vsock (port 1041) to the daemon on
  the Mac, which connects it to the Unix socket `run/gpu.sock` in Kiri's
  state directory (`~/.kiri/run/gpu.sock`). That is where a bridge's server
  listens. With no server there the container sees its connection close.
- The container's bytes travel framed (`u32` length, big endian, then the
  bytes; an empty frame for the end), because a plain half-close after a
  large write was not seen by the Mac.
- The variable `KIRI_GPU_BRIDGE=127.0.0.1:47700` is set in the container,
  unless the container sets it itself.
- `docker inspect` shows the request under `HostConfig.DeviceRequests`.

The listener is for that container alone, and Kiri refuses what would share
it:

- `--gpus` together with `--network host` or `--network container:...`:
  "conflicting options: --gpus and --network host: the GPU bridge needs a
  network namespace of the container's own".
- A container without `--gpus` that asks for the network of one that has
  it, `--network container:A`: "conflicting options: --network container:A
  and the --gpus of A: the GPU bridge listens in that network namespace,
  for A alone". The daemon follows a chain of `container:` to the container
  the namespace belongs to and refuses if any container on the way has the
  bridge, when the container is created and when it is started. The guest
  agent refuses as well to join a namespace that holds a bridge listener.

The channel leads to one socket, so one bridge's server is reachable at a
time. Kiri also forwards `host.docker.internal:PORT` of every container to
the Mac's loopback: a bridge server that listens on a TCP port is reached
by containers started without `--gpus`. With `ENGINE=kiri` the scripts of
this repository start the servers on the socket and on no port
([setup](../docs/setup.md#docker-desktop-or-kiri)).

The files: `crates/kiri-proto/src/lib.rs` (the two port numbers),
`crates/kiri/src/daemon/hostopts.rs` and `api.rs` (accepting the request,
the variable), `engine.rs` and `ports.rs` (the daemon's end of the relay,
the refusal of a joined network), `crates/kiri-init/src/linux/hostopts.rs`,
`container.rs`, `agent.rs` and `relay.rs` (the guest's end).

## The memory headroom

Kiri gives memory back to macOS with a balloon that shrinks the virtual
machine to what the guest counts as used plus 256 MiB. A program that keeps
reading files (a language model's weights are not in that count) ran short
at that point, stalled until the guest's pressure event got it 1 GiB back,
and then the shrinking began again: one stall of 213–226 ms every 4
seconds. The patch keeps more headroom after a shortage (what was not
enough, plus the usual 256 MiB, at most 2 GiB) and gives it back a step
every ten calm minutes.

Measured: 5 to 7 stalls in 40 generations before; one stall in the first 40
after (the one it learns from), then 0 in 60
([benchmarks](../docs/benchmarks.md#a-stall-in-kiri-and-its-fix)).

## Applying and building

```sh
kiri/apply.sh             # clones Kiri at 69dc0b7 into kiri/kiri-src and applies both patches
```

Then build Kiri as its own `docs/development.md` says, from that directory.
The times are from a fresh clone on an Apple M4 Max; the first two steps
need a Docker engine that is running:

```sh
cargo xtask kernel        # the guest kernel: 123 s
cargo xtask disk          # the data disk template: 4 s
cargo xtask guest         # the guest's initramfs, with the patched agent: 13 s
cargo xtask host          # target/release/kiri, signed with the virtualization entitlement: 71 s
```

A second build on the same machine took 107 s where the first took 211 s,
because Docker had the kernel's build in its cache: 28 s for the kernel, 3
for the disk, 11 for the guest and 65 for the host.

Start the daemon it builds. It finds its guest files by itself, and
`KIRI_DATA_DIR` keeps its data apart from that of an installed Kiri:

```sh
KIRI_DATA_DIR=$PWD/target/gpu-data target/release/kiri daemon
```

Its Docker socket is `~/.kiri/run/docker.sock`, where `docker version`
reports `Server: Kiri` (with `Version: 27.5.1`, the Docker engine version
Kiri gives itself, for a build from `69dc0b7`). How
to use it from there is in the [quick start](../docs/quickstart.md#kiri).

The daemon keeps its images in its data directory. One started from a new
build, with a `KIRI_DATA_DIR` of its own, does not show the images of an
earlier Kiri, which are still in the earlier directory.

When port 80 is in use on the Mac the daemon prints at start
`WARN container domains off error=port 80 is taken; pick another in Settings → Domains`.
It does not affect the bridge.

`docker build` against this daemon runs its builder in a container of the
engine, and the image stays in the builder unless the build is given
`--load`. The build scripts of this repository pass it
([setup](../docs/setup.md#docker-desktop-or-kiri)).

## What was verified, and what was not

On 18 November 2026 the patches were moved from `260cf66` to `69dc0b7`,
31 commits later. In the channel, two places had changed around it and
keep both changes: the guest agent now waits for the container's root
before it reports the start, and opens the bridge's listener after that,
while the program still waits for its network; and the daemon's startup
keeps the files of containers missing from a damaged container list, and
starts the bridge's listener just before. The memory patch applied as it
was. On that commit, on an Apple M4 Max, with Docker's cache: each patch
applies alone and both together; the four build steps complete in 123 s;
`cargo test -p kiri` passes (428 tests, 6 ignored), with the ten named
below; the listener, the variable and the refusals behave as described;
and through that daemon, with its default virtual machine and the images
copied from Docker Desktop, `scripts/doctor.sh` with each bridge's server
alone on the socket and the seven examples completed with status 0.

The patches were written against Kiri's commit `baa2d41` and moved to
`260cf66` on 16 November 2026, 20 commits later: two hunks were placed
again by hand, and the unit test of the refusals was given the two fields
Kiri had added to a container. On a fresh clone at `260cf66` with both
patches, on an Apple M4 Max: the four build steps complete (103 s with
Docker's cache), the ten unit tests named below pass, the channel and the
four refusals behave as described, and through that daemon, with its
default virtual machine and the images copied from Docker Desktop,
`ENGINE=kiri scripts/setup-mac.sh`, `scripts/doctor.sh` with each bridge's
server alone on the socket, and examples 1 and 5 gave the results of the
earlier commit.

Verified on a fresh clone of upstream Kiri at `baa2d41`, on an Apple M4 Max:

- each patch applies alone, and both apply together (`scripts/check.sh`);
- with both applied, the four build steps above complete;
- the unit tests the patches add or change in the `kiri` crate pass:
  `cargo test -p kiri hostopts` (7 tests), `cargo test -p kiri joined_network`
  (2 tests) and `cargo test -p kiri a_shortage_leaves_more_headroom`
  (1 test);
- on the daemon started as above, a container started with `--gpus all` has
  `KIRI_GPU_BRIDGE=127.0.0.1:47700` and a listener at that address, and a
  container started without `--gpus` has neither: its connection to
  `127.0.0.1:47700` is refused, and Kiri closes at once a connection to a
  port of `host.docker.internal` on which nothing listens on the Mac. Both
  bridges then tell the program that no server answered and that the
  container must be started with `--gpus all`;
- `docker run --network container:A`, where A has `--gpus`, and `--gpus`
  with `--network host` are refused with the two messages above;
- on the same daemon, on 16 November 2026 and with the virtual machine at 8
  CPUs and 16 GiB: the images built in Kiri
  (`ENGINE=kiri scripts/setup-mac.sh`), `scripts/doctor.sh` with each
  bridge's server alone on the socket, the seven examples, the stages of
  `mlx/tests/run-all.sh` that need one server, Qwen3.6-35B-A3B-4bit with
  `mlx/tests/lm.sh`, `pytorch/compat.sh`, and `scripts/autostart.sh` with
  one bridge. The results are in the
  [benchmarks](../docs/benchmarks.md#measured-again-on-the-released-code);
- on a daemon from a second build, with the default virtual machine of 2
  CPUs and 8 GiB: the images built in Kiri in 331 s, of which 237 for the
  three MLX images, `scripts/doctor.sh` with no server running, examples 1
  and 5, and `torch.backends.mps.is_available()` printing `False` in a
  container started without `--gpus`.

Not verified:

- the changed unit test of `kiri-init`, which is a Linux program, and
  Kiri's other tests;
- builds for Linux, Intel Macs and Windows;
- the headroom's step down after ten calm minutes;
- the same stall on a released Kiri;
- the test collections and the timed models of the released code with
  Kiri's default virtual machine of 2 CPUs and 8 GiB.

One fault is known: a connection was left open in an edge case, which was
not reproduced.
