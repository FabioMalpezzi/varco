# Quick start

From nothing to an MLX program and a PyTorch program running in a
container on the Mac's GPU. There are two paths:
[Docker Desktop](#docker-desktop), which is what most Macs have, and
[Kiri](#kiri), which has a native GPU channel on Apple silicon since 0.3.4.
The November timings below refer to Docker Desktop 29.2.1 and the earlier
patched Kiri on an Apple M4 Max.

## Docker Desktop

### 1. Install

```sh
git clone https://github.com/FabioMalpezzi/varco.git && cd varco
scripts/setup-mac.sh
```

The script checks what the Mac needs, builds both ends of both bridges and
runs one computation through each. It took about four minutes on the
machine above. What it needs, what it builds, how to install one bridge
only, and how to update or remove it are in [setup.md](setup.md).

### 2. Get the models

```sh
export MODELS="$HOME/models"     # or another directory of yours
scripts/fetch-models.sh
```

It downloads four small public models, about 3.3 GB, with the `hf` command
(`uv tool install huggingface_hub`): `mlx-community/bge-m3-mlx-fp16` and
`Qwen/Qwen3.5-0.8B-Base` into the directory `MODELS` names, and
`sentence-transformers/all-MiniLM-L6-v2` and `openai-community/gpt2` into
the Hugging Face cache. The scripts use `$HOME/models` when `MODELS` is not
set; the commands typed by hand further down this page read the variable,
so set it in every shell you run them in. With `MODELS` set to an empty
directory, a fast connection and three of the four models already in the
Hugging Face cache, it took 19 seconds on the machine above.

### 3. Run an MLX program in a container

```sh
examples/01-embeddings/run.sh
```

You should see the server start, two lines from Compose about the container
it creates, then the program's output from inside the container:

```
mlx-remote-server: mlx 0.32.4, listening on 127.0.0.1:47800
reads the files of weights under /path/to/your/models (/models in a container)
device Device(gpu, 0); model loaded in 1.09 s
query: How do I run a Linux container on a Mac?
  0.8739  On macOS, containers run inside a lightweight Linux virtual machine.
  ...
checksum of the embeddings: 118.969635
```

`Device(gpu, 0)` inside a Linux container is the bridge. Run the same
program on the Mac and compare the scores and the checksum:

```sh
examples/01-embeddings/run.sh native
```

### 4. Run a PyTorch program in a container

```sh
examples/03-pytorch-inference/run.sh
```

```
bridge server: torch 2.15.0, MPS on 127.0.0.1:47700, a process for each program
torch 2.15.0, device mps
query: How do I run a Linux container on a Mac?
  0.7716  On macOS, containers run inside a lightweight Linux virtual machine.
  ...
generated 100 tokens in 0.26 s, 379 tokens per second
```

`device mps` in a Linux container is the bridge. `run.sh native` runs it on
the Mac, and `run.sh cpu` runs the same container with the bridge turned off
(`BRIDGE=0`), which shows what the container does without it.

### 5. Do it by hand

The examples hide two steps you will want for your own programs: starting
the server, and running a container that points at it.

MLX:

```sh
mlx/server/ctl.sh start --map "/models=$MODELS"
docker run --rm -e MLX_REMOTE=host.docker.internal:47800 \
  -v "$MODELS:/models:ro" varco-mlx-lm:latest \
  python -m mlx_lm generate --model /models/Qwen/Qwen3.5-0.8B-Base --prompt "Hello" --max-tokens 30
mlx/server/ctl.sh stop
```

`--map "/models=$MODELS"` lets the server read, by itself, the weight
files that containers see under `/models`. Without it the container reads
them and uploads them, which works and is slower.
`host.docker.internal:47800` is where the container looks when
`MLX_REMOTE` is not set, so the variable is shown here only to be explicit.

PyTorch:

```sh
pytorch/server.sh start
docker run --rm -v "$PWD/examples/05-same-compose-nvidia:/app:ro" varco-torch:2.15.0 python /app/job.py
pytorch/server.sh stop
```

Nothing is passed to the container: the bridge in the image connects to
`host.docker.internal:47700` when the program first touches `"mps"`.

## Kiri

Clone the repository and prepare the [model directory](#2-get-the-models)
for the examples. Use the Docker CLI and Compose with Kiri.

1. Run `kiri/daemon.sh` in one terminal for [Kiri 0.3.4](../kiri/README.md).
   Leave GPU support enabled and the socket free. The server must be
   listening before Kiri starts a GPU container.

2. In another terminal, build both bridges from the root of the checkout.

   ```sh
   ENGINE=kiri scripts/setup-mac.sh
   ```

3. Start one bridge's server on the socket Kiri's channel leads to. There is
   one socket, so one bridge is reachable at a time. To change bridge, stop
   the server that is there and start the other.

   ```sh
   # MLX
   mlx/server/ctl.sh start --unix ~/.kiri/run/gpu.sock --map "/models=$MODELS"
   # or PyTorch
   ENGINE=kiri pytorch/server.sh start
   ```

4. Run a container with a GPU request:

   ```sh
   export DOCKER_HOST=unix://$HOME/.kiri/run/docker.sock
   # MLX
   docker run --rm --gpus all -v "$MODELS:/models:ro" varco-mlx-lm:latest \
     python -m mlx_lm generate --model /models/Qwen/Qwen3.5-0.8B-Base --prompt "Hello" --max-tokens 30
   # PyTorch
   docker run --rm --gpus all -v "$PWD/examples/05-same-compose-nvidia:/app:ro" varco-torch:2.15.0 python /app/job.py
   ```

   Kiri sets `KIRI_GPU_BRIDGE=/run/kiri/gpu.sock` in the container.
   Both clients use the mounted socket automatically. Without the GPU
   request the mount and variable are absent.

The example scripts handle steps 3 and 4 when run with `ENGINE=kiri`.
Stop any manual server before switching bridges with `mlx/server/ctl.sh stop`
or `pytorch/server.sh stop`, as appropriate.

## Check the whole installation (optional)

The steps above are the installation. The test collection goes further: it
runs every test program natively and in a container and compares the
results.

```sh
scripts/test-all.sh
```

With Docker Desktop it took 4 min 34 s, 4 min 42 s and 4 min 49 s in three
runs on the machine above. See [benchmarks.md](benchmarks.md#running-them-again)
for what each stage is, and [development.md](development.md#testing) for
the rest, the stages that run in Kiri included.

## Next

- The eight [use cases](../README.md#use-cases), each with an example.
- `scripts/doctor.sh` and [troubleshooting](troubleshooting.md) if something
  above did not print what this page says.
- [Keeping the servers running from login](setup.md#keep-the-servers-running-from-login-optional),
  so that a container finds its bridge without starting anything first.
- [Security](security.md): what the Mac end checks, and what is left to
  you.
- [Custom Metal kernels](use-cases/custom-kernels.md), if a library you run
  has its own.
