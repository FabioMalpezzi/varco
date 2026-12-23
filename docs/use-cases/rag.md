# Ask questions about local documents

A developer building a search assistant can run retrieval and generation
as separate Linux services on a Mac. [Example 8](../../examples/08-rag/README.md)
uses three small notes to show the whole path. Change one fact in a
note and ask the same question again. The next run rebuilds the index
from the files on disk.

The [experimental Wi-Fi trial](linux-wifi.md) places both containers on
a separate Linux host and keeps the GPU server on the Mac.

## What crosses each connection

```text
Linux containers                         macOS

ask  (BGE-M3) ───── MLX graphs ──────┐
  │                                  │
  │ HTTP  /v1/completions            ├── Varco MLX server ── Apple GPU
  │ question + selected passage      │
  ▼                                  │
llm  (Qwen) ─────── MLX graphs ──────┘
```

1. The [Compose project](../../examples/08-rag/compose.yaml) starts
   MLX-LM and waits for its health check. Only `ask` mounts the notes.
2. [ask.py](../../examples/08-rag/ask.py) embeds the question and all
   passages in one BGE-M3 batch. It ranks the vectors with NumPy in
   the container and picks the largest dot product.
3. The client sends the selected passage and question to Qwen over
   the Compose network. The prompt also contains a fixed formatting
   example. The client prints the answer and appends the original note.
4. Compose removes the services after the request. The launcher stops
   the bridge if it started it. An existing compatible bridge stays up.

The Python application uses standard MLX libraries and HTTP. Varco's
Linux MLX backend forwards GPU work from **both** processes. The Mac
server reads mapped model weights and runs the graphs. The HTTP
request between containers is independent of the GPU connection.

## Evidence from Docker Desktop

On 23 December 2026 the default question returned **Room B-17** and
`meetings.txt` on Docker Desktop and Kiri 0.3.4. Docker also returned
**Juniper** from `telescope.txt` and **October 18** from `contest.txt`.
These are checks of three sample questions.

For a separate Docker Desktop check, the Mac server ran with verbose
logging on port 47838. Inspection of both running containers showed
`MLX_REMOTE=host.docker.internal:47838`. The bridge opened each model's
safetensors file under the corresponding model directory and recorded
the following totals for the default question, including model startup.

| Service | Model | Connection | Graphs | Graph nodes | Weight bytes loaded |
|---|---|---:|---:|---:|---:|
| ask | BGE-M3 | 2 | 4 | 1,651 | 1,135,509,504 |
| llm | Qwen3.5-0.8B-Base | 1 | 63 | 53,251 | 1,504,791,232 |

Connection numbers are local to this run. Graph nodes count operations
in the submitted graphs. They do not measure GPU utilization or speed.
The weight counts are bytes read by the Mac server, not network traffic.
The [filtered trace](rag-trace.txt) preserves the two connection records
without host paths, container IDs or process IDs.

The test used an Apple M4 Max with 128 GiB, macOS 27.2.1, Docker Desktop
Engine 29.10.1, MLX 0.32.4 and MLX-LM 0.32.2. The model revisions were
`a37eddded9a6a1273a87fb8b0da0d1cdbd98aeec` for BGE-M3 and
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` for Qwen. The server source
SHA-256 was `b8b48819a9fd2026e73f37daa145a7a1b9a22ea3df2c42f0371a40c679cd090a`.

## Check a run on your Mac

After a normal run that starts its own bridge, inspect the connection
summaries in `mlx/logs/server-example.log`. Look for two connections
with nonzero graph and weight counts. Health probes can create
additional connections with zero graphs. A borrowed server writes
to its own log. Counts can change with the prompt and model.

## Scope and trust

The example publishes no HTTP port on the Mac. It uses two read-only
model mounts and one read-only notes directory. On Docker Desktop,
other containers can reach the bridge's TCP listener. On Kiri the
[GPU request](../../examples/08-rag/compose.gpu.yaml) gives both
services access to the external socket. Use trusted workloads and
review [the security model](../security.md) before sharing the machine.

Retrieval always returns one passage. There is no relevance threshold,
document splitting, persistent index or protection against instructions
inside a note. Read the source before relying on an answer.
