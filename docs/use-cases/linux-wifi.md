# Experimental MLX over local Wi-Fi

A Linux program can keep control of an algorithm while a Mac on the
same network executes supported MLX operations. This is useful to explore
when the program needs to work with intermediate tensors and the Linux
machine has limited memory or no suitable GPU.

**Both the feature and the tests are experimental.** In the
[Qwen4 trial](../qwen4-mlx-lm/wifi.md), the Linux client ran inside a
3 GiB container. The 55.77 GiB weight files stayed on the Mac and
exceeded the Linux machine's 32 GiB of physical RAM. The trial used one
pair of machines and does not establish a minimum Linux configuration.

## When Linux needs to control the computation

If an application only needs generated text or embedding vectors, a
[model server](openai-server.md) is usually simpler. Consider Varco when
the application needs to change the computation itself. Linux code can
build a graph of tensor operations, submit it to the Mac and use the
result to decide what to do next.

The three cases below are proposals. Each includes the closest test
completed so far and the question that test leaves open.

### 1. Scientific computing and simulation

**A Monte Carlo simulation is a good first experiment.** Consider a Linux
program estimating how uncertainty in sensor readings affects a physical
model. It chooses the distributions, varies the model equations and sets
a stopping rule. It could ask the Mac to evaluate many samples in parallel
and reduce them to a mean and variance. Linux could then decide whether
to run another batch by reading just those summary values.

The point to test is how much work the GPU can do between round trips.
Reading a result after every sample would expose the application to every
network delay. A useful comparison would vary batch size and record
samples per second, bytes transferred and agreement with a native reference
using the same inputs.

**Evidence so far.** In the [remote Qwen4 test](../qwen4-mlx-lm/wifi.md),
the Linux application used a custom Metal kernel on the Mac and averaged
43.39 generated tokens/s over five timed trials. The median round trip
was 3.36 ms and the longest was 1,323 ms in that series. This demonstrates
remote kernel execution and illustrates the latency risk. Scientific
simulation throughput and numerical accuracy remain untested.

### 2. Document analysis beyond retrieval

A Linux archive service could combine embeddings with its own scoring
rules, update cluster centres and flag unusual documents for review.
The service would control the index and decide when to recompute scores.
A useful GPU experiment would keep blocks of vectors on the Mac and
return only the highest-scoring document IDs to Linux.

**Evidence so far.** The [two-container test](#document-search-with-two-smaller-models)
used BGE-M3 on the Mac GPU, ranked three notes with NumPy on Linux and
called Qwen for the answer. All six Wi-Fi questions in the paired test
returned the expected answer and source. GPU ranking, clustering and
large collections remain untested.

### 3. Fine-tuning with a custom training loop

A Linux training job could select batches, define a loss, choose which
weights to update and decide when to save a checkpoint. A useful trial
would compare losses and parameter updates with a native run, then
measure the cost of synchronizing gradients and saving checkpoints.

**Evidence so far.** The [PyTorch training tests](pytorch-training.md)
ran containers on the Mac with Docker Desktop and Kiri. In a separate
Docker Desktop test, training resumed from a checkpoint in both directions
between the container and native Mac with the same first loss. The
two-machine trials covered MLX inference only. Remote fine-tuning and
remote PyTorch training remain unverified.

## Document search with two smaller models

On 23 December 2026, two Docker containers on an x86-64 Linux host
running Omarchy ran the [document search example](rag.md). Neither
container required access to a Linux GPU. BGE-M3 embedded the notes and
the question. The application ranked the passages on Linux and sent
the selected text to the Qwen3.5-0.8B-Base service on that host. Both
containers sent MLX graphs to Varco on an Apple M4 Max with 128 GiB.

The Mac opened an SSH connection over local Wi-Fi and forwarded a private
Unix socket to Linux. Inference stayed on the LAN. For this smaller example,
both hosts had matching model files on disk. The Mac read its own copy
of the weights. The Linux host still needed storage, CPU and memory for
the containers and client work. Use only trusted workloads and review the [security model](../security.md).

## Test computers and wireless links

Both computers used Wi-Fi on the same local IPv4 subnet. Each had a
1,500-byte interface MTU. Inference used SSH over the LAN, with no
Tailscale tunnel or Ethernet hop at either endpoint.

| Configuration | Mac GPU server | Linux application host |
|---|---|---|
| Computer | Apple MacBook Pro (Mac16,6) | GEEKOM A5 mini PC |
| CPU | Apple M4 Max, 12 performance and 4 efficiency cores | AMD Ryzen 7 5800H, 8 cores and 16 threads |
| Memory | 128 GiB unified | 32 GiB (2 × 16 GiB) |
| Graphics | Apple M4 Max, 40 GPU cores | Integrated AMD Radeon Vega, unused by the containers |
| OS | macOS 27.2.1 | Omarchy 4.6.1-1, Linux 7.3.6-17-omarchy |
| Docker | Desktop 4.102.0, Engine 29.10.1, Linux ARM64 | Engine 29.10.1, Linux x86-64 |
| Wireless adapter | Built-in Wi-Fi, 802.11ax | Realtek RTL8852BE, 802.11ax |
| Band and channel | 6 GHz, channel 37, 160 MHz wide | 5 GHz, channel 40, 80 MHz wide |
| Security | WPA3 Personal | WPA2 Personal |
| Received signal | −53 dBm (noise −88 dBm) | −54 dBm |
| Reported transmit link rate | 1,729 Mbit/s | 576.4 Mbit/s |

The Linux adapter reported a receive link rate of 864.8 Mbit/s and
Wi-Fi power saving was off. The local Docker Desktop comparison ran
on the same Mac, with the bridge listening on loopback.

## Network performance

The radio readings above and the network tests below were collected
separately **after the document search tests**, on 23 December 2026.
The [Qwen4 measurements](../qwen4-mlx-lm/wifi.md) include network
samples recorded during inference. Link rates vary
with radio conditions and do not measure application throughput.

| SSH payload direction | Median | Three transfers in order |
|---|---:|---|
| Linux to Mac, the direction of MLX graphs | 251.3 Mbit/s | 251.3, 188.5, 304.3 Mbit/s |
| Mac to Linux, the direction of replies | 206.3 Mbit/s | 114.7, 206.3, 235.2 Mbit/s |

A Python 3.14 probe transferred 32 MiB at a time in 64 KiB blocks over
one established OpenSSH session with compression disabled. Each receiver
checked the bytes. Transfers ran sequentially, with Linux sending first,
then the Mac twice, Linux twice and the Mac once. The measurement includes
SSH and host processing. It excludes connection setup, Docker, the MLX
bridge and Zstandard. A separate direct TCP connection attempt timed out,
so there is no raw TCP throughput result.

Two Linux-to-Mac ping series used 60 IPv4 ICMP requests each, with
56-byte payloads at 250 ms intervals. The first series overlapped the
TCP connection attempt. The second ran after the SSH transfers finished.

| Round-trip time | Median | Mean | Maximum | Packet loss |
|---|---:|---:|---:|---:|
| First series | 3.20 ms | 27.92 ms | 474.58 ms | 0/60 |
| Second series | 3.34 ms | 17.48 ms | 519.61 ms | 0/60 |

Most replies arrived within a few milliseconds, with occasional delays
of nearly half a second or more. These later observations cannot tell
us which inference requests, if any, experienced similar delays.

## Apple CPU check and GPU benchmarks

The two containers on Omarchy used BGE-M3 and Qwen3.5-0.8B-Base for
both paths. Only the GPU runs measured speed. The separate
Qwen4-35B-A3B-8bit study covers [local execution](../qwen4-mlx-lm/README.md)
and [Docker on Omarchy](../qwen4-mlx-lm/wifi.md).

| Mac execution device | Test from Linux | Result |
|---|---|---|
| M4 Max CPU, private prototype | Three document questions, fresh services for each | 3/3 answers and sources correct, no timing |
| M4 Max GPU, standard MLX server | Six document questions in the paired Wi-Fi comparison | 6/6 answers and sources correct, median 3.63 s |

The CPU run returned Room B-17 from `meetings.txt`, Juniper from
`telescope.txt` and October 18 from `contest.txt`. The prototype checked
each primitive's execution stream. For the meeting question, the Mac
logged four BGE graphs and 63 Qwen graphs. This CPU build used MLX
0.32.4 and is outside the Varco 2.0 distribution. Its SHA-256 was
`e46b231c8a215a7060679aa8df2b08241bce67744c3bf862c894d36a1ff60a29`.
The two paths used different service lifetimes. No CPU-to-GPU speed
comparison follows from these checks.

## What happened on the slower path

In a mirrored comparison, Docker Desktop on the Mac delivered a median
184.4 output tokens/s. Docker on Omarchy delivered 47.4 tokens/s over
Wi-Fi. The median time for the document search application rose from
1.82 s to 3.63 s. All six answers and sources per configuration matched
the expected facts. The application remained usable for these short
questions despite the slowdown.

The clients differed in CPU architecture, virtualization and transport.
The Wi-Fi link was neither throttled nor tested at a specified bandwidth.
These results do not establish how slow a LAN can be before requests
time out.

## Experimental compression test

A separate experiment used the same Linux client and Mac GPU for both
paths. The [optional relay](../../mlx/bench/README.md#experimental-wi-fi-transport)
compresses the stream from Linux to the Mac with Zstandard level 1.
Replies travel unchanged. The normal Docker Desktop and Kiri paths
were unchanged.

| Confirmation series | SSH | SSH with Zstandard |
|---|---:|---:|
| Median output tokens/s | 46.9 | 74.7 |
| Output tokens/s across all timed requests | 46.7 | 64.1 |
| Median time for 128 output tokens | 2.73 s | 1.72 s |
| Median document search time | 3.68 s | 3.45 s |

The confirmation series ran compressed, plain, plain, compressed.
Each run started fresh services, asked three document questions and
sent four sequential requests to MLX-LM at temperature zero. The first
completion warmed up the service. Each path contributed six timed
completions with 26 prompt tokens and 128 output tokens each. Timing
included prompt processing and reading the complete HTTP response.
Document search included imports, loading BGE-M3, retrieval and generation,
excluding container and service startup.

Generated text matched by prompt across both paths. The compressed
connections reset during teardown after the application returned its
answers. The relay reported incomplete frames. Successful requests do
not demonstrate reliable shutdown or recovery from network interruptions.

The measurements used the Varco 2.0 working tree based on 121d438 with
local changes, MLX 0.32.4, MLX-LM 0.32.2 and mlx-embeddings 0.1.0.
The confirmation relay had SHA-256
`0e0cd9963796cbef4ac40276bdfabc803bcb0b68e720c6e0ba465f2f77f6964d`.
The two-host launchers were specific to this installation. The standard
example runs locally. No remote PyTorch configuration was tested.

## What the final tests will require

These results are preliminary. Before the final benchmark, we need to
optimize the software further and repeat the tests over a faster, more
stable link between the Linux host and the Mac.

On the software side, the priorities are to reduce waits between MLX
graphs and resolve the connection resets during shutdown. For the network,
use a wired Ethernet baseline where possible and repeat the Wi-Fi test
with the same workload. Record round-trip latency, its variation, packet
loss and throughput in both directions during the test session. Run bulk
transfer probes separately from inference to avoid competing for bandwidth.

Compare the current and optimized software on each network with the same
hardware, models, prompts and run order. This will help separate software
gains from the effect of a better connection.
