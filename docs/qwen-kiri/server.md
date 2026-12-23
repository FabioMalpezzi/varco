# MLX server changes on Kiri 0.3.4

The server spent less time finding and parsing programs. Generation
times moved by less than 0.3% in either direction across the four
rows. These runs give no evidence of a generation speedup.

## Time to finish the whole group

The [engine workload](../../mlx/bench/workload.py) ran on 23 December
2026 on an M4 Max with 128 GiB, macOS 27.2.1, power mode 2, MLX 0.32.4
and MLX-LM 0.32.2. The model was Qwen3.5-0.8B-Base at
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. All thermal samples
between processes and at the end were nominal. The GPU served one
process at a time. The prefill step was 2,048 tokens. Loading and
tokenization were outside the timer. No HTTP server was involved.

Each row gives milliseconds for a whole group. The two equal-length prompts
each had 128 input and 64 output tokens. The four unequal prompts had
32, 64, 128 and 256 input tokens and 16 output tokens each.

| Prompts | Mode | Native Mac | Previous | Revised | Change from previous |
|---|---|---:|---:|---:|---:|
| Two equal | Serial | 599.05 | 596.29 | 595.50 | −0.13% |
| Two equal | Batch | 331.28 | 330.94 | 331.63 | +0.21% |
| Four unequal | Serial | 371.85 | 361.22 | 361.57 | +0.10% |
| Four unequal | Batch | 187.96 | 185.42 | 185.50 | +0.04% |

Each block ran Mac, previous, revised, Mac or Mac, revised, previous,
Mac. Each process alternated serial and batch order. After one warm-up
per mode, the table takes the median of five trials per process and then
the median across processes for each column. The [process medians](server.csv)
include the order of the two Kiri builds in each block.

The first two blocks per workload showed longer times for the revised
server in seven of eight comparisons across modes. Serial and batch
share a process. The equal-length workload has only those two blocks.
Six further blocks brought the unequal workload to eight, four in each
order. Across those eight paired comparisons the median change in serial
time was +0.84 ms (range −2.87 to +2.57 ms). In batch it was +0.02 ms
(range −1.09 to +0.44 ms), with four increases and four decreases.
These paired differences use a different aggregation from the table.
The results cannot establish statistical equivalence.

Within each mode every generated token ID digest matched across trials,
both servers and the Mac, including warm-up. Serial and batch generation
differed on the second equal-length prompt and the first two unequal
prompts on all three systems. The two modes should be compared separately.

## Where the server spent time

A separate instrumented pilot used the two equal lengths, a warm-up and
two timed trials per mode. Each version ran in Mac, Kiri, Kiri, Mac
order. The previous server in this pilot included the new counters.
Each Kiri process recorded 1,979 program hits and 417 misses, with no
capacity clears. The keys on hits totalled 67,921,962 bytes per process.
The server now compares node bytes in place and owns a copy on insertion.
It still builds the header and checks equality after hashing.

| Total per Kiri process, including warm-up | Previous, ms | Revised, ms |
|---|---:|---:|
| Key handling | 22.097 and 22.003 | 18.659 and 16.373 |
| Parsing, including primitive imports | 139.806 and 139.491 | 129.594 and 127.825 |

These are logged intervals from [the timing parser](../../mlx/bench/timing.py).
They overlap with other work and cannot predict elapsed time.

## Code measured

The working tree was based on `121d438`. The client image was unchanged.
SHA-256 identifies the server source for each build and the workload.

| File | SHA-256 |
|---|---|
| Previous server | `362edb7c8918acfaa4ba67e43a3db540197f6ed463f1b8e12234402d47a5fbdb` |
| Previous server with counters | `dc2bd3af4d0dfd60cfcebd9bd0eb4b5ab9db3dfca13e339c0ef4ae514cc289d6` |
| Revised server | `b8b48819a9fd2026e73f37daa145a7a1b9a22ea3df2c42f0371a40c679cd090a` |
| Engine workload | `cf1c1ec29a54f2ddaae37093d21c3e83b938f7f6b671131886e30d28df759a86` |
