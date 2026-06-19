[pipeline] Pre-processed 1000000 records — 90451 no-send, 909549 ready to send. No LLM calls made.

A lot going on here. Let me break it down:

**`6:09.85 total`** — 6 minutes 9 seconds wall time for 1 million records.

**`133.73s system`** — this is the most important number. OS time is nearly equal to user time (`153.97s`). At 100k records it was only `5.81s`. Something is generating massive I/O.

**`77% cpu`** — very low. Lower than 100k (152%) and 10k (329%). The CPU workers are mostly sitting idle waiting on I/O.

**The culprit: `--output` has no filename again**

Output went to stdout — meaning 1 million JSON lines were printed directly to your terminal. Rendering 1M lines in a terminal is extremely expensive. That's where the 133 seconds of system time went. The CPU wasn't the bottleneck at all — the terminal was.

**Throughput comparison**

| Records | Wall time | CPU% | System time | Records/sec |
|---|---|---|---|---|
| 10k | 2.525s | 329% | 1.43s | 3,960 |
| 100k | 17.082s | 152% | 5.81s | 5,854 |
| 1M | 369.85s | 77% | 133.73s | 2,703 |

1M is slower per record than 100k — that's the stdout I/O dragging everything down. Writing to a file is orders of magnitude faster than printing to a terminal.
