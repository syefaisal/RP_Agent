This run worked. Breaking it down:

**`2.525s total`** — real wall-clock time you waited. 10,000 records in 2.5 seconds.

**`6.89s user`** — total CPU work across all cores added up. This is higher than wall time, which means multiple cores ran in parallel.

**`329% cpu`** — your Mac used ~3.3 CPU cores simultaneously. The multiprocessing pool kicked in this time (unlike the earlier 69% run). More cores = more parallel preprocessing workers.

**`1.43s system`** — OS overhead: spawning worker processes, reading the file, writing output. Slightly high, which is the cost of multiprocessing on a smaller dataset — process startup isn't free.

**What this tells you:**

The math: `6.89s user ÷ 2.525s wall = 2.73 cores effective`. You have more cores available but the work completes fast enough that not all of them stay busy the whole time.

**Projected throughput:**
- 10,000 records in 2.5s = 4,000 records/second
- = **~14.4 million records/hour** for preprocessing alone

**Compared to your earlier runs:**

| Run | Records | Wall time | CPU% | Records/sec |
|---|---|---|---|---|
| First attempt (failed) | 0 | 0.021s | 63% | — |
| 10k (broken flags) | 10k | 0.502s | 69% | 19,920 |
| 10k (correct flags) | 10k | 2.525s | 329% | 3,960 |

The 0.5s run was faster because it hit an error before multiprocessing spawned — it never actually wrote 10k output records. The 2.525s run is the real number: it did the full work across multiple cores including writing `preprocessed_10000.jsonl` to disk.

**Bottom line for your interview:** preprocessing is not your bottleneck. 10k records in 2.5 seconds means 100k records takes ~25 seconds. The LLM stage at 30 concurrent calls will take 30–60 minutes for 100k records — that's where all the time goes.