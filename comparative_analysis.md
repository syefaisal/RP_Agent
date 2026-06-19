The story across all three runs:

**10k → 100k:** Performance actually *improves* — 3,960 to 5,854 rec/sec. At 10k, multiprocessing startup overhead is proportionally expensive. At 100k, workers are fully utilized and CPU% jumps to 152% (multiple cores running hot). This is the sweet spot.

**100k → 1M:** Performance *degrades* — 5,854 down to 2,703 rec/sec. CPU% drops back to 77%. The 0.87× sys/user ratio is the tell: at 1M records, printing to stdout dominates. The output is the bottleneck, not the computation.

**What to test next:**

```bash
time python3 pipeline.py synthetic_1000000.jsonl \
  --preprocess-only \
  --output preprocessed_1M.jsonl \
  --stats
```

Redirecting to a file instead of stdout should restore the 100k-level throughput — expected sys/user ratio back to ~0.30× and wall time around 170s instead of 370s.