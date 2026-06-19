[pipeline] Pre-processed 100000 records — 9099 no-send, 90901 ready to send. No LLM calls made.
This is the same command with the same flag issues as before. The numbers are nearly identical:

| | Previous run | This run |
|---|---|---|
| Wall time | 17.663s | 17.082s |
| User | 20.86s | 20.24s |
| System | 5.97s | 5.81s |
| CPU% | 151% | 152% |

The ~0.5s difference is just normal variance — CPU scheduling, disk cache, background processes on your Mac.

**What this tells you:** the results are consistent and reproducible. 100k records in ~17 seconds every time. That's a good sign for a production pipeline.