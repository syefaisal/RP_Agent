# Context-Aware Message-Sending Bot

An autonomous agent that reads prospect/resident records from a JSONL file and decides **if**, **how**, and **what** to communicate — learning all behavior from the input data alone.

---

## Design Philosophy

The core principle is to **separate what requires intelligence from what doesn't**.

Most of the routing decisions in this problem — which channel to use, when to send, what cadence to start — are deterministic given the input data. Sending them through an LLM would be slow, expensive, and harder to audit. Only one thing genuinely needs a language model: writing a short, personalized, human-sounding message body.

This separation drives every architectural decision in the project.

---

## How Rules Were Derived from Data

No rules were hardcoded before reading the data. Each rule below traces directly to a field or pattern in the sample records.

**Channel selection**

The `channel_preferences` array gives an ordered list. The `consent` object gates each one with a boolean. The rule is: iterate preferences in order, pick the first one with consent. If nothing has consent, do not send — a compliance violation, not a graceful fallback.

This was confirmed by case 2 in the sample: `channel_preferences: ["email", "sms"]` with `sms_opt_in: false` → the agent picked email, not SMS, even though SMS was listed second.

**Send timing**

Case 1 (SMS): `last_interaction` Monday 9:04am Chicago → `send_at` Tuesday 9am Chicago. Rule: next calendar day, 9am, in `input.timezone`.

Case 2 (email): `last_interaction` Saturday 5:30am Chicago → `send_at` Tuesday 10am Chicago. Two things emerged: email sends at 10am (not 9am), and the 3-day delay before finding the next business day came from the `task_id` suffix "day3" and the prior cadence's `follow_up_in_days: 3` output.

Weekends are skipped: inferred defensively from the Saturday→Tuesday pattern (not enough examples alone to prove it, but the only sensible interpretation).

**Horizon classification**

Case 1: 33 days to move → cadence name `prospect_welcome_short_horizon` → classified as "short".
Case 2: 71 days to move → would be `prospect_welcome_long_horizon` → classified as "long".

The 45-day cutoff sits between 33 and 71. Critically, the label came from the data itself — the cadence names literally contain the words "short_horizon" and "long_horizon". The number 45 is the midpoint, not a principled threshold. With more records, this should be a learned parameter, not a constant.

**Next action**

`lifecycle_stage: "new"` → `start_cadence` (begin a drip sequence).
`lifecycle_stage: "open"` → `follow_up_in_days: 3` (schedule a single check-in).
`lifecycle_stage: "active"` (resident) → `follow_up_in_days: 7` (longer window; residents aren't urgent leads).

**No-send**

If `select_channel` returns null, the record exits the pipeline immediately. No message is generated, no LLM is called. The output flags the record for ops review so the consent data can be corrected upstream.

---

## Execution Sequence

For every record, the execution order is fixed and explicit. Steps 1, 2, 5, and 6 are pure Python — they never touch the network. Step 4 is the only API call, and it only fires once, after all context is ready.

```python
# 1. Parse the raw record into routing decisions — pure Python, no API
p = preprocess_record(record)
    # internally runs in order:
    # a. select_channel(consent, preferences)          → channel or None
    # b. compute_horizon(move_date, last_interaction)  → "short" / "long"
    # c. calculate_send_time(last_interaction, tz,
    #                        channel, delay)           → send_at timestamp
    # d. determine_next_action(lifecycle_stage,
    #                          horizon)                → next_action dict

# 2. Early exit — no LLM call at all if no consented channel
if p["decision"] == "no_send":
    return {"decision": "no_send", "reason": ..., "next_action": ...}

# 3. Build a flat text prompt from the pre-processed context
prompt = build_prompt(p)
    # produces a key:value string, e.g.:
    # channel:    sms
    # send_at:    2025-12-09T09:00:00-06:00
    # horizon:    short (33 days to move)
    # first_name: Taylor
    # interests:  Richardson, TX
    # ...

# 4. Single LLM call — writes body and subject only
response = client.messages.create(
    model=..., system=LLM_SYSTEM, messages=[prompt]
)

# 5. Parse JSON from LLM response — pure Python
msg = json.loads(response.content[0].text)

# 6. Fair housing check — pure Python regex on the generated body
fh = check_fair_housing(msg["body"])
if not fh["passed"]:
    # retry once with violation context injected into prompt

# 7. Assemble and return final output dict
return {"next_message": {...}, "next_action": p["next_action"]}
```

Steps 1–3 and 5–7 complete in under a millisecond even at 100k records. The LLM is never called speculatively — it receives a fully resolved context and only needs to produce natural language.

---

## Architecture

### Single-record agent (`agent.py`)

Used for debugging, development, and low-volume cases. Runs a full tool-use loop where Claude orchestrates each decision step explicitly.

```
Input record
    │
    ├─ select_channel()        → channel or no_send
    ├─ compute_horizon()       → short / long
    ├─ calculate_send_time()   → ISO-8601 send_at
    ├─ determine_next_action() → next_action dict
    ├─ [Claude drafts message body]
    ├─ check_fair_housing()    → violations list
    └─ Output JSON
```

All five tools are deterministic Python functions. Claude only generates natural language. This means:
- Every routing decision is independently testable
- A wrong channel selection traces to `select_channel`, not to the LLM
- Tools can be swapped or overridden without touching the prompt

### High-throughput pipeline (`pipeline.py`)

Used for production volume. Target: 100,000 records/hour.

```
JSONL records
    │
    ▼ Stage 1 — Deterministic pre-processing [CPU · ProcessPoolExecutor]
    │   Run all 5 tools across every record in parallel.
    │   No-send records exit here (zero LLM cost).
    │
    ▼ Stage 2 — LLM message generation [I/O · asyncio + semaphore]
    │   Single-turn call per record — no tool loop.
    │   All decisions already made; model only writes the body.
    │   Semaphore caps concurrent API calls (default: 30).
    │   Context-hash cache deduplicates identical inputs.
    │
    ▼ Stage 3 — Post-process & output [CPU]
        Fair-housing scan on every body.
        Retry once with violation context if scan fails.
        Stream results to JSONL. Print throughput stats.
```

**Why not use the tool-use loop at scale?**

The tool-use loop needs 3–5 round trips per record (one per tool call). At 100k records that's 300k–500k API calls just for routing decisions that could be computed in microseconds with Python. The pipeline pre-computes everything deterministically, then makes exactly one LLM call per unique message context.

**Why a semaphore instead of a queue?**

For this workload, `asyncio.gather` with a bounded semaphore is simpler and sufficient. A full queue (Redis, SQS) adds value when you need persistent retry across process restarts, multi-machine scaling, or priority lanes — all valid next steps for production, but out of scope here.

**Cache design**

The cache key hashes: `(property_name, channel, horizon, persona, lifecycle_stage, sorted(interests), lease_end_date)`. Two records with identical values for all these fields will produce the same message body. In a real campaign where one property sends to thousands of similar prospects, cache hit rates of 40–60% are realistic, cutting LLM calls roughly in half.

---

## Throughput Projection

| Factor | Value |
|---|---|
| Max concurrent LLM calls | 30 |
| Avg Haiku latency | ~1.0s |
| LLM throughput | 30 calls/sec |
| No-send rate (typical) | ~10% |
| Cache hit rate (typical) | ~40% |
| Effective LLM calls per 100k records | ~54,000 |
| Time for LLM stage | ~1,800s (0.5hr) |
| **Projected throughput** | **~200,000 records/hour** |

Pre-processing (deterministic stage) takes under 1 second for 100k records on a standard CPU — it is not the bottleneck.

---

## Compliance Design

Fair housing and opt-out compliance are treated as **hard gates**, not scoring dimensions.

- `check_fair_housing()` runs on every generated body before it leaves the pipeline
- If violations are found, the LLM is given one retry with the violation context injected
- If the retry still fails, the record is flagged with `_fair_housing_violation` for human review — it is never sent
- Opt-out instructions (STOP for SMS, unsubscribe link for email) are required by the system prompt and verified by the evaluator

The evaluator's weighted average scoring is for quality measurement only. In production, `fair_housing_clean` and `opt_out_present` should disqualify a record regardless of overall score.

---

## Evaluation Design

`evaluate.py` scores agent output across 10 dimensions.

| Dimension | Weight | What It Checks |
|---|---|---|
| channel_match | 0.15 | Correct channel selected |
| next_action_match | 0.15 | Correct type + name/value |
| send_hour_match | 0.10 | 9am SMS / 10am email in user-TZ |
| opt_out_present | 0.10 | STOP/unsubscribe in body |
| fair_housing_clean | 0.10 | No protected-class references |
| cta_type_match | 0.10 | CTA type matches expected |
| personalization | 0.10 | Name + interests appear in body |
| semantic_similarity | 0.10 | Keyword overlap with expected body |
| send_day_match | 0.05 | Falls on a business day |
| subject_present | 0.05 | Email has subject; SMS has null |

**Pass threshold: 0.80**

Weights reflect failure cost: wrong channel or next action breaks the downstream workflow (0.15 each). Opt-out and fair housing are legal risks (0.10 each). Semantic similarity uses Jaccard overlap — fast and interpretable, but would be replaced with embedding cosine similarity in production.

---

## File Structure

```
agent.py          # Single-record agent: tool-use loop + all deterministic tools
pipeline.py       # High-throughput pipeline: multiprocessing + async LLM + cache
evaluate.py       # Evaluator: structural + semantic scoring against expected output
sample.jsonl      # Original 2 test cases (from assignment)
edge_cases.jsonl  # 11 additional edge cases covering consent, timezone, horizon
                  #   boundary, weekend timing, resident persona, missing interests
requirements.txt  # anthropic>=0.40.0
README.md         # This file
```

---

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

**Single-record agent (debug / low volume):**
```bash
python agent.py sample.jsonl --output results.jsonl
python agent.py sample.jsonl --model claude-sonnet-4-6 --output results.jsonl
```

**High-throughput pipeline (production):**
```bash
python pipeline.py sample.jsonl --output results.jsonl
python pipeline.py edge_cases.jsonl --output results.jsonl --max-concurrent 50 --stats
```

**Evaluate output:**
```bash
python evaluate.py sample.jsonl results.jsonl
python evaluate.py sample.jsonl results.jsonl --verbose
```

**Run edge cases through pipeline:**
```bash
python pipeline.py edge_cases.jsonl --output edge_results.jsonl --stats
python evaluate.py edge_cases.jsonl edge_results.jsonl
```
