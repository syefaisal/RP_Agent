#!/usr/bin/env python3
from __future__ import annotations
"""
High-Throughput Messaging Pipeline
------------------------------------
Processes JSONL records at scale. Target: 100,000 records/hour (~28 rec/sec).

Three stages:

  Stage 1 — Deterministic pre-processing  [CPU · multiprocessing]
      Run all routing tools (channel, horizon, send time, next action) in
      parallel across records using a ProcessPoolExecutor.
      No-send records (no consented channel) exit here — zero LLM cost.

  Stage 2 — LLM message generation  [I/O · asyncio + semaphore]
      Single-turn LLM call per record. All decisions are already made;
      the model only writes the message body and subject.
      Semaphore caps concurrent API calls to avoid rate-limit errors.
      Context-hash cache deduplicates identical inputs (same property +
      channel + horizon + persona + interests → same body).

  Stage 3 — Post-process & output  [CPU]
      Fair-housing scan on every generated body.
      Retry once with violation context if scan fails.
      Stream results to JSONL as they complete.
      Print throughput stats on exit.

Usage:
    python pipeline.py sample.jsonl --output results.jsonl
    python pipeline.py sample.jsonl --output results.jsonl --max-concurrent 50
    python pipeline.py sample.jsonl --output results.jsonl --workers 8 --stats
"""

import asyncio
import hashlib
import json
import multiprocessing
import re
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import anthropic
from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_anthropic

# Load ANTHROPIC_API_KEY (and any LangSmith vars) from .env — explicit so this
# entrypoint doesn't depend on agent.py's import-time load_dotenv() side effect.
load_dotenv()

from agent import (
    preprocess_record,
    check_fair_housing,
    LLM_SYSTEM,
    build_prompt as _build_prompt,
)


def _cache_key(p: dict) -> str:
    """
    Hash the context fields that drive message content.
    Records sharing the same key will produce the same body — serve from cache.
    """
    key_parts = (
        p["property_name"],
        p["channel"],
        p["horizon"],
        p["persona"],
        p["lifecycle_stage"],
        tuple(sorted(p["interests"])),
        p.get("lease_end_date"),        # residents with different end dates differ
    )
    return hashlib.md5(
        json.dumps(key_parts, sort_keys=True).encode()
    ).hexdigest()


@traceable(name="generate_one", metadata={"stage": "llm"})
async def _generate_one(
    client: anthropic.AsyncAnthropic,
    p: dict,
    semaphore: asyncio.Semaphore,
    cache: dict,
    model: str,
    max_retries: int = 2,
) -> dict:
    """
    Generate message for a single pre-processed record.
    - Returns cached result immediately if context was seen before.
    - Retries once if fair-housing scan fails, injecting violation context.
    - Falls back to error dict if API call or JSON parse fails.
    """
    key = _cache_key(p)
    if key in cache:
        return {**cache[key], "_cache_hit": True}

    prompt = _build_prompt(p)

    async with semaphore:
        for attempt in range(max_retries):
            try:
                response = await client.messages.create(
                    model=model,
                    max_tokens=512,
                    system=LLM_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.content[0].text.strip()
                # Strip accidental markdown fences
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
                msg = json.loads(text)

                # Fair-housing gate
                fh = check_fair_housing(msg.get("body", ""))
                if not fh["passed"]:
                    if attempt < max_retries - 1:
                        # Retry with violation context injected
                        prompt = (
                            prompt
                            + f"\n\nPREVIOUS DRAFT FAILED fair-housing check: "
                            f"{fh['violations']}. Rewrite avoiding these issues."
                        )
                        continue
                    else:
                        msg["_fair_housing_violation"] = fh["violations"]

                cache[key] = msg
                return msg

            except (json.JSONDecodeError, KeyError) as e:
                if attempt == max_retries - 1:
                    return {"error": f"parse error: {e}", "body": None,
                            "subject": None, "cta": None}
            except anthropic.APIError as e:
                if attempt == max_retries - 1:
                    return {"error": f"api error: {e}", "body": None,
                            "subject": None, "cta": None}

    return {"error": "max retries exceeded", "body": None, "subject": None, "cta": None}


# ─────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────

async def _run_async(
    preprocessed: list[dict],
    max_concurrent: int,
    model: str,
) -> tuple[list[dict], dict, int]:
    """
    Async stage: generate messages for all sendable records concurrently.
    Returns (results, cache, cache_hit_count).
    """
    client    = wrap_anthropic(anthropic.AsyncAnthropic())
    semaphore = asyncio.Semaphore(max_concurrent)
    cache: dict = {}

    no_send = [p for p in preprocessed if p["decision"] == "no_send"]
    to_send = [p for p in preprocessed if p["decision"] == "send"]

    # Fire all LLM calls concurrently (bounded by semaphore)
    tasks = [
        _generate_one(client, p, semaphore, cache, model)
        for p in to_send
    ]
    messages = await asyncio.gather(*tasks, return_exceptions=True)

    results: list[dict] = []

    # No-send records
    for p in no_send:
        results.append({
            "task_id": p["task_id"],
            "output": {
                "decision":    "no_send",
                "reason":      p["reason"],
                "next_action": p["next_action"],
            },
        })

    # Sent records
    cache_hits = 0
    for p, msg in zip(to_send, messages):
        if isinstance(msg, Exception):
            msg = {"error": str(msg), "body": None, "subject": None, "cta": None}
        if msg.get("_cache_hit"):
            cache_hits += 1
        results.append({
            "task_id": p["task_id"],
            "output": {
                "next_message": {
                    "channel": p["channel"],
                    "send_at": p["send_at"],
                    "subject": msg.get("subject"),
                    "body":    msg.get("body"),
                    "cta":     msg.get("cta"),
                },
                "next_action":  p["next_action"],
                "_cache_hit":   msg.get("_cache_hit", False),
                **({"_error": msg["error"]} if msg.get("error") else {}),
                **({"_fair_housing_violation": msg["_fair_housing_violation"]}
                   if msg.get("_fair_housing_violation") else {}),
            },
        })

    return results, cache, cache_hits


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-throughput messaging pipeline (target: 100k records/hour)"
    )
    parser.add_argument("input",
                        help="Input JSONL file")
    parser.add_argument("--output", "-o",
                        help="Output JSONL file (default: stdout)")
    parser.add_argument("--workers", type=int,
                        default=multiprocessing.cpu_count(),
                        help="CPU workers for deterministic pre-processing "
                             f"(default: {multiprocessing.cpu_count()} = cpu count)")
    parser.add_argument("--max-concurrent", type=int, default=30,
                        help="Max concurrent LLM API calls (default: 30)")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001",
                        help="Model for message generation (default: haiku — fast + cheap)")
    parser.add_argument("--stats", action="store_true",
                        help="Print detailed throughput stats to stderr")
    parser.add_argument("--preprocess-only", action="store_true",
                        help="Run deterministic pre-processing only — no LLM calls")
    args = parser.parse_args()

    # ── Load ─────────────────────────────────────────────────
    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    n = len(records)
    print(f"[pipeline] Loaded {n} records", file=sys.stderr)

    # ── Preprocess-only mode (no LLM) ────────────────────────
    if args.preprocess_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            preprocessed = list(pool.map(preprocess_record, records))
        out_fh = open(args.output, "w", encoding="utf-8") if args.output else None
        for p in preprocessed:
            line = json.dumps(p, ensure_ascii=False)
            print(line)
            if out_fh:
                out_fh.write(line + "\n")
        if out_fh:
            out_fh.close()
        no_send = sum(1 for p in preprocessed if p["decision"] == "no_send")
        print(f"\n[pipeline] Pre-processed {n} records — "
              f"{no_send} no-send, {n - no_send} ready to send. No LLM calls made.",
              file=sys.stderr)
        return

    # ── Stage 1: Deterministic pre-processing (parallel CPU) ─
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        preprocessed = list(pool.map(preprocess_record, records))
    t1 = time.perf_counter()

    no_send_count = sum(1 for p in preprocessed if p["decision"] == "no_send")
    llm_needed    = n - no_send_count
    print(
        f"[pipeline] Pre-processed {n} records in {t1-t0:.2f}s  "
        f"({no_send_count} no-send skipped, {llm_needed} → LLM)",
        file=sys.stderr,
    )

    # ── Stage 2: Async LLM generation ────────────────────────
    results, _cache, cache_hits = asyncio.run(
        _run_async(preprocessed, args.max_concurrent, args.model)
    )
    t2 = time.perf_counter()

    # ── Stage 3: Output ───────────────────────────────────────
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None
    errors = 0
    fh_violations = 0
    for r in results:
        line = json.dumps(r, ensure_ascii=False)
        print(line)
        if out_fh:
            out_fh.write(line + "\n")
        if r["output"].get("_error"):
            errors += 1
        if r["output"].get("_fair_housing_violation"):
            fh_violations += 1
    if out_fh:
        out_fh.close()

    # ── Stats ─────────────────────────────────────────────────
    elapsed   = t2 - t0
    rph       = int(n / elapsed * 3600) if elapsed > 0 else 0
    llm_calls = llm_needed - cache_hits

    print(f"\n[pipeline] ── Throughput Stats ──────────────────────", file=sys.stderr)
    print(f"  Total records         : {n:>8,}", file=sys.stderr)
    print(f"  No-send (skipped LLM) : {no_send_count:>8,}", file=sys.stderr)
    print(f"  Cache hits            : {cache_hits:>8,}  "
          f"({cache_hits/n*100:.1f}% of total)", file=sys.stderr)
    print(f"  LLM calls made        : {llm_calls:>8,}", file=sys.stderr)
    print(f"  Errors                : {errors:>8,}", file=sys.stderr)
    print(f"  Fair-housing flags    : {fh_violations:>8,}", file=sys.stderr)
    print(f"  Wall time             : {elapsed:>7.2f}s", file=sys.stderr)
    print(f"  Projected throughput  : {rph:>8,} records/hour", file=sys.stderr)
    if args.output:
        print(f"  Output written to     : {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
