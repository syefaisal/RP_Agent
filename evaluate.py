#!/usr/bin/env python3
from __future__ import annotations
"""
Semantic + Structural Evaluator
---------------------------------
Compares agent output to expected output from the original JSONL records.

Scoring:
  - channel_match        (structural, binary)
  - send_hour_match      (structural, binary — correct hour in correct tz)
  - send_day_match       (structural, binary — correct business day)
  - subject_present      (structural — email must have subject, SMS must not)
  - opt_out_present      (structural — body must contain opt-out instruction)
  - cta_type_match       (structural — cta.type matches expected)
  - next_action_match    (structural — type + name/value matches expected)
  - fair_housing_clean   (structural — no violations in output body)
  - personalization      (semantic — name + interest mentioned in body)
  - semantic_similarity  (semantic — keyword overlap between output and expected body)

Weights sum to 1.0. Score ≥ 0.8 = PASS.

Usage:
    python evaluate.py sample.jsonl results.jsonl
    python evaluate.py sample.jsonl results.jsonl --verbose
"""

import json
import re
import sys
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_keywords(text: str) -> set[str]:
    """Lowercase alpha tokens of length ≥ 4."""
    return {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", text)}


def keyword_overlap(a: str, b: str) -> float:
    """Jaccard similarity of keyword sets."""
    ka, kb = extract_keywords(a), extract_keywords(b)
    if not ka or not kb:
        return 0.0
    return len(ka & kb) / len(ka | kb)


def contains_opt_out(body: str, channel: str) -> bool:
    if channel == "sms":
        return bool(re.search(r"\bSTOP\b", body))
    else:
        return bool(re.search(r"(opt.out|unsubscribe|STOP)", body, re.IGNORECASE))


FAIR_HOUSING_PATTERNS = [
    r"\b(school district|good school|school quality)\b",
    r"\b(safe neighborhood|crime rate|low crime|high crime)\b",
    r"\b(ethnic|racial|religion|religious|family status|familial status|"
    r"national origin|disability|handicap)\b",
]


def is_fair_housing_clean(body: str) -> bool:
    for p in FAIR_HOUSING_PATTERNS:
        if re.search(p, body, re.IGNORECASE):
            return False
    return True


def parse_send_time(send_at: str) -> datetime | None:
    try:
        return datetime.fromisoformat(send_at)
    except Exception:
        return None


def localized_hour(send_at: str, tz_name: str) -> int | None:
    dt = parse_send_time(send_at)
    if dt is None:
        return None
    tz = ZoneInfo(tz_name)
    return dt.astimezone(tz).hour


def localized_weekday(send_at: str, tz_name: str) -> int | None:
    """0=Mon … 4=Fri, 5=Sat, 6=Sun"""
    dt = parse_send_time(send_at)
    if dt is None:
        return None
    tz = ZoneInfo(tz_name)
    return dt.astimezone(tz).weekday()


# ─────────────────────────────────────────────────────────────
# PER-RECORD EVALUATION
# ─────────────────────────────────────────────────────────────

WEIGHTS = {
    "channel_match":       0.15,
    "send_hour_match":     0.10,
    "send_day_match":      0.05,
    "subject_present":     0.05,
    "opt_out_present":     0.10,
    "cta_type_match":      0.10,
    "next_action_match":   0.15,
    "fair_housing_clean":  0.10,
    "personalization":     0.10,
    "semantic_similarity": 0.10,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

PASS_THRESHOLD = 0.80


def evaluate_record(record: dict, output: dict, verbose: bool = False) -> dict:
    """
    Compare agent output against the expected section of a record.
    Returns a dict with per-dimension scores and a total score.
    """
    expected = record.get("expected", {})
    exp_msg  = expected.get("next_message", {})
    exp_act  = expected.get("next_action", {})
    tz_name  = record.get("input", {}).get("timezone", "UTC")
    profile  = record.get("input", {}).get("profile", {})

    # Shorthand
    out_msg = output.get("next_message", {})
    out_act = output.get("next_action", {})
    out_body    = out_msg.get("body", "") or ""
    out_channel = out_msg.get("channel", "")
    out_send_at = out_msg.get("send_at", "")

    scores: dict[str, float] = {}
    notes:  dict[str, str]   = {}

    # 1. Channel
    exp_channel = exp_msg.get("channel", "")
    scores["channel_match"] = float(out_channel == exp_channel)
    notes["channel_match"] = f"got={out_channel!r} exp={exp_channel!r}"

    # 2. Send hour
    exp_hour = localized_hour(exp_msg.get("send_at", ""), tz_name)
    out_hour = localized_hour(out_send_at, tz_name)
    scores["send_hour_match"] = float(out_hour is not None and out_hour == exp_hour)
    notes["send_hour_match"] = f"got={out_hour} exp={exp_hour}"

    # 3. Send day is a business day (Mon–Fri)
    out_wd = localized_weekday(out_send_at, tz_name)
    scores["send_day_match"] = float(out_wd is not None and out_wd < 5)
    notes["send_day_match"] = f"weekday={out_wd} (0=Mon)"

    # 4. Subject presence
    if exp_channel == "email":
        scores["subject_present"] = float(bool(out_msg.get("subject")))
        notes["subject_present"] = f"subject={out_msg.get('subject')!r}"
    else:
        scores["subject_present"] = float(out_msg.get("subject") is None)
        notes["subject_present"] = f"subject={out_msg.get('subject')!r} (should be null)"

    # 5. Opt-out instructions
    scores["opt_out_present"] = float(contains_opt_out(out_body, out_channel))
    notes["opt_out_present"] = f"body contains opt-out: {scores['opt_out_present']}"

    # 6. CTA type
    exp_cta_type = exp_msg.get("cta", {}).get("type", "")
    out_cta_type = out_msg.get("cta", {}).get("type", "")
    scores["cta_type_match"] = float(out_cta_type == exp_cta_type)
    notes["cta_type_match"] = f"got={out_cta_type!r} exp={exp_cta_type!r}"

    # 7. Next action
    exp_act_type = exp_act.get("type", "")
    out_act_type = out_act.get("type", "")
    if exp_act_type == "start_cadence":
        match = (out_act_type == "start_cadence" and
                 out_act.get("name") == exp_act.get("name"))
    elif exp_act_type == "follow_up_in_days":
        match = (out_act_type == "follow_up_in_days" and
                 out_act.get("value") == exp_act.get("value"))
    else:
        match = out_act_type == exp_act_type
    scores["next_action_match"] = float(match)
    notes["next_action_match"] = (
        f"got={out_act_type}({out_act.get('name') or out_act.get('value')}) "
        f"exp={exp_act_type}({exp_act.get('name') or exp_act.get('value')})"
    )

    # 8. Fair housing
    scores["fair_housing_clean"] = float(is_fair_housing_clean(out_body))
    notes["fair_housing_clean"] = "clean" if scores["fair_housing_clean"] else "VIOLATION"

    # 9. Personalization — name + at least one interest mentioned
    first_name = profile.get("first_name", "")
    interests = (
        profile.get("amenity_interest", []) +
        ([profile.get("city_interest")] if profile.get("city_interest") else [])
    )
    name_ok    = first_name.lower() in out_body.lower() if first_name else True
    interest_ok = any(
        str(i).lower() in out_body.lower() for i in interests
    ) if interests else True
    # Partial credit: 0.5 for name, 0.5 for interest (both required for 1.0)
    scores["personalization"] = (float(name_ok) * 0.5) + (float(interest_ok) * 0.5)
    notes["personalization"] = f"name={name_ok} interest={interest_ok}"

    # 10. Semantic similarity (keyword Jaccard)
    exp_body = exp_msg.get("body", "") or ""
    sim = keyword_overlap(out_body, exp_body)
    # Partial credit: scale to 0–1
    scores["semantic_similarity"] = min(sim * 3, 1.0)   # 0.33 overlap → full credit
    notes["semantic_similarity"] = f"jaccard={sim:.3f} score={scores['semantic_similarity']:.3f}"

    # Weighted total
    total = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
    passed = total >= PASS_THRESHOLD

    result = {
        "task_id": record.get("task_id"),
        "total_score": round(total, 4),
        "passed": passed,
        "scores": {k: round(scores[k], 4) for k in WEIGHTS},
    }
    if verbose:
        result["notes"] = notes
        result["output_body"] = out_body
        result["expected_body"] = exp_body

    return result


# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────

def print_summary(evaluations: list[dict]) -> None:
    n = len(evaluations)
    passed = sum(1 for e in evaluations if e["passed"])
    avg = sum(e["total_score"] for e in evaluations) / n if n else 0

    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY  ({passed}/{n} passed, avg score {avg:.3f})")
    print("=" * 60)

    # Per-dimension averages
    if evaluations:
        dims = list(evaluations[0]["scores"].keys())
        print(f"\n{'Dimension':<25} {'Weight':>6}  {'Avg Score':>9}")
        print("-" * 45)
        for d in dims:
            avg_d = sum(e["scores"].get(d, 0) for e in evaluations) / n
            print(f"  {d:<23} {WEIGHTS[d]:>6.2f}  {avg_d:>9.3f}")
    print()

    for e in evaluations:
        status = "✓ PASS" if e["passed"] else "✗ FAIL"
        print(f"  {status}  {e['task_id']:<35} score={e['total_score']:.3f}")
    print()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate agent output against expected")
    parser.add_argument("source_jsonl", help="Original JSONL file (with 'expected' fields)")
    parser.add_argument("results_jsonl", help="Agent output JSONL (task_id + output)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Include body text in output")
    parser.add_argument("--output", help="Write evaluation results to this JSONL file")
    args = parser.parse_args()

    records = {r["task_id"]: r for r in load_jsonl(args.source_jsonl)}
    results = {r["task_id"]: r["output"] for r in load_jsonl(args.results_jsonl)}

    evaluations = []
    for task_id, record in records.items():
        output = results.get(task_id, {})
        if not output:
            print(f"[eval] WARNING: no result found for task_id={task_id!r}", file=sys.stderr)
            continue
        ev = evaluate_record(record, output, verbose=args.verbose)
        evaluations.append(ev)
        print(json.dumps(ev, ensure_ascii=False))

    print_summary(evaluations)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for ev in evaluations:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        print(f"[eval] Evaluation written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
