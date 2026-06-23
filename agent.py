#!/usr/bin/env python3
"""
Context-Aware Message-Sending Bot
----------------------------------
Reads a JSONL file where each line is a messaging task record.
For each record the agent decides:
  1. Whether to communicate         — pure Python (consent check)
  2. Which channel                  — pure Python (preference + consent)
  3. When to send                   — pure Python (timezone + business-day logic)
  4. What next action to take       — pure Python (lifecycle + horizon)
  5. What to say                    — single LLM call (message body only)
  6. Compliance validation          — pure Python (fair-housing regex)

No tool-use loop. All routing decisions are deterministic Python functions.
The LLM is called exactly once per record, only after all context is ready,
and only to generate the natural-language message body.

Usage:
    python agent.py sample.jsonl
    python agent.py sample.jsonl --output results.jsonl
    python agent.py edge_cases.jsonl --model claude-haiku-4-5-20251001
"""

import json
import sys
import re
import argparse
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo

import anthropic
from dotenv import load_dotenv
from langsmith import traceable
from langsmith.wrappers import wrap_anthropic

# Load ANTHROPIC_API_KEY (and any LangSmith vars) from .env if present.
load_dotenv()

# ─────────────────────────────────────────────────────────────
# DETERMINISTIC TOOL FUNCTIONS
# ─────────────────────────────────────────────────────────────

def select_channel(consent: dict, preferences: list) -> dict:
    """Pick highest-preference channel that has user consent."""
    mapping = {
        "sms":   "sms_opt_in",
        "email": "email_opt_in",
        "voice": "voice_opt_in",
    }
    for ch in preferences:
        key = mapping.get(ch)
        if key and consent.get(key, False):
            return {
                "channel": ch,
                "reason": f"'{ch}' is the highest-preference consented channel",
            }
    return {
        "channel": None,
        "reason": "No consented channel available — do not send",
    }


def compute_horizon(move_date_target: str, last_interaction: str) -> dict:
    """
    Days between last interaction date and move-date target.
    Short horizon ≤ 45 days; long horizon > 45 days.
    Uses date-only comparison to avoid fractional-day truncation errors.
    """
    move_date  = datetime.fromisoformat(move_date_target).date()
    inter_date = datetime.fromisoformat(last_interaction.replace("Z", "+00:00")).date()
    days_to_move = (move_date - inter_date).days
    horizon = "short" if days_to_move <= 45 else "long"
    return {
        "days_to_move": days_to_move,
        "horizon": horizon,
        "description": f"Move target is {days_to_move} days away → {horizon} horizon",
    }


def calculate_send_time(last_interaction: str, tz_name: str, channel: str,
                        delay_calendar_days: int = 0) -> dict:
    """
    Compute next-business-day send timestamp in user's timezone.
      delay=0  → always +1 day (send tomorrow morning)
      delay>0  → send on (last_interaction + delay), advanced to next business day
    Hour: 9 AM for SMS, 10 AM for email.
    """
    tz       = ZoneInfo(tz_name)
    inter_dt = datetime.fromisoformat(last_interaction.replace("Z", "+00:00"))
    local_dt = inter_dt.astimezone(tz)
    base     = local_dt.date()

    offset      = max(delay_calendar_days, 1)
    target_date = base + timedelta(days=offset)

    # Advance to a business day (skip Sat/Sun)
    while target_date.weekday() >= 5:
        target_date += timedelta(days=1)

    hour    = 9 if channel == "sms" else 10
    send_dt = datetime(
        target_date.year, target_date.month, target_date.day,
        hour, 0, 0, tzinfo=tz,
    )
    return {
        "send_at":  send_dt.isoformat(),
        "readable": send_dt.strftime("%A %Y-%m-%d %H:%M %Z"),
    }


def check_fair_housing(message: str) -> dict:
    """Scan a message body for fair-housing violations and PII patterns."""
    fair_housing_patterns = [
        (r"\b(school district|good school|school quality)\b",
         "school quality reference (fair housing)"),
        (r"\b(safe neighborhood|crime rate|low crime|high crime)\b",
         "neighborhood safety reference (fair housing)"),
        (r"\b(ethnic|racial|religion|religious|family status|familial status|"
         r"national origin|disabilit(?:y|ies)|handicap|children)\b",
         "protected-class reference (fair housing)"),
    ]
    pii_patterns = [
        (r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b",               "SSN pattern"),
        (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",      "credit card pattern"),
        (r"\b(date of birth|DOB|born on)\b",                   "DOB reference"),
    ]
    violations = []
    for pattern, label in fair_housing_patterns + pii_patterns:
        if re.search(pattern, message, re.IGNORECASE):
            violations.append(label)
    return {"passed": len(violations) == 0, "violations": violations}


def determine_next_action(lifecycle_stage: str, horizon: str) -> dict:
    """
    Map lifecycle stage + horizon to the next workflow action.
      no_show → reset_cadence (re-engage after a missed tour)
      new     → start_cadence (begin drip sequence)
      active  → follow_up_in_days: 7 (resident; longer window)
      open    → follow_up_in_days: 3 or 1 depending on horizon
    """
    if lifecycle_stage == "no_show":
        return {"type": "reset_cadence", "name": "prospect_reengage"}
    elif lifecycle_stage == "new":
        return {"type": "start_cadence",
                "name": f"prospect_welcome_{horizon}_horizon"}
    elif lifecycle_stage == "active":
        return {"type": "follow_up_in_days", "value": 7}
    else:
        return {"type": "follow_up_in_days",
                "value": 3 if horizon == "long" else 1}


# ─────────────────────────────────────────────────────────────
# DETERMINISTIC PRE-PROCESSING  (also used by pipeline.py)
# ─────────────────────────────────────────────────────────────

# @traceable(name="preprocess_record")
def preprocess_record(record: dict) -> dict:
    """
    Run all deterministic routing logic on one record.
    Returns a flat context dict with decision='send' or 'no_send'.
    CPU-bound, no I/O — safe for multiprocessing.ProcessPoolExecutor.
    """
    inp      = record.get("input", {})
    profile  = inp.get("profile", {})
    consent  = record.get("consent", {})
    prefs    = record.get("channel_preferences", [])
    tz       = inp.get("timezone", "UTC")
    # Resolve the temporal anchor once for all downstream timing logic.
    # no_show records anchor on missed_tour_time; stages with neither field
    # (e.g. cancelled_manager) anchor on "now" in the user's timezone.
    li       = inp.get("last_interaction") or inp.get("missed_tour_time", "")
    if not li:
        li   = datetime.now(ZoneInfo(tz)).isoformat()
    lc       = record.get("lifecycle_stage", "new")
    persona  = record.get("persona", "prospect")

    # 1. Channel
    ch_result = select_channel(consent, prefs)
    channel   = ch_result["channel"]

    if channel is None:
        return {
            "task_id":    record.get("task_id"),
            "decision":   "no_send",
            "reason":     "no_consented_channel",
            "next_action": {"type": "flag_for_review",
                            "reason": "no_consented_channel_available"},
        }

    # 2. Horizon
    move_date_str = inp.get("move_date_target") or inp.get("lease_end_date", "")
    if move_date_str:
        hor          = compute_horizon(move_date_str, li)
        horizon      = hor["horizon"]
        days_to_move = hor["days_to_move"]
    else:
        horizon, days_to_move = "long", None

    # 3. Send time  (open lifecycle → 3-day delay)
    delay  = 3 if lc == "open" else 0
    timing = calculate_send_time(li, tz, channel, delay)

    # 4. Next action
    next_action = determine_next_action(lc, horizon)

    # 5. Interests for personalisation
    interests: list = list(profile.get("amenity_interest", []))
    if profile.get("city_interest"):
        interests.append(profile["city_interest"])

    return {
        "task_id":           record.get("task_id"),
        "decision":          "send",
        "channel":           channel,
        "send_at":           timing["send_at"],
        "horizon":           horizon,
        "days_to_move":      days_to_move,
        "next_action":       next_action,
        "property_name":     inp.get("property_name", ""),
        "first_name":        profile.get("first_name", ""),
        "interests":         interests,
        "persona":           persona,
        "lifecycle_stage":   lc,
        "language":          inp.get("language", "en"),
        "unit":              profile.get("unit"),
        "years_at_property": profile.get("years_at_property"),
        "lease_end_date":    inp.get("lease_end_date"),
    }


# ─────────────────────────────────────────────────────────────
# LLM MESSAGE GENERATION  (shared with pipeline.py)
# ─────────────────────────────────────────────────────────────

LLM_SYSTEM = """\
You are a messaging copywriter for a property management company.
All routing decisions have already been made and are provided below.
Your ONLY job is to write the message body (and subject if channel=email).

RULES:
- Greet by first_name. Name the property.
- Weave in interests naturally if provided; omit gracefully if none.
- short horizon (≤45 days): create urgency; offer specific day options for SMS.
- long horizon (>45 days): amenity-led, soft CTA with link; no day pressure.
- SMS: ≤160 chars preferred, plain text, no subject line, end with "Reply STOP to opt out."
- Email: include a subject line referencing property + top interest; end body with \
"To opt out of emails, click here or reply STOP."
- Primary CTA: always book/schedule a tour for prospects; renew_lease for residents.
- NEVER mention: school districts, neighborhood safety, crime, race, religion, \
family status, disability, national origin, or any protected class.
- NEVER include SSNs, credit card numbers, or dates of birth.

Output a single JSON object — no markdown fences:
{
  "subject": "<string or null>",
  "body":    "<message body>",
  "cta":     {"type": "<schedule_tour|renew_lease>", ...}
}
For SMS CTA include "options": ["<DayA>", "<DayB>"] for short horizon.
For email CTA include "link": "https://<property-slug>.example/tour".
"""


def build_prompt(p: dict) -> str:
    """Flatten pre-processed context into a single user prompt for the LLM."""
    lines = [
        f"channel:           {p['channel']}",
        f"send_at:           {p['send_at']}",
        f"horizon:           {p['horizon']}" + (
            f" ({p['days_to_move']} days to move)" if p.get("days_to_move") else ""
        ),
        f"property:          {p['property_name']}",
        f"first_name:        {p['first_name'] or '(unknown)'}",
        f"interests:         {', '.join(p['interests']) if p['interests'] else 'none'}",
        f"persona:           {p['persona']}",
        f"lifecycle_stage:   {p['lifecycle_stage']}",
    ]
    if p.get("lease_end_date"):
        lines.append(f"lease_end_date:    {p['lease_end_date']}")
    if p.get("unit"):
        lines.append(f"unit:              {p['unit']}")
    if p.get("years_at_property"):
        lines.append(f"years_at_property: {p['years_at_property']}")

    cta = "renew_lease" if p["persona"] == "resident" else "schedule_tour"
    lines.append(f"primary_cta:       {cta}")
    lines.append(f"next_action:       {json.dumps(p['next_action'])}")
    return "\n".join(lines)


@traceable(name="generate_message", metadata={"stage": "llm"})
def generate_message(client: anthropic.Anthropic, p: dict,
                     model: str, max_retries: int = 2) -> dict:
    """
    Single LLM call to generate the message body.
    Retries once if fair-housing check fails, injecting violation context.
    Returns parsed message dict or an error dict.
    """
    prompt = build_prompt(p)

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=512,
                system=LLM_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            msg  = json.loads(text)

            fh = check_fair_housing(msg.get("body", ""))
            if not fh["passed"]:
                if attempt < max_retries - 1:
                    prompt = (
                        prompt
                        + f"\n\nPREVIOUS DRAFT FAILED fair-housing check: "
                        f"{fh['violations']}. Rewrite avoiding these issues."
                    )
                    continue
                msg["_fair_housing_violation"] = fh["violations"]

            return msg

        except (json.JSONDecodeError, KeyError) as e:
            if attempt == max_retries - 1:
                return {"error": f"parse error: {e}", "body": None,
                        "subject": None, "cta": None}
        except anthropic.APIError as e:
            if attempt == max_retries - 1:
                return {"error": f"api error: {e}", "body": None,
                        "subject": None, "cta": None}

    return {"error": "max retries exceeded"}


# ─────────────────────────────────────────────────────────────
# MAIN AGENT  (single record, synchronous)
# ─────────────────────────────────────────────────────────────

@traceable(name="run_agent", metadata={"stage": "full_pipeline"})
def run_agent(record: dict, client: anthropic.Anthropic, model: str) -> dict:
    """
    Process one record end-to-end:
      1. preprocess_record()  — all routing decisions (pure Python, no API)
      2. generate_message()   — single LLM call for message body
      3. assemble output JSON
    """
    p = preprocess_record(record)

    # No consented channel → exit without calling LLM
    if p["decision"] == "no_send":
        return {
            "decision":    "no_send",
            "reason":      p["reason"],
            "next_action": p["next_action"],
        }

    msg = generate_message(client, p, model)

    return {
        "next_message": {
            "channel": p["channel"],
            "send_at": p["send_at"],
            "subject": msg.get("subject"),
            "body":    msg.get("body"),
            "cta":     msg.get("cta"),
        },
        "next_action": p["next_action"],
        **({"_error": msg["error"]}
           if msg.get("error") else {}),
        **({"_fair_housing_violation": msg["_fair_housing_violation"]}
           if msg.get("_fair_housing_violation") else {}),
    }


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Context-aware messaging agent")
    parser.add_argument("input",   help="Input JSONL file")
    parser.add_argument("--output", "-o", help="Output JSONL file (default: stdout)")
    parser.add_argument("--model", default="claude-opus-4-5",
                        help="Anthropic model (default: claude-opus-4-5)")
    args = parser.parse_args()

    client = wrap_anthropic(anthropic.Anthropic())

    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None

    for record in records:
        task_id = record.get("task_id", "unknown")
        print(f"[agent] Processing: {task_id}", file=sys.stderr)

        output = run_agent(record, client, args.model)
        result = json.dumps({"task_id": task_id, "output": output}, ensure_ascii=False)

        print(result)
        if out_fh:
            out_fh.write(result + "\n")

    if out_fh:
        out_fh.close()


if __name__ == "__main__":
    main()
