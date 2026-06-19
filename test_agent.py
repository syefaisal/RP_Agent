#!/usr/bin/env python3
"""
Unit tests for agent.py — all deterministic functions.

Run:
    python -m pytest test_agent.py -v
    python -m pytest test_agent.py -v --tb=short   # compact tracebacks
    python -m pytest test_agent.py -v -k "horizon"  # filter by name

No ANTHROPIC_API_KEY required — LLM path is not tested here.
"""

import unittest
from datetime import datetime, date

from agent import (
    select_channel,
    compute_horizon,
    calculate_send_time,
    check_fair_housing,
    determine_next_action,
    preprocess_record,
)
from pipeline import _cache_key


# ─────────────────────────────────────────────────────────────
# select_channel
# ─────────────────────────────────────────────────────────────

class TestSelectChannel(unittest.TestCase):

    def test_sms_preferred_sms_consented(self):
        result = select_channel(
            {"sms_opt_in": True, "email_opt_in": True},
            ["sms", "email"],
        )
        self.assertEqual(result["channel"], "sms")

    def test_sms_preferred_no_sms_consent_falls_back_to_email(self):
        result = select_channel(
            {"sms_opt_in": False, "email_opt_in": True},
            ["sms", "email"],
        )
        self.assertEqual(result["channel"], "email")

    def test_email_preferred_email_consented(self):
        result = select_channel(
            {"sms_opt_in": True, "email_opt_in": True},
            ["email", "sms"],
        )
        self.assertEqual(result["channel"], "email")

    def test_all_consent_false_returns_none(self):
        result = select_channel(
            {"sms_opt_in": False, "email_opt_in": False, "voice_opt_in": False},
            ["sms", "email"],
        )
        self.assertIsNone(result["channel"])

    def test_voice_only_consent(self):
        result = select_channel(
            {"sms_opt_in": False, "email_opt_in": False, "voice_opt_in": True},
            ["sms", "email", "voice"],
        )
        self.assertEqual(result["channel"], "voice")

    def test_empty_preferences_returns_none(self):
        result = select_channel(
            {"sms_opt_in": True, "email_opt_in": True},
            [],
        )
        self.assertIsNone(result["channel"])

    def test_unknown_channel_in_preferences_skipped(self):
        result = select_channel(
            {"sms_opt_in": True},
            ["push", "sms"],   # "push" is not a valid channel key
        )
        self.assertEqual(result["channel"], "sms")

    def test_reason_present_in_result(self):
        result = select_channel({"email_opt_in": True}, ["email"])
        self.assertIn("reason", result)


# ─────────────────────────────────────────────────────────────
# compute_horizon
# ─────────────────────────────────────────────────────────────

class TestComputeHorizon(unittest.TestCase):

    def _result(self, move_date: str, last_interaction: str):
        return compute_horizon(move_date, last_interaction)

    def test_33_days_is_short(self):
        r = self._result("2026-01-10", "2025-12-08T15:04:00Z")
        self.assertEqual(r["horizon"], "short")
        self.assertEqual(r["days_to_move"], 33)

    def test_71_days_is_long(self):
        r = self._result("2026-02-17", "2025-12-08T15:04:00Z")
        self.assertEqual(r["horizon"], "long")
        self.assertEqual(r["days_to_move"], 71)

    def test_exactly_45_days_is_short(self):
        # Boundary: ≤ 45 → short
        r = self._result("2026-01-22", "2025-12-08T15:04:00Z")
        self.assertEqual(r["horizon"], "short")
        self.assertEqual(r["days_to_move"], 45)

    def test_exactly_46_days_is_long(self):
        # Boundary: > 45 → long
        r = self._result("2026-01-23", "2025-12-08T15:04:00Z")
        self.assertEqual(r["horizon"], "long")
        self.assertEqual(r["days_to_move"], 46)

    def test_3_days_is_short(self):
        r = self._result("2025-12-11", "2025-12-08T15:04:00Z")
        self.assertEqual(r["horizon"], "short")
        self.assertEqual(r["days_to_move"], 3)

    def test_fractional_hours_do_not_truncate_days(self):
        # last_interaction at 15:04 UTC → date is still Dec 8
        # move date Jan 22 → exactly 45 days by date, not by hours
        r = self._result("2026-01-22", "2025-12-08T15:04:00Z")
        self.assertEqual(r["days_to_move"], 45)
        self.assertEqual(r["horizon"], "short")

    def test_days_to_move_in_result(self):
        r = self._result("2026-01-10", "2025-12-08T15:04:00Z")
        self.assertIn("days_to_move", r)
        self.assertIn("horizon", r)


# ─────────────────────────────────────────────────────────────
# calculate_send_time
# ─────────────────────────────────────────────────────────────

class TestCalculateSendTime(unittest.TestCase):

    # ── channel hour rules ──

    def test_sms_sends_at_9am(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z",   # Monday
            "America/Chicago", "sms", delay_calendar_days=0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.hour, 9)

    def test_email_sends_at_10am(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z",   # Monday
            "America/Chicago", "email", delay_calendar_days=0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.hour, 10)

    # ── delay=0 → always +1 day ──

    def test_monday_delay0_sends_tuesday(self):
        # Dec 8 2025 = Monday
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Chicago", "sms", 0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 1)   # Tuesday
        self.assertEqual(dt.day, 9)

    def test_friday_delay0_skips_weekend_to_monday(self):
        # Dec 12 2025 = Friday → +1 = Saturday → skip to Monday Dec 15
        r = calculate_send_time(
            "2025-12-12T16:00:00Z", "America/Chicago", "sms", 0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)

    def test_saturday_delay0_skips_to_monday(self):
        # Dec 13 2025 = Saturday → +1 = Sunday → skip to Monday Dec 15
        r = calculate_send_time(
            "2025-12-13T14:00:00Z", "America/Chicago", "email", 0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)

    # ── delay > 0 ──

    def test_delay3_from_monday_lands_thursday(self):
        # Dec 8 (Mon) + 3 = Dec 11 (Thu) → business day, no skip
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Chicago", "email", 3,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.day, 11)
        self.assertEqual(dt.weekday(), 3)   # Thursday

    def test_delay3_from_thursday_skips_sunday_to_monday(self):
        # Dec 11 (Thu) + 3 = Dec 14 (Sun) → skip to Dec 15 (Mon)
        r = calculate_send_time(
            "2025-12-11T12:00:00Z", "America/Chicago", "email", 3,
        )
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)

    # ── timezone ──

    def test_pacific_timezone_offset(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Los_Angeles", "sms", 0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        # UTC offset for PST (Dec) is -08:00
        self.assertEqual(dt.utcoffset().total_seconds(), -8 * 3600)
        self.assertEqual(dt.hour, 9)

    def test_chicago_timezone_offset(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Chicago", "sms", 0,
        )
        dt = datetime.fromisoformat(r["send_at"])
        # UTC offset for CST (Dec) is -06:00
        self.assertEqual(dt.utcoffset().total_seconds(), -6 * 3600)

    # ── result shape ──

    def test_result_contains_send_at_and_readable(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Chicago", "email", 0,
        )
        self.assertIn("send_at", r)
        self.assertIn("readable", r)

    def test_send_at_is_iso8601(self):
        r = calculate_send_time(
            "2025-12-08T15:04:00Z", "America/Chicago", "sms", 0,
        )
        # Must parse without error
        datetime.fromisoformat(r["send_at"])


# ─────────────────────────────────────────────────────────────
# check_fair_housing
# ─────────────────────────────────────────────────────────────

class TestCheckFairHousing(unittest.TestCase):

    def test_clean_message_passes(self):
        r = check_fair_housing(
            "Hi Taylor, come tour Oak Ridge this week. Book now. Reply STOP to opt out."
        )
        self.assertTrue(r["passed"])
        self.assertEqual(r["violations"], [])

    def test_school_district_reference_fails(self):
        r = check_fair_housing("This home is in a great school district.")
        self.assertFalse(r["passed"])
        self.assertTrue(any("school" in v for v in r["violations"]))

    def test_neighborhood_safety_fails(self):
        r = check_fair_housing("This is a safe neighborhood with low crime rates.")
        self.assertFalse(r["passed"])
        self.assertTrue(any("safety" in v.lower() or "crime" in v.lower()
                            for v in r["violations"]))

    def test_protected_class_family_status_fails(self):
        r = check_fair_housing("Great for families with children.")
        self.assertFalse(r["passed"])

    def test_protected_class_disability_fails(self):
        r = check_fair_housing("Units are accessible for people with disabilities.")
        self.assertFalse(r["passed"])

    def test_protected_class_religion_fails(self):
        r = check_fair_housing("Located near several religious institutions.")
        self.assertFalse(r["passed"])

    def test_ssn_pattern_fails(self):
        r = check_fair_housing("Your SSN 123-45-6789 is on file.")
        self.assertFalse(r["passed"])
        self.assertTrue(any("SSN" in v for v in r["violations"]))

    def test_credit_card_pattern_fails(self):
        r = check_fair_housing("Card on file: 4111 1111 1111 1111.")
        self.assertFalse(r["passed"])
        self.assertTrue(any("credit card" in v for v in r["violations"]))

    def test_dob_reference_fails(self):
        r = check_fair_housing("Please confirm your date of birth.")
        self.assertFalse(r["passed"])

    def test_multiple_violations_all_reported(self):
        r = check_fair_housing(
            "Great school district and safe neighborhood. SSN: 123-45-6789."
        )
        self.assertFalse(r["passed"])
        self.assertGreater(len(r["violations"]), 1)

    def test_case_insensitive_matching(self):
        r = check_fair_housing("SAFE NEIGHBORHOOD with LOW CRIME.")
        self.assertFalse(r["passed"])

    def test_empty_message_passes(self):
        r = check_fair_housing("")
        self.assertTrue(r["passed"])

    def test_opt_out_text_does_not_trigger(self):
        r = check_fair_housing("Book a tour today. Reply STOP to opt out.")
        self.assertTrue(r["passed"])


# ─────────────────────────────────────────────────────────────
# determine_next_action
# ─────────────────────────────────────────────────────────────

class TestDetermineNextAction(unittest.TestCase):

    def test_new_short_starts_short_cadence(self):
        r = determine_next_action("new", "short")
        self.assertEqual(r["type"], "start_cadence")
        self.assertEqual(r["name"], "prospect_welcome_short_horizon")

    def test_new_long_starts_long_cadence(self):
        r = determine_next_action("new", "long")
        self.assertEqual(r["type"], "start_cadence")
        self.assertEqual(r["name"], "prospect_welcome_long_horizon")

    def test_active_returns_followup_7_days(self):
        r = determine_next_action("active", "short")
        self.assertEqual(r["type"], "follow_up_in_days")
        self.assertEqual(r["value"], 7)

    def test_active_long_still_returns_followup_7_days(self):
        r = determine_next_action("active", "long")
        self.assertEqual(r["type"], "follow_up_in_days")
        self.assertEqual(r["value"], 7)

    def test_open_long_returns_followup_3_days(self):
        r = determine_next_action("open", "long")
        self.assertEqual(r["type"], "follow_up_in_days")
        self.assertEqual(r["value"], 3)

    def test_open_short_returns_followup_1_day(self):
        r = determine_next_action("open", "short")
        self.assertEqual(r["type"], "follow_up_in_days")
        self.assertEqual(r["value"], 1)


# ─────────────────────────────────────────────────────────────
# preprocess_record  (integration — no I/O)
# ─────────────────────────────────────────────────────────────

class TestPreprocessRecord(unittest.TestCase):

    def _base_record(self, **overrides):
        rec = {
            "task_id": "test_001",
            "persona": "prospect",
            "lifecycle_stage": "new",
            "consent": {"email_opt_in": True, "sms_opt_in": True, "voice_opt_in": False},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-10",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago",
                "language": "en",
                "profile": {"first_name": "Jordan", "city_interest": "Dallas, TX"},
            },
        }
        rec.update(overrides)
        return rec

    def test_send_decision_when_channel_available(self):
        r = preprocess_record(self._base_record())
        self.assertEqual(r["decision"], "send")

    def test_no_send_when_no_consented_channel(self):
        rec = self._base_record()
        rec["consent"] = {"email_opt_in": False, "sms_opt_in": False, "voice_opt_in": False}
        r = preprocess_record(rec)
        self.assertEqual(r["decision"], "no_send")
        self.assertEqual(r["reason"], "no_consented_channel")

    def test_no_send_has_flag_for_review_action(self):
        rec = self._base_record()
        rec["consent"] = {"email_opt_in": False, "sms_opt_in": False}
        r = preprocess_record(rec)
        self.assertEqual(r["next_action"]["type"], "flag_for_review")

    def test_channel_selection_respects_preference_order(self):
        rec = self._base_record()
        rec["channel_preferences"] = ["sms", "email"]
        r = preprocess_record(rec)
        self.assertEqual(r["channel"], "sms")

    def test_channel_falls_back_when_top_preference_lacks_consent(self):
        rec = self._base_record()
        rec["consent"] = {"sms_opt_in": False, "email_opt_in": True}
        rec["channel_preferences"] = ["sms", "email"]
        r = preprocess_record(rec)
        self.assertEqual(r["channel"], "email")

    def test_horizon_short_for_33_days(self):
        r = preprocess_record(self._base_record())
        self.assertEqual(r["horizon"], "short")

    def test_next_action_start_cadence_for_new(self):
        r = preprocess_record(self._base_record())
        self.assertEqual(r["next_action"]["type"], "start_cadence")

    def test_next_action_followup_7_for_active_resident(self):
        rec = self._base_record()
        rec["persona"] = "resident"
        rec["lifecycle_stage"] = "active"
        rec["input"]["lease_end_date"] = "2026-03-01"
        del rec["input"]["move_date_target"]
        r = preprocess_record(rec)
        self.assertEqual(r["next_action"]["type"], "follow_up_in_days")
        self.assertEqual(r["next_action"]["value"], 7)

    def test_open_lifecycle_uses_3_day_delay(self):
        # open lifecycle → delay=3
        rec = self._base_record()
        rec["lifecycle_stage"] = "open"
        # last_interaction Monday Dec 8 → +3 days = Thursday Dec 11 (business day)
        r = preprocess_record(rec)
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.day, 11)

    def test_interests_built_from_amenity_and_city(self):
        rec = self._base_record()
        rec["input"]["profile"] = {
            "first_name": "Jordan",
            "amenity_interest": ["pool", "gym"],
            "city_interest": "Dallas, TX",
        }
        r = preprocess_record(rec)
        self.assertIn("pool", r["interests"])
        self.assertIn("gym", r["interests"])
        self.assertIn("Dallas, TX", r["interests"])

    def test_no_interests_when_profile_empty(self):
        rec = self._base_record()
        rec["input"]["profile"] = {"first_name": "Drew"}
        r = preprocess_record(rec)
        self.assertEqual(r["interests"], [])

    def test_task_id_preserved(self):
        r = preprocess_record(self._base_record())
        self.assertEqual(r["task_id"], "test_001")

    def test_send_at_is_valid_iso8601(self):
        r = preprocess_record(self._base_record())
        datetime.fromisoformat(r["send_at"])

    def test_resident_lease_end_date_passed_through(self):
        rec = self._base_record()
        rec["persona"] = "resident"
        rec["lifecycle_stage"] = "active"
        rec["input"]["lease_end_date"] = "2026-03-01"
        rec["input"].pop("move_date_target", None)
        r = preprocess_record(rec)
        self.assertEqual(r["lease_end_date"], "2026-03-01")


# ─────────────────────────────────────────────────────────────
# _cache_key  (pipeline.py)
# ─────────────────────────────────────────────────────────────

class TestCacheKey(unittest.TestCase):

    def _base_context(self, **overrides):
        ctx = {
            "property_name": "Oak Ridge Apartments",
            "channel": "sms",
            "horizon": "short",
            "persona": "prospect",
            "lifecycle_stage": "new",
            "interests": ["pool", "gym"],
            "lease_end_date": None,
        }
        ctx.update(overrides)
        return ctx

    def test_same_context_same_key(self):
        a = _cache_key(self._base_context())
        b = _cache_key(self._base_context())
        self.assertEqual(a, b)

    def test_different_channel_different_key(self):
        a = _cache_key(self._base_context(channel="sms"))
        b = _cache_key(self._base_context(channel="email"))
        self.assertNotEqual(a, b)

    def test_different_horizon_different_key(self):
        a = _cache_key(self._base_context(horizon="short"))
        b = _cache_key(self._base_context(horizon="long"))
        self.assertNotEqual(a, b)

    def test_different_property_different_key(self):
        a = _cache_key(self._base_context(property_name="Oak Ridge"))
        b = _cache_key(self._base_context(property_name="Sunset Ridge"))
        self.assertNotEqual(a, b)

    def test_interest_order_does_not_affect_key(self):
        a = _cache_key(self._base_context(interests=["pool", "gym"]))
        b = _cache_key(self._base_context(interests=["gym", "pool"]))
        self.assertEqual(a, b)

    def test_different_interests_different_key(self):
        a = _cache_key(self._base_context(interests=["pool"]))
        b = _cache_key(self._base_context(interests=["gym"]))
        self.assertNotEqual(a, b)

    def test_lease_end_date_affects_key(self):
        a = _cache_key(self._base_context(lease_end_date="2026-03-01"))
        b = _cache_key(self._base_context(lease_end_date="2026-06-01"))
        self.assertNotEqual(a, b)

    def test_key_is_32_char_hex(self):
        key = _cache_key(self._base_context())
        self.assertEqual(len(key), 32)
        self.assertTrue(all(c in "0123456789abcdef" for c in key))


# ─────────────────────────────────────────────────────────────
# Edge case records (mirrors edge_cases.jsonl)
# ─────────────────────────────────────────────────────────────

class TestEdgeCaseRecords(unittest.TestCase):
    """
    Integration tests that reproduce each record from edge_cases.jsonl
    and assert the expected deterministic output fields.
    """

    def test_no_consented_channel(self):
        rec = {
            "task_id": "no_consented_channel",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"email_opt_in": False, "sms_opt_in": False, "voice_opt_in": False},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-10",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Jordan", "city_interest": "Dallas, TX"},
            },
        }
        r = preprocess_record(rec)
        self.assertEqual(r["decision"], "no_send")
        self.assertEqual(r["next_action"]["type"], "flag_for_review")

    def test_sms_no_consent_email_fallback(self):
        rec = {
            "task_id": "sms_no_consent_email_fallback",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"email_opt_in": True, "sms_opt_in": False, "voice_opt_in": False},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-10",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Jordan", "city_interest": "Richardson, TX"},
            },
        }
        r = preprocess_record(rec)
        self.assertEqual(r["channel"], "email")
        self.assertEqual(r["horizon"], "short")
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.hour, 10)   # email = 10am
        self.assertEqual(dt.day, 9)     # next business day

    def test_friday_skips_weekend_to_monday(self):
        rec = {
            "task_id": "friday_skip",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"email_opt_in": True, "sms_opt_in": True},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-20",
                "last_interaction": "2025-12-12T16:00:00Z",   # Friday
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Alex", "amenity_interest": ["rooftop", "parking"]},
            },
        }
        r = preprocess_record(rec)
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)        # Dec 15
        self.assertEqual(dt.hour, 9)        # SMS = 9am

    def test_saturday_skips_to_monday(self):
        rec = {
            "task_id": "saturday_skip",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"email_opt_in": True, "sms_opt_in": False},
            "channel_preferences": ["email", "sms"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-20",
                "last_interaction": "2025-12-13T14:00:00Z",   # Saturday
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Riley", "amenity_interest": ["concierge", "lounge"]},
            },
        }
        r = preprocess_record(rec)
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)        # Dec 15
        self.assertEqual(dt.hour, 10)       # email = 10am

    def test_horizon_boundary_exactly_45_days(self):
        rec = {
            "task_id": "horizon_45",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"sms_opt_in": True, "email_opt_in": True},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-22",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Casey", "amenity_interest": ["gym", "dog park"]},
            },
        }
        r = preprocess_record(rec)
        self.assertEqual(r["horizon"], "short")
        self.assertEqual(r["next_action"]["name"], "prospect_welcome_short_horizon")

    def test_horizon_boundary_exactly_46_days(self):
        rec = {
            "task_id": "horizon_46",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"email_opt_in": True, "sms_opt_in": False},
            "channel_preferences": ["email", "sms"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-01-23",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Morgan", "amenity_interest": ["pool", "coworking"]},
            },
        }
        r = preprocess_record(rec)
        self.assertEqual(r["horizon"], "long")
        self.assertEqual(r["next_action"]["name"], "prospect_welcome_long_horizon")

    def test_resident_lease_renewal(self):
        rec = {
            "task_id": "resident_lease_renewal",
            "persona": "resident", "lifecycle_stage": "active",
            "consent": {"email_opt_in": True, "sms_opt_in": True},
            "channel_preferences": ["email", "sms"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "lease_end_date": "2026-03-01",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Chris", "unit": "4B", "years_at_property": 2},
            },
        }
        r = preprocess_record(rec)
        self.assertEqual(r["channel"], "email")
        self.assertEqual(r["next_action"]["type"], "follow_up_in_days")
        self.assertEqual(r["next_action"]["value"], 7)
        self.assertEqual(r["lease_end_date"], "2026-03-01")

    def test_open_lifecycle_delay_lands_on_sunday_skips_to_monday(self):
        # Dec 11 (Thu) + 3 = Dec 14 (Sun) → skip to Dec 15 (Mon)
        rec = {
            "task_id": "open_delay_sunday",
            "persona": "prospect", "lifecycle_stage": "open",
            "consent": {"email_opt_in": True, "sms_opt_in": False},
            "channel_preferences": ["email", "sms"],
            "input": {
                "property_name": "Oak Ridge Apartments",
                "move_date_target": "2026-02-20",
                "last_interaction": "2025-12-11T12:00:00Z",   # Thursday
                "timezone": "America/Chicago", "language": "en",
                "profile": {"first_name": "Taylor", "amenity_interest": ["pool", "yoga studio"]},
            },
        }
        r = preprocess_record(rec)
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.weekday(), 0)   # Monday
        self.assertEqual(dt.day, 15)        # Dec 15
        self.assertEqual(r["next_action"]["value"], 3)   # open + long horizon

    def test_pacific_timezone(self):
        rec = {
            "task_id": "pacific_tz",
            "persona": "prospect", "lifecycle_stage": "new",
            "consent": {"sms_opt_in": True, "email_opt_in": True},
            "channel_preferences": ["sms", "email"],
            "input": {
                "property_name": "Sunset Ridge Apartments",
                "move_date_target": "2026-01-15",
                "last_interaction": "2025-12-08T15:04:00Z",
                "timezone": "America/Los_Angeles", "language": "en",
                "profile": {"first_name": "Dana", "amenity_interest": ["rooftop", "fitness"]},
            },
        }
        r = preprocess_record(rec)
        dt = datetime.fromisoformat(r["send_at"])
        self.assertEqual(dt.utcoffset().total_seconds(), -8 * 3600)  # PST
        self.assertEqual(dt.hour, 9)   # SMS = 9am


if __name__ == "__main__":
    unittest.main(verbosity=2)
