"""Offline monitoring service, trigger, and settlement safety tests."""

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from frostquant import store  # noqa: E402
from frostquant.monitor import run_monitoring_cycle  # noqa: E402
from frostquant.weather_monitor import WeatherObservation  # noqa: E402
from agent.quoter import safe_monitoring_response  # noqa: E402


class FakeProvider:
    source = "fake-weather"
    data_type = "historical_reanalysis"

    def __init__(self, temps=None, source=None, data_type=None, fail=None):
        self.temps = temps or {}
        self.source = source or self.source
        self.data_type = data_type or self.data_type
        self.fail = fail
        self.calls = []

    def fetch_daily_minimums(self, district, start, end):
        self.calls.append((district, start, end))
        if self.fail:
            raise self.fail
        return [
            WeatherObservation(day, temperature, self.source, self.data_type,
                               "2027-01-03T12:00:00+00:00", {"provider": "test"})
            for day, temperature in self.temps.get(district, {}).items()
            if start <= date.fromisoformat(day) <= end
        ]


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.database = Path(self.tempdir.name) / "test.sqlite3"
        self.original_connect = store.connect
        self.connect_patch = patch.object(store, "connect", lambda path=None: self.original_connect(self.database))
        self.connect_patch.start()
        self.addCleanup(self.connect_patch.stop)
        self.addCleanup(self.tempdir.cleanup)

    def make_policy(self, district="sikar", status="ACTIVE", start="2027-01-01", end="2027-01-05"):
        terms = {"district": district, "start": start, "end": end, "threshold_c": 2.0,
                 "consecutive_nights": 2, "sum_insured": 5000.0}
        quote = {**terms, "gross_premium": 500.0, "probability": 0.05, "standard_error": 0.01}
        policy = store.create_policy(terms, quote, crop="Mustard")
        if status != "ACTIVE":
            connection = store.connect()
            try:
                connection.execute("UPDATE policies SET status=? WHERE policy_id=?", (status, policy["policy_id"]))
            finally:
                connection.close()
        return policy

    def test_dry_run_does_not_store_policy_observations_or_settle(self):
        policy = self.make_policy()
        provider = FakeProvider({"sikar": {"2027-01-01": 1.0, "2027-01-02": 0.0}})
        result = run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=True)
        self.assertEqual(result["qualifying_policy_ids"], [policy["policy_id"]])
        self.assertEqual(result["pending_verification_policy_ids"], [policy["policy_id"]])
        self.assertEqual(result["results"][0]["settlement_status"], "DRY_RUN_PENDING_VERIFICATION")
        self.assertFalse(any(e["event_type"] == "OBS" for e in store.ledger(policy["policy_id"])))
        self.assertEqual(store.get_policy(policy["policy_id"])["status"], "ACTIVE")

    def test_reanalysis_cannot_settle_even_when_explicitly_listed(self):
        policy = self.make_policy()
        provider = FakeProvider({"sikar": {"2027-01-01": 1.0, "2027-01-02": 0.0}})
        result = run_monitoring_cycle(
            as_of=date(2027, 1, 3), provider=provider, dry_run=False,
            settlement_sources={"fake-weather"},
        )
        self.assertEqual(result["pending_verification_policy_ids"], [policy["policy_id"]])
        self.assertEqual(store.get_policy(policy["policy_id"])["status"], "ACTIVE")
        self.assertFalse(any(e["event_type"] == "PAYOUT" for e in store.ledger(policy["policy_id"])))
        self.assertEqual(sum(e["event_type"] == "OBS" for e in store.ledger(policy["policy_id"])), 2)
        # The existing manual settlement entry point must also exclude archive data.
        self.assertFalse(store.settle_policy(str(policy["policy_id"]))["paid"])

    def test_approved_verified_observations_settle_once_on_repeated_cycles(self):
        policy = self.make_policy()
        provider = FakeProvider(
            {"sikar": {"2027-01-01": 1.0, "2027-01-02": 0.0}},
            source="approved-station", data_type="verified_observation",
        )
        result = run_monitoring_cycle(
            as_of=date(2027, 1, 3), provider=provider, dry_run=False,
            settlement_sources={"approved-station"},
        )
        repeated = run_monitoring_cycle(
            as_of=date(2027, 1, 3), provider=provider, dry_run=False,
            settlement_sources={"approved-station"},
        )
        self.assertEqual(result["settled_policy_ids"], [policy["policy_id"]])
        self.assertEqual(repeated["settled_policy_ids"], [])
        self.assertEqual(store.get_policy(policy["policy_id"])["status"], "PAID")
        self.assertEqual(sum(e["event_type"] == "PAYOUT" for e in store.ledger(policy["policy_id"])), 1)

    def test_forecast_may_show_trigger_but_never_enters_settlement_ledger(self):
        policy = self.make_policy()
        provider = FakeProvider(
            {"sikar": {"2027-01-01": 1.0, "2027-01-02": 0.0}},
            source="forecast", data_type="forecast",
        )
        result = run_monitoring_cycle(
            as_of=date(2027, 1, 3), provider=provider, dry_run=False,
            settlement_sources={"forecast"},
        )
        self.assertIn(policy["policy_id"], result["pending_verification_policy_ids"])
        self.assertFalse(store.ledger(policy["policy_id"]))

    def test_nonconsecutive_or_missing_dates_reset_trigger_streak(self):
        policy = self.make_policy()
        observations = [
            {"date": "2027-01-01", "tmin_c": 1.0},
            {"date": "2027-01-03", "tmin_c": 0.0},
        ]
        evaluated = store.evaluate_observations(policy, observations)
        self.assertFalse(evaluated["triggered"])
        self.assertEqual(evaluated["longest_cold_run"], 1)

    def test_groups_by_district_and_skips_inactive_expired_and_out_of_period_policies(self):
        self.make_policy("sikar")
        self.make_policy("sikar")
        self.make_policy("churu")
        self.make_policy("agra", status="PAID")
        self.make_policy("hisar", end="2027-01-02")
        self.make_policy("bathinda", start="2027-01-04")
        provider = FakeProvider({})
        result = run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=True)
        self.assertEqual(result["policies_monitored"], 3)
        self.assertEqual(result["districts_monitored"], 2)
        self.assertEqual(len(provider.calls), 2)

    def test_expired_active_policy_is_marked_expired_only_on_live_cycle(self):
        policy = self.make_policy(end="2027-01-02")
        provider = FakeProvider({})
        run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=True)
        self.assertEqual(store.get_policy(policy["policy_id"])["status"], "ACTIVE")
        run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=False)
        self.assertEqual(store.get_policy(policy["policy_id"])["status"], "EXPIRED")

    def test_provider_failure_is_isolated_and_reported(self):
        self.make_policy()
        provider = FakeProvider(fail=TimeoutError("provider unavailable"))
        result = run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=True)
        self.assertEqual(result["status"], "FAILED")
        self.assertTrue(result["errors"])
        self.assertEqual(store.latest_monitoring_run()["status"], "FAILED")

    def test_invalid_provider_temperature_is_rejected_before_storage(self):
        policy = self.make_policy()
        provider = FakeProvider({"sikar": {"2027-01-01": float("inf")}})
        result = run_monitoring_cycle(as_of=date(2027, 1, 3), provider=provider, dry_run=False)
        self.assertEqual(result["status"], "FAILED")
        self.assertTrue(result["errors"])
        self.assertFalse(store.ledger(str(policy["policy_id"])))

    def test_strands_ollama_failure_returns_fallback_without_affecting_monitoring(self):
        class UnavailableAgent:
            def __call__(self, prompt):
                raise ConnectionError("Ollama is offline")

        answer = safe_monitoring_response(UnavailableAgent(), "What is the status?")
        self.assertIn("assistant is unavailable", answer)
        self.assertIn("deterministic trigger evaluation remain available", answer)


if __name__ == "__main__":
    unittest.main()
