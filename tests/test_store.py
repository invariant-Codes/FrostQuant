"""Local SQLite policy and oracle integration checks."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from frostquant import store  # noqa: E402


class PolicyStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.database = Path(self.tempdir.name) / "test.sqlite3"
        self.original_connect = store.connect
        self.connect_patch = patch.object(store, "connect", lambda path=None: self.original_connect(self.database))
        self.connect_patch.start()
        self.addCleanup(self.connect_patch.stop)
        self.addCleanup(self.tempdir.cleanup)

    def test_bind_observe_settle_once_and_reject_out_of_window(self):
        terms = {
            "district": "sikar", "start": "2027-01-01", "end": "2027-01-05",
            "threshold_c": 2.0, "consecutive_nights": 2, "sum_insured": 5000.0,
        }
        quote = {
            "district": "sikar", "start": "2027-01-01", "end": "2027-01-05",
            "threshold_c": 2.0, "consecutive_nights": 2, "sum_insured": 5000.0,
            "gross_premium": 500.0, "probability": 0.05, "standard_error": 0.01,
            "risk_loading_rate": 0.15, "expense_ratio": 0.10,
        }
        policy = store.create_policy(terms, quote, crop="Mustard")
        policy_id = str(policy["policy_id"])
        with self.assertRaises(ValueError):
            store.record_observation(policy_id, "2027-01-06", 1.0, "manual")
        store.record_observation(policy_id, "2027-01-01", 1.5, "manual")
        first = store.settle_policy(policy_id)
        self.assertFalse(first["paid"])
        store.record_observation(policy_id, "2027-01-02", 1.5, "manual")
        paid = store.settle_policy(policy_id)
        self.assertTrue(paid["paid"])
        self.assertEqual(paid["amount"], 5000.0)
        self.assertEqual(store.get_policy(policy_id)["status"], "PAID")
        self.assertFalse(store.settle_policy(policy_id)["paid"])
        self.assertEqual(sum(event["event_type"] == "PAYOUT" for event in store.ledger(policy_id)), 1)

    def test_binding_rejects_terms_that_differ_from_quote(self):
        terms = {"district": "sikar", "start": "2027-01-01", "end": "2027-01-05",
                 "threshold_c": 2.0, "consecutive_nights": 2, "sum_insured": 5000.0}
        quote = {"district": "sikar", "start": "2027-01-01", "end": "2027-01-05",
                 "threshold_c": 3.0, "consecutive_nights": 2, "sum_insured": 5000.0,
                 "gross_premium": 500.0, "probability": 0.05, "standard_error": 0.01}
        with self.assertRaisesRegex(ValueError, "threshold_c"):
            store.create_policy(terms, quote, crop="Mustard")


if __name__ == "__main__":
    unittest.main()
