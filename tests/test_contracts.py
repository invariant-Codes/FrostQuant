"""Contract trigger and seeded pricing invariants."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from frostquant.contracts import price, trigger, window  # noqa: E402
from frostquant.model import Params  # noqa: E402


class ContractTests(unittest.TestCase):
    def test_threshold_is_strict_and_streak_resets(self):
        temperatures = np.array([[2.0, 1.0, 2.1, 1.0], [1.0, 1.0, 3.0, 1.0]])
        hits, cold_nights = trigger(temperatures, np.ones(4, dtype=bool), 2.0, 2)
        self.assertTrue(np.array_equal(hits, [0.0, 1.0]))
        self.assertTrue(np.array_equal(cold_nights, [2.0, 3.0]))

    def test_invalid_contract_window_is_rejected(self):
        with self.assertRaises(ValueError):
            window("2027-01-02", "2027-01-01")
        with self.assertRaises(ValueError):
            window("2027-01-01", "2027-01-02", spinup=-1)

    def test_seeded_evt_quote_is_repeatable_and_valid(self):
        params = Params.load(ROOT / "backend" / "frostquant" / "params" / "sikar.json")
        result = price(params, "2027-01-01", "2027-01-20", 2.0, 2, paths=2000, seed=19)
        repeated = price(params, "2027-01-01", "2027-01-20", 2.0, 2, paths=2000, seed=19)
        self.assertEqual(result["probability"], repeated["probability"])
        self.assertGreaterEqual(float(result["probability"]), 0.0)
        self.assertLessEqual(float(result["probability"]), 1.0)
        self.assertGreaterEqual(float(result["standard_error"]), 0.0)
        self.assertGreater(float(result["variance_reduction_factor"]), 0.0)


if __name__ == "__main__":
    unittest.main()
