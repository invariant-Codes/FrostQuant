"""Tests for uncertainty summaries used by historical validation."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fitting.validation import wilson_interval  # noqa: E402


class ValidationIntervalTests(unittest.TestCase):
    def test_sparse_event_rate_interval_is_wider_than_point_rate(self):
        low, high = wilson_interval(2, 300)
        self.assertLess(low, 2 / 300)
        self.assertGreater(high, 2 / 300)
        self.assertAlmostEqual(low, 0.00183015, places=6)
        self.assertAlmostEqual(high, 0.02397758, places=6)

    def test_interval_handles_zero_events_and_invalid_inputs(self):
        low, high = wilson_interval(0, 60)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        with self.assertRaises(ValueError):
            wilson_interval(4, 3)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)


if __name__ == "__main__":
    unittest.main()
