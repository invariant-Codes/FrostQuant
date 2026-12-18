"""Winter-block bootstrap checks using a synthetic weather history."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from frostquant.model import Params  # noqa: E402
from fitting.uncertainty import bootstrap_quote_probability  # noqa: E402


class BootstrapTests(unittest.TestCase):
    def test_tail_fit_probability_bootstrap_returns_ordered_interval(self):
        rng = np.random.default_rng(8)
        dates = pd.date_range("1996-01-01", "2018-12-31", freq="D")
        params = Params(
            beta=np.array([2.0]),
            variance_coefficients=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            phi=0.7,
            variance_floor=0.5,
            harmonics=0,
            threshold_u=1.0,
            xi=0.1,
            beta_gpd=0.7,
            tail_mass=0.1,
            body_quantiles=np.quantile(rng.standard_normal(2000), (np.arange(1000) + 0.5) / 1000),
            trend=False,
        )
        innovation = rng.standard_normal(len(dates))
        cold_season = dates.month.isin((11, 12, 1, 2))
        innovation[cold_season] *= 1.15
        anomaly = np.zeros(len(dates))
        for index in range(1, len(dates)):
            anomaly[index] = params.phi * anomaly[index - 1] + innovation[index]
        frame = pd.DataFrame({"tmin": 2.0 + anomaly}, index=dates)
        result = bootstrap_quote_probability(
            frame, params, "2027-01-01", "2027-01-20", 2.0, 2,
            paths=1000, replicates=50, seed=12,
        )
        self.assertEqual(result["replicates"], 50)
        self.assertGreaterEqual(float(result["ci_low"]), 0.0)
        self.assertLessEqual(float(result["ci_high"]), 1.0)
        self.assertLessEqual(float(result["ci_low"]), float(result["ci_high"]))


if __name__ == "__main__":
    unittest.main()
