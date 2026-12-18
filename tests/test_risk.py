"""Fast unit checks for pricing and portfolio tail-risk helpers."""

import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from frostquant import risk


class PricingTests(unittest.TestCase):
    def test_binary_premium_formula_and_cvar(self):
        result = risk.premium(0.02, 5000.0)
        expected_loss = 100.0
        loading = 0.15 * 5000.0 * np.sqrt(0.02 * 0.98)
        self.assertAlmostEqual(result["expected_loss"], expected_loss)
        self.assertAlmostEqual(result["risk_loading"], loading)
        self.assertAlmostEqual(result["gross_premium"], (expected_loss + loading) / 0.9)
        self.assertAlmostEqual(result["single_policy_cvar"], 5000.0)

    def test_invalid_price_inputs_are_rejected(self):
        for probability in (-0.1, 1.1, float("nan")):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                risk.premium(probability, 5000.0)

    def test_copula_correlation_is_positive_semidefinite(self):
        spearman = np.array([[1.0, 0.9, -0.7], [0.9, 1.0, 0.9], [-0.7, 0.9, 1.0]])
        correlation = risk.gaussian_copula_correlation(spearman)
        self.assertTrue(np.allclose(correlation, correlation.T))
        self.assertTrue(np.allclose(np.diag(correlation), 1.0))
        self.assertGreaterEqual(float(np.linalg.eigvalsh(correlation).min()), -1e-8)

    def test_history_dependence_estimator_uses_aligned_winter_residuals(self):
        import pandas as pd

        class FixedParams:
            phi = 0.7

            def theta(self, dates):
                return np.zeros(len(dates))

            def step_sd(self, dates):
                return np.ones(len(dates))

        dates = pd.date_range("2020-01-01", periods=730, freq="D")
        common = np.sin(np.arange(len(dates)) / 11.0)
        frame_a = pd.DataFrame({"tmin": common}, index=dates)
        frame_b = pd.DataFrame({"tmin": common * 0.8 + np.cos(np.arange(len(dates)) / 19.0) * 0.01}, index=dates)
        names, correlation, days = risk.estimate_weather_correlation(
            {"a": frame_a, "b": frame_b}, {"a": FixedParams(), "b": FixedParams()}
        )
        self.assertEqual(names, ["a", "b"])
        self.assertGreaterEqual(days, 100)
        self.assertGreater(float(correlation[0, 1]), 0.9)

    def test_winter_block_bootstrap_returns_ordered_dependence_intervals(self):
        import pandas as pd

        class FixedParams:
            phi = 0.7

            def theta(self, dates):
                return np.zeros(len(dates))

            def step_sd(self, dates):
                return np.ones(len(dates))

        rng = np.random.default_rng(40)
        dates = pd.date_range("1990-01-01", "2019-12-31", freq="D")
        common = rng.standard_normal(len(dates))
        independent = rng.standard_normal(len(dates))
        innovations_a = common
        innovations_b = 0.8 * common + 0.6 * independent
        def ar_path(innovations):
            path = np.zeros(len(innovations))
            for index in range(1, len(path)):
                path[index] = 0.7 * path[index - 1] + innovations[index]
            return path
        histories = {
            "a": pd.DataFrame({"tmin": ar_path(innovations_a)}, index=dates),
            "b": pd.DataFrame({"tmin": ar_path(innovations_b)}, index=dates),
        }
        params = {"a": FixedParams(), "b": FixedParams()}
        names, point, low, high, days, seasons = risk.bootstrap_weather_correlation(
            histories, params, replicates=50, seed=3
        )
        self.assertEqual(names, ["a", "b"])
        self.assertGreater(days, 1000)
        self.assertGreaterEqual(seasons, 20)
        self.assertTrue(np.all(low <= high))
        self.assertTrue(np.allclose(np.diag(point), 1.0))

    def test_independent_portfolio_and_reserve_are_reproducible(self):
        probabilities = [0.1, 0.2]
        exposures = [5000.0, 7000.0]
        identity = np.eye(2)
        one = risk.simulate_portfolio_losses(probabilities, exposures, identity, paths=5000, seed=22)
        two = risk.simulate_portfolio_losses(probabilities, exposures, identity, paths=5000, seed=22)
        self.assertTrue(np.array_equal(one, two))
        summary = risk.portfolio_reserve(
            probabilities, exposures, [500.0, 800.0], identity, paths=5000, seed=22
        )
        self.assertGreaterEqual(float(summary["cvar"]), float(summary["var"]))
        self.assertAlmostEqual(
            float(summary["reserve"]), max(0.0, float(summary["cvar"]) - 1300.0)
        )
        self.assertLessEqual(float(summary["cvar_mc_ci_low"]), float(summary["cvar"]))
        self.assertGreaterEqual(float(summary["cvar_mc_ci_high"]), float(summary["cvar"]))
        self.assertEqual(summary["paths"], 5000 * 8)
        self.assertGreaterEqual(float(summary["reserve"]), 0.0)

    def test_t_copula_path_and_invalid_correlation_shape(self):
        losses = risk.simulate_portfolio_losses([0.1, 0.1], [1.0, 1.0], np.eye(2), paths=2000, copula="t")
        self.assertEqual(len(losses), 2000)
        with self.assertRaises(ValueError):
            risk.simulate_portfolio_losses([0.1], [1.0], np.eye(2), paths=2000)


if __name__ == "__main__":
    unittest.main()
