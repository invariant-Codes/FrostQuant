"""Offline tests for the Open-Meteo archive adapter."""

import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from frostquant.weather_monitor import OpenMeteoArchiveProvider  # noqa: E402


class WeatherAdapterTests(unittest.TestCase):
    def provider(self, payload):
        session = Mock()
        response = Mock()
        response.json.return_value = payload
        session.get.return_value = response
        return OpenMeteoArchiveProvider(session=session), session

    def test_success_converts_valid_values_and_preserves_provenance(self):
        provider, session = self.provider({
            "latitude": 27.6, "longitude": 75.1, "timezone": "Asia/Kolkata",
            "daily_units": {"temperature_2m_min": "°C"},
            "daily": {"time": ["2027-01-01", "2027-01-02"], "temperature_2m_min": [1.0, None]},
        })
        result = provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 2))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].tmin_c, 1.0)
        self.assertEqual(result[0].data_type, "historical_reanalysis")
        self.assertEqual(result[0].provenance["timezone"], "Asia/Kolkata")
        self.assertIn("retrieved_at", result[0].__dict__)
        self.assertEqual(session.get.call_count, 1)
        provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 2))
        self.assertEqual(session.get.call_count, 1)
        self.assertEqual(session.get.call_args.kwargs["params"]["timezone"], "auto")

    def test_timeout_is_reported_as_weather_failure(self):
        session = Mock()
        session.get.side_effect = requests.Timeout("late")
        provider = OpenMeteoArchiveProvider(session=session)
        with self.assertRaisesRegex(RuntimeError, "weather data unavailable"):
            provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 2))

    def test_missing_and_invalid_temperature_data(self):
        missing_provider, _ = self.provider({
            "timezone": "Asia/Kolkata",
            "daily_units": {"temperature_2m_min": "°C"},
            "daily": {"time": ["2027-01-01"], "temperature_2m_min": [None]},
        })
        self.assertEqual(
            missing_provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 1)), []
        )
        provider, _ = self.provider({
            "timezone": "Asia/Kolkata",
            "daily_units": {"temperature_2m_min": "°C"},
            "daily": {"time": ["2027-01-01", "2027-01-02"], "temperature_2m_min": [None, "bad"]},
        })
        with self.assertRaisesRegex(RuntimeError, "invalid Tmin"):
            provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 2))

    def test_malformed_arrays_duplicate_dates_and_out_of_range_values_rejected(self):
        bad_payloads = [
            {"daily": {"time": ["2027-01-01"], "temperature_2m_min": []}},
            {"daily": {"time": ["2027-01-01", "2027-01-01"], "temperature_2m_min": [1, 1]}},
            {"daily_units": {"temperature_2m_min": "°C"}, "daily": {"time": ["2027-01-01"], "temperature_2m_min": [99]}},
            {"daily": {"time": ["2027-01-01"], "temperature_2m_min": [1]}},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                provider, _ = self.provider(payload)
                with self.assertRaises(RuntimeError):
                    provider.fetch_daily_minimums("sikar", date(2027, 1, 1), date(2027, 1, 2))

    def test_bad_district_or_date_range_rejected(self):
        provider, _ = self.provider({})
        with self.assertRaises(ValueError):
            provider.fetch_daily_minimums("unknown", date(2027, 1, 1), date(2027, 1, 2))
        with self.assertRaises(ValueError):
            provider.fetch_daily_minimums("sikar", date(2027, 1, 2), date(2027, 1, 1))


if __name__ == "__main__":
    unittest.main()
