"""Weather data adapters for automated frost monitoring.

The default Open-Meteo adapter reads its archive endpoint. Its values are
historical gridded reanalysis, not verified station observations, and therefore
cannot authorize settlement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import logging
import math
from typing import Protocol

import requests

from .districts import get_district

LOGGER = logging.getLogger(__name__)
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass(frozen=True)
class WeatherObservation:
    date: str
    tmin_c: float
    source: str
    data_type: str
    retrieved_at: str
    provenance: dict[str, object]


class WeatherProvider(Protocol):
    source: str
    data_type: str

    def fetch_daily_minimums(
        self, district: str, start: date, end: date
    ) -> list[WeatherObservation]: ...


class OpenMeteoArchiveProvider:
    """Fetch daily Tmin from Open-Meteo's historical archive (ERA5-family)."""

    source = "open-meteo-archive"
    data_type = "historical_reanalysis"

    def __init__(
        self, *, timeout_seconds: float = 12.0, availability_delay_days: int = 5,
        recheck_days: int = 7, url: str = ARCHIVE_URL, api_key: str | None = None,
        session: object | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not 0 <= availability_delay_days <= 30:
            raise ValueError("availability_delay_days must be between 0 and 30")
        if not 0 <= recheck_days <= 30:
            raise ValueError("recheck_days must be between 0 and 30")
        if not url.startswith("https://"):
            raise ValueError("weather API URL must use HTTPS")
        self.timeout_seconds = timeout_seconds
        self.availability_delay_days = availability_delay_days
        self.recheck_days = recheck_days
        self.url = url
        self.api_key = api_key
        self.session = session or requests.Session()
        self._cache: dict[tuple[str, str, str], list[WeatherObservation]] = {}

    def fetch_daily_minimums(
        self, district: str, start: date, end: date
    ) -> list[WeatherObservation]:
        name = district.strip().lower()
        if end < start:
            raise ValueError("weather end date must be on or after start date")
        key = (name, start.isoformat(), end.isoformat())
        if key in self._cache:
            return list(self._cache[key])
        location = get_district(name)
        try:
            response = self.session.get(
                self.url,
                params={
                    "latitude": location["lat"],
                    "longitude": location["lon"],
                    "start_date": key[1],
                    "end_date": key[2],
                    "daily": "temperature_2m_min",
                    "timezone": "auto",
                    **({"apikey": self.api_key} if self.api_key else {}),
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError, TypeError) as error:
            message = str(error)
            if self.api_key:
                message = message.replace(self.api_key, "[REDACTED]")
            LOGGER.warning("Weather request failed for %s: %s", name, message)
            raise RuntimeError(f"weather data unavailable for {name}: {message}") from error
        if not isinstance(payload, dict):
            raise RuntimeError("weather response must be a JSON object")
        daily = payload.get("daily")
        if not isinstance(daily, dict):
            raise RuntimeError("weather response has no daily values")
        dates, values = daily.get("time"), daily.get("temperature_2m_min")
        if not isinstance(dates, list) or not isinstance(values, list) or len(dates) != len(values):
            raise RuntimeError("weather response has malformed daily date/temperature arrays")
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        daily_units = payload.get("daily_units")
        if not isinstance(daily_units, dict) or "temperature_2m_min" not in daily_units:
            raise RuntimeError("weather response has malformed daily unit metadata")
        unit = daily_units.get("temperature_2m_min", "°C")
        if not isinstance(unit, str) or unit not in {"°C", "°Celsius"}:
            raise RuntimeError(f"unsupported temperature unit from weather source: {unit!r}")
        provider_timezone = payload.get("timezone")
        if not isinstance(provider_timezone, str) or not provider_timezone.strip():
            raise RuntimeError("weather response is missing its local timezone")
        observations: list[WeatherObservation] = []
        seen: set[str] = set()
        for raw_date, raw_value in zip(dates, values):
            try:
                day = date.fromisoformat(str(raw_date))
            except ValueError as error:
                raise RuntimeError(f"invalid observation date from weather source: {raw_date!r}") from error
            if not start <= day <= end or day.isoformat() in seen:
                raise RuntimeError("weather response contains an out-of-range or duplicate date")
            seen.add(day.isoformat())
            if raw_value is None:
                continue
            try:
                temperature = float(raw_value)
            except (TypeError, ValueError) as error:
                raise RuntimeError(f"invalid Tmin value for {day}: {raw_value!r}") from error
            if not math.isfinite(temperature) or not -80 <= temperature <= 70:
                raise RuntimeError(f"Tmin value for {day} is outside the supported Celsius range")
            observations.append(WeatherObservation(
                date=day.isoformat(),
                tmin_c=temperature,
                source=self.source,
                data_type=self.data_type,
                retrieved_at=retrieved_at,
                provenance={
                    "provider": "Open-Meteo Archive API",
                    "endpoint": self.url,
                    "variable": "temperature_2m_min",
                    "unit": "°C",
                    "timezone": provider_timezone,
                    "latitude": payload.get("latitude", location["lat"]),
                    "longitude": payload.get("longitude", location["lon"]),
                    "data_type_note": "ERA5-family historical gridded reanalysis; not a verified station observation",
                },
            ))
        observations.sort(key=lambda item: item.date)
        self._cache[key] = observations
        return list(observations)


def configured_weather_provider() -> WeatherProvider:
    """Build the configured adapter; new verified providers implement WeatherProvider."""
    import os

    name = os.environ.get("FQ_WEATHER_PROVIDER", "open-meteo-archive").strip().lower()
    if name != "open-meteo-archive":
        raise ValueError(
            f"unsupported FQ_WEATHER_PROVIDER {name!r}; available provider: open-meteo-archive"
        )
    delay_text = os.environ.get("FQ_WEATHER_ARCHIVE_DELAY_DAYS", "5")
    try:
        delay_days = int(delay_text)
    except ValueError as error:
        raise ValueError("FQ_WEATHER_ARCHIVE_DELAY_DAYS must be an integer") from error
    timeout_text = os.environ.get("FQ_WEATHER_TIMEOUT_SECONDS", "12")
    try:
        timeout_seconds = float(timeout_text)
    except ValueError as error:
        raise ValueError("FQ_WEATHER_TIMEOUT_SECONDS must be numeric") from error
    recheck_text = os.environ.get("FQ_WEATHER_ARCHIVE_RECHECK_DAYS", "7")
    try:
        recheck_days = int(recheck_text)
    except ValueError as error:
        raise ValueError("FQ_WEATHER_ARCHIVE_RECHECK_DAYS must be an integer") from error
    return OpenMeteoArchiveProvider(
        availability_delay_days=delay_days, timeout_seconds=timeout_seconds,
        recheck_days=recheck_days,
        url=os.environ.get("FQ_OPEN_METEO_ARCHIVE_URL", ARCHIVE_URL),
        api_key=os.environ.get("FQ_OPEN_METEO_API_KEY") or None,
    )
