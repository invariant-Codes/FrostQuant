"""Fetch and cache daily minimum temperature from Open-Meteo Archive."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pandas as pd
import requests

from frostquant.districts import DATA_END, DATA_START, get_district


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"
TIMEZONE = "Asia/Kolkata"


def _cache_path(district: str) -> Path:
    return CACHE_DIR / f"{district.lower()}.json"


def _request_history(district: str, retries: int = 5) -> dict[str, Any]:
    preset = get_district(district)
    params = {
        "latitude": preset["lat"],
        "longitude": preset["lon"],
        "start_date": DATA_START,
        "end_date": DATA_END,
        "daily": "temperature_2m_min",
        "timezone": TIMEZONE,
    }
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=45)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"Could not retrieve Open-Meteo history for {district}: {last_error}")


def _series(payload: dict[str, Any], district: str) -> pd.DataFrame:
    daily = payload.get("daily", {})
    dates = daily.get("time")
    values = daily.get("temperature_2m_min")
    if not isinstance(dates, list) or not isinstance(values, list) or len(dates) != len(values):
        raise ValueError(f"Open-Meteo response for {district} has no aligned daily Tmin data")
    frame = pd.DataFrame({"tmin": values}, index=pd.to_datetime(dates, errors="coerce"))
    frame.index.name = "date"
    frame = frame[~frame.index.isna()].sort_index()
    frame["tmin"] = pd.to_numeric(frame["tmin"], errors="coerce")
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.replace([float("inf"), float("-inf")], float("nan"))
    frame["tmin"] = frame["tmin"].interpolate(limit=3, limit_area="inside")
    frame = frame.dropna(subset=["tmin"])
    if frame.empty:
        raise ValueError(f"Open-Meteo response for {district} contains no usable temperatures")
    return frame.astype({"tmin": float})


def history(district: str, refresh: bool = False) -> pd.DataFrame:
    """Return cached/fetched daily Tmin as a DataFrame indexed by date.

    The cache avoids repeated requests and makes fitting reproducible. Pass
    ``refresh=True`` only when intentionally updating the historical snapshot.
    """
    name = district.strip().lower()
    get_district(name)  # fail fast before making a request
    path = _cache_path(name)
    if path.exists() and not refresh:
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = _request_history(name)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return _series(payload, name)

