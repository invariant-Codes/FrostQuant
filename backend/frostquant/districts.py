"""Demo districts and their initial contract presets.

The threshold values are starting points for a demo. They are not agronomic
recommendations; calibrate them against the selected historical window.
"""

from typing import TypedDict


DATA_START = "1996-01-01"
DATA_END = "2026-12-10"


class District(TypedDict):
    state: str
    lat: float
    lon: float
    crop: str
    t_star: float
    consecutive_nights: int


DISTRICTS: dict[str, District] = {
    "sikar": {
        "state": "Rajasthan",
        "lat": 27.6094,
        "lon": 75.1399,
        "crop": "Mustard",
        "t_star": 2.0,
        "consecutive_nights": 2,
    },
    "churu": {
        "state": "Rajasthan",
        "lat": 28.2970,
        "lon": 74.9646,
        "crop": "Cumin",
        "t_star": 2.5,
        "consecutive_nights": 2,
    },
    "agra": {
        "state": "Uttar Pradesh",
        "lat": 27.1767,
        "lon": 78.0081,
        "crop": "Potato",
        "t_star": 3.5,
        "consecutive_nights": 2,
    },
    "bathinda": {
        "state": "Punjab",
        "lat": 30.2110,
        "lon": 74.9455,
        "crop": "Mustard",
        "t_star": 2.0,
        "consecutive_nights": 2,
    },
    "hisar": {
        "state": "Haryana",
        "lat": 29.1492,
        "lon": 75.7217,
        "crop": "Mustard",
        "t_star": 2.0,
        "consecutive_nights": 2,
    },
}


def get_district(name: str) -> District:
    """Return a district preset with a clear error for unknown names."""
    try:
        return DISTRICTS[name.strip().lower()]
    except KeyError as exc:
        choices = ", ".join(sorted(DISTRICTS))
        raise ValueError(f"Unknown district {name!r}. Choose one of: {choices}.") from exc

