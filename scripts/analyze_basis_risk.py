"""Compare cached Open-Meteo grid Tmin with an independent station CSV."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fitting.validation import compare_station_basis_risk  # noqa: E402
from frostquant.districts import DISTRICTS, get_district  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("district", choices=sorted(DISTRICTS))
    parser.add_argument("station_csv", type=Path)
    parser.add_argument("--threshold", type=float, help="Default: district frost trigger threshold")
    parser.add_argument("--nights", type=int, help="Default: district consecutive-night trigger")
    args = parser.parse_args()

    cache = ROOT / "data" / "cache" / f"{args.district}.json"
    if not cache.exists():
        raise SystemExit(f"Grid history is not cached: {cache}")
    payload = json.loads(cache.read_text(encoding="utf-8"))
    daily = payload["daily"]
    grid = pd.Series(daily["temperature_2m_min"], index=pd.to_datetime(daily["time"]))
    station = pd.read_csv(args.station_csv)
    preset = get_district(args.district)
    threshold = args.threshold if args.threshold is not None else float(preset["t_star"])
    nights = args.nights if args.nights is not None else int(preset["consecutive_nights"])
    summary, windows = compare_station_basis_risk(grid, station, threshold, nights)

    metadata_path = args.station_csv.with_suffix(".metadata.json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("latitude") is not None and metadata.get("longitude") is not None:
            lat1, lon1 = math.radians(float(preset["lat"])), math.radians(float(preset["lon"]))
            lat2, lon2 = math.radians(float(metadata["latitude"])), math.radians(float(metadata["longitude"]))
            a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
            summary["station_distance_from_district_center_km"] = 6371 * 2 * math.asin(math.sqrt(a))
        print(f"Station: {metadata.get('name')} ({metadata.get('station_id')}) · {metadata.get('source_url')}")
    print(f"Trigger: below {threshold:g} °C for {nights} consecutive nights")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    if not windows.empty:
        output = ROOT / "data" / "validation" / f"{args.district}_station_windows.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        windows.to_csv(output, index=False)
        print(f"Window-level comparison: {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
