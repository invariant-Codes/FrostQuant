"""Download one public NOAA GHCN-Daily station record as flagged-filtered Tmin CSV."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path
import re

import pandas as pd
import requests


BASE_URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access"
STATION_PATTERN = re.compile(r"^[A-Z0-9]{11}$")


def fetch_station(station_id: str) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fetch a GHCND station, keep valid TMIN observations, and convert tenths °C."""
    station_id = station_id.strip().upper()
    if not STATION_PATTERN.fullmatch(station_id):
        raise ValueError("GHCN-Daily station IDs must be 11 uppercase letters/numbers")
    url = f"{BASE_URL}/{station_id}.csv"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text), low_memory=False)
    required = {"STATION", "DATE", "TMIN", "TMIN_ATTRIBUTES"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Station response is missing columns: {', '.join(sorted(required - set(frame.columns)))}")
    if not frame["STATION"].astype(str).eq(station_id).all():
        raise ValueError("The NOAA response contains a different station ID")

    qflag = frame["TMIN_ATTRIBUTES"].fillna("").astype(str).str.split(",", regex=False).str[1].fillna("").str.strip()
    tmin = pd.to_numeric(frame["TMIN"], errors="coerce")
    valid = qflag.eq("") & tmin.notna() & tmin.ne(-9999)
    selected = frame.loc[valid, ["DATE", "STATION"]].copy()
    selected["date"] = pd.to_datetime(selected.pop("DATE"), errors="coerce")
    selected["tmin_c"] = tmin.loc[valid].to_numpy(dtype=float) / 10.0
    selected["station_id"] = selected.pop("STATION")
    selected = selected.dropna(subset=["date"])
    selected = selected[["date", "tmin_c", "station_id"]].sort_values("date")
    if selected.empty:
        raise ValueError(f"No quality-flag-passing TMIN values found for {station_id}")
    metadata: dict[str, object] = {
        "station_id": station_id,
        "source_url": url,
        "latitude": float(frame["LATITUDE"].dropna().iloc[0]) if "LATITUDE" in frame and frame["LATITUDE"].notna().any() else None,
        "longitude": float(frame["LONGITUDE"].dropna().iloc[0]) if "LONGITUDE" in frame and frame["LONGITUDE"].notna().any() else None,
        "elevation_m": float(frame["ELEVATION"].dropna().iloc[0]) if "ELEVATION" in frame and frame["ELEVATION"].notna().any() else None,
        "name": str(frame["NAME"].dropna().iloc[0]) if "NAME" in frame and frame["NAME"].notna().any() else "",
        "first_valid_date": selected["date"].min().date().isoformat(),
        "last_valid_date": selected["date"].max().date().isoformat(),
        "valid_tmin_days": int(len(selected)),
        "quality_flag_policy": "Only blank GHCN quality flags retained; missing values removed.",
    }
    selected["date"] = selected["date"].dt.strftime("%Y-%m-%d")
    selected["source"] = "NOAA GHCN-Daily"
    return selected, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station_id", help="11-character GHCN-Daily station ID")
    parser.add_argument("--out", type=Path, required=True, help="Destination CSV path")
    args = parser.parse_args()
    data, metadata = fetch_station(args.station_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    metadata_path = args.out.with_suffix(".metadata.json")
    metadata_path.write_text(pd.Series(metadata).to_json(indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(data):,} valid Tmin observations to {args.out}")
    print(f"Station: {metadata['name']} ({metadata['station_id']}) · {metadata['first_valid_date']} to {metadata['last_valid_date']}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
