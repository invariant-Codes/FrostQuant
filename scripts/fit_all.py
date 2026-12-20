"""Fetch/calculate parameter snapshots for the configured districts.

Run from the project root with:
    .venv/Scripts/python scripts/fit_all.py
Add ``--refresh`` to fetch a new Open-Meteo history snapshot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fitting.data import history  # noqa: E402
from fitting.fit import fit_district  # noqa: E402
from frostquant.districts import DISTRICTS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit Rabi Shield model parameters")
    parser.add_argument(
        "--districts",
        nargs="+",
        choices=sorted(DISTRICTS),
        default=list(DISTRICTS),
        help="Districts to fit (default: all configured districts)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch fresh historical data instead of using the local cache",
    )
    args = parser.parse_args()

    output_dir = ROOT / "backend" / "frostquant" / "params"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.districts:
        report = fit_district(history(name, refresh=args.refresh))
        destination = output_dir / f"{name}.json"
        report.params.save(destination)
        print(
            f"{name}: phi={report.params.phi:.3f} "
            f"kappa={report.params.kappa:.3f}/day "
            f"xi={report.params.xi:.3f} "
            f"tail_mass={report.params.tail_mass:.3f} "
            f"exceedances={report.exceedances} "
            f"trend={'on' if report.params.trend else 'off'}"
        )
        print(f"  saved {destination.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
