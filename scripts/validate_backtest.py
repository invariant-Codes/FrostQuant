"""Run a rolling-origin winter contract backtest on cached daily Tmin data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fitting.data import history  # noqa: E402
from fitting.validation import score_forecasts, walk_forward_backtest  # noqa: E402
from frostquant.districts import DISTRICTS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--districts", nargs="+", choices=sorted(DISTRICTS), default=sorted(DISTRICTS))
    parser.add_argument("--first-season", type=int, default=2016)
    parser.add_argument("--last-season", type=int, default=2025)
    parser.add_argument("--paths", type=int, default=4000, help="Even number of simulation paths per window")
    args = parser.parse_args()

    all_forecasts = []
    for district in args.districts:
        frame = history(district)
        preset = DISTRICTS[district]
        print(f"Backtesting {district.title()} seasons {args.first_season}–{args.last_season}...", flush=True)
        all_forecasts.append(walk_forward_backtest(
            frame,
            district,
            float(preset["t_star"]),
            int(preset["consecutive_nights"]),
            paths=args.paths,
            first_season=args.first_season,
            last_season=args.last_season,
        ))

    forecasts = pd.concat(all_forecasts, ignore_index=True)
    summary, reliability = score_forecasts(forecasts)
    output = ROOT / "data" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(output / "walk_forward_forecasts.csv", index=False)
    summary.to_csv(output / "walk_forward_summary.csv", index=False)
    reliability.to_csv(output / "walk_forward_reliability.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved forecast details and scores to {output.relative_to(ROOT)}")
    print("These scores compare forecasts with the same gridded reanalysis proxy used for fitting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
