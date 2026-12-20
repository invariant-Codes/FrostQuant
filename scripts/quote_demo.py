"""Print a local quote for the demo contract or overridden terms."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from frostquant.quotes import quote_contract  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Price a Rabi Shield demo contract")
    parser.add_argument("--district", default="sikar")
    parser.add_argument("--start", default="2027-01-01")
    parser.add_argument("--end", default="2027-01-20")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--nights", type=int, default=2)
    parser.add_argument("--sum-insured", type=float, default=5000.0)
    parser.add_argument("--paths", type=int, default=20000)
    args = parser.parse_args()
    quote = quote_contract(
        district=args.district,
        start=args.start,
        end=args.end,
        threshold_c=args.threshold,
        consecutive_nights=args.nights,
        sum_insured=args.sum_insured,
        paths=args.paths,
    )
    print(json.dumps(quote, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
