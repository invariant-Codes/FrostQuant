"""Run the sample Rabi Shield natural-language quote through Strands/Ollama."""

from __future__ import annotations

import json
import sys
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from agent.quoter import make_agent, quote_summary  # noqa: E402


def main() -> int:
    prompt = (
        "Quote a ₹5,000 frost shield for Sikar from 1 January 2027 to "
        "20 January 2027 if temperatures drop below 2 °C for 2 nights."
    )
    trace: list[dict[str, object]] = []
    make_agent(trace)(prompt)
    if trace:
        print(quote_summary(trace[-1]))
        print("\nPricing tool output:")
        print(json.dumps(trace[-1], indent=2))
    else:
        print("\nThe model did not call the quote tool.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
