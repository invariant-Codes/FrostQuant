"""Quote service shared by the local UI and Strands agent tool."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path

from . import risk
from .contracts import price, window
from .districts import get_district
from .model import Params


PARAM_DIR = Path(__file__).resolve().parent / "params"
MODEL_VERSION = "local-v1"


def quote_contract(
    district: str,
    start: str,
    end: str,
    threshold_c: float,
    consecutive_nights: int,
    sum_insured: float,
    paths: int = 20_000,
    loading: float = risk.DEFAULT_RISK_LOADING,
    expense_ratio: float = risk.DEFAULT_EXPENSE_RATIO,
) -> dict[str, object]:
    """Validate terms and return an actuarial Monte Carlo quote."""
    name = district.strip().lower()
    preset = get_district(name)
    start_day = date.fromisoformat(start)
    end_day = date.fromisoformat(end)
    if end_day < start_day:
        raise ValueError("end date must be on or after start date")
    duration = (end_day - start_day).days + 1
    if duration > 90:
        raise ValueError("contract window cannot exceed 90 days")
    if isinstance(consecutive_nights, bool) or int(consecutive_nights) != consecutive_nights:
        raise ValueError("consecutive nights must be a whole number")
    if consecutive_nights < 1 or consecutive_nights > duration:
        raise ValueError("consecutive nights must fit inside the contract window")
    if not math.isfinite(float(threshold_c)) or not -20.0 <= float(threshold_c) <= 20.0:
        raise ValueError("threshold must be between -20 °C and 20 °C")
    if not math.isfinite(float(sum_insured)) or not 1000.0 <= float(sum_insured) <= 100000.0:
        raise ValueError("sum insured must be between ₹1,000 and ₹100,000")
    if not math.isfinite(float(loading)) or not 0.0 <= float(loading) <= 0.50:
        raise ValueError("volatility loading must be between 0% and 50%")
    if not math.isfinite(float(expense_ratio)) or not 0.0 <= float(expense_ratio) <= 0.30:
        raise ValueError("expense allowance must be between 0% and 30%")

    parameter_path = PARAM_DIR / f"{name}.json"
    if not parameter_path.exists():
        raise ValueError(f"Model parameters are not fitted for {name}; run scripts/fit_all.py first")
    params = Params.load(parameter_path)
    # Validate date range / spinup generation before running Monte Carlo.
    window(start_day, end_day)
    estimate = price(
        params,
        start_day,
        end_day,
        float(threshold_c),
        int(consecutive_nights),
        paths=paths,
    )
    premium = risk.premium(float(estimate["probability"]), float(sum_insured), loading, expense_ratio)
    return {
        "district": name,
        "crop": preset["crop"],
        "state": preset["state"],
        "start": start_day.isoformat(),
        "end": end_day.isoformat(),
        "threshold_c": float(threshold_c),
        "consecutive_nights": int(consecutive_nights),
        "sum_insured": float(sum_insured),
        "risk_loading_rate": float(loading),
        "expense_ratio": float(expense_ratio),
        **estimate,
        **premium,
        "model_version": MODEL_VERSION,
    }


def threshold_sensitivity(
    district: str,
    start: str,
    end: str,
    threshold_c: float,
    consecutive_nights: int,
    sum_insured: float,
    loading: float = risk.DEFAULT_RISK_LOADING,
    expense_ratio: float = risk.DEFAULT_EXPENSE_RATIO,
    paths: int = 4_000,
) -> list[dict[str, float]]:
    """Reprice nearby thresholds with common seeded paths for a stable comparison."""
    offsets = (-1.0, -0.5, 0.0, 0.5, 1.0)
    rows: list[dict[str, float]] = []
    for offset in offsets:
        threshold = float(threshold_c) + offset
        if not -20.0 <= threshold <= 20.0:
            continue
        result = quote_contract(
            district, start, end, threshold, consecutive_nights, sum_insured,
            paths=paths, loading=loading, expense_ratio=expense_ratio,
        )
        rows.append({
            "threshold_c": threshold,
            "probability": float(result["probability"]),
            "standard_error": float(result["standard_error"]),
            "gross_premium": float(result["gross_premium"]),
        })
    return rows

