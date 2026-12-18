"""Out-of-sample model checks and reanalysis-to-station basis-risk metrics."""

from __future__ import annotations

from datetime import date, timedelta
import hashlib
import math

import numpy as np
import pandas as pd

from fitting.fit import fit_district
from frostquant.contracts import price


WINDOW_DAYS = 20
WINDOW_STARTS = ((11, 1), (11, 21), (12, 11), (12, 31), (1, 20), (2, 9))


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial event rate."""
    from scipy.stats import norm

    if (
        isinstance(successes, bool) or isinstance(trials, bool)
        or int(successes) != successes or int(trials) != trials
        or not 0 <= successes <= trials
    ):
        raise ValueError("successes and trials must be integers with 0 <= successes <= trials")
    if trials == 0:
        raise ValueError("trials must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    z = float(norm.ppf(0.5 + confidence / 2.0))
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def _observed_trigger(frame: pd.DataFrame, start: date, days: int, threshold: float, nights: int) -> int | None:
    end = start + timedelta(days=days - 1)
    expected = pd.date_range(start, end, freq="D")
    values = frame.reindex(expected)["tmin"]
    if values.isna().any():
        return None
    below = values.to_numpy() < threshold
    run = 0
    for is_cold in below:
        run = run + 1 if is_cold else 0
        if run >= nights:
            return 1
    return 0


def _seed(district: str, start: date) -> int:
    digest = hashlib.sha256(f"{district}:{start.isoformat()}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def walk_forward_backtest(
    frame: pd.DataFrame,
    district: str,
    threshold_c: float,
    consecutive_nights: int = 2,
    paths: int = 4000,
    first_season: int = 2016,
    last_season: int = 2025,
) -> pd.DataFrame:
    """Forecast fixed 20-day winter windows using data available before each winter.

    Windows advance in non-overlapping 20-day steps. Forecast probabilities are
    evaluated against the same gridded reanalysis series used for fitting; this
    measures temporal generalization, not station/field accuracy.
    """
    clean = frame[["tmin"]].dropna().sort_index().copy()
    if paths < 2 or paths % 2:
        raise ValueError("paths must be an even integer of at least two")
    if last_season < first_season:
        raise ValueError("last_season must be on or after first_season")

    rows: list[dict[str, object]] = []
    for season in range(first_season, last_season + 1):
        forecast_origin = pd.Timestamp(season, 11, 1)
        training = clean.loc[clean.index < forecast_origin]
        report = fit_district(training)
        starts = [date(season, month, day) if month >= 11 else date(season + 1, month, day)
                  for month, day in WINDOW_STARTS]
        for start in starts:
            observed = _observed_trigger(clean, start, WINDOW_DAYS, threshold_c, consecutive_nights)
            if observed is None:
                continue
            estimate = price(
                report.params,
                start,
                start + timedelta(days=WINDOW_DAYS - 1),
                threshold_c,
                consecutive_nights,
                paths=paths,
                seed=_seed(district, start),
            )
            historical_outcomes: list[int] = []
            for prior_season in range(clean.index.min().year, start.year):
                try:
                    prior_start = date(prior_season, start.month, start.day)
                except ValueError:  # Handles a Feb 29 start if the schedule changes.
                    continue
                result = _observed_trigger(clean.loc[clean.index < forecast_origin], prior_start,
                                           WINDOW_DAYS, threshold_c, consecutive_nights)
                if result is not None:
                    historical_outcomes.append(result)
            baseline = float(np.mean(historical_outcomes)) if historical_outcomes else float("nan")
            rows.append({
                "district": district,
                "season": season,
                "start": start.isoformat(),
                "end": (start + timedelta(days=WINDOW_DAYS - 1)).isoformat(),
                "threshold_c": float(threshold_c),
                "consecutive_nights": int(consecutive_nights),
                "forecast_probability": float(estimate["probability"]),
                "monte_carlo_se": float(estimate["standard_error"]),
                "climatology_probability": baseline,
                "observed_trigger": observed,
                "paths": paths,
                "training_end": training.index.max().date().isoformat(),
                "training_days": len(training),
            })
    return pd.DataFrame(rows)


def score_forecasts(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return district/overall Brier scores and equal-count reliability bins."""
    if forecasts.empty:
        raise ValueError("No complete out-of-sample forecast windows were produced")
    score_rows: list[dict[str, object]] = []
    for district, subset in [*forecasts.groupby("district"), ("All districts", forecasts)]:
        actual = subset["observed_trigger"].to_numpy(dtype=float)
        predicted = subset["forecast_probability"].to_numpy(dtype=float)
        baseline = subset["climatology_probability"].to_numpy(dtype=float)
        valid_base = np.isfinite(baseline)
        brier = float(np.mean((predicted - actual) ** 2))
        base_brier = float(np.mean((baseline[valid_base] - actual[valid_base]) ** 2)) if valid_base.any() else float("nan")
        clipped = np.clip(predicted, 1e-6, 1 - 1e-6)
        log_loss = float(-np.mean(actual * np.log(clipped) + (1 - actual) * np.log(1 - clipped)))
        event_ci_low, event_ci_high = wilson_interval(int(actual.sum()), len(actual))
        score_rows.append({
            "district": district,
            "windows": len(subset),
            "trigger_count": int(actual.sum()),
            "observed_rate": float(np.mean(actual)),
            "observed_rate_ci_low": event_ci_low,
            "observed_rate_ci_high": event_ci_high,
            "mean_forecast_probability": float(np.mean(predicted)),
            "brier_score": brier,
            "climatology_brier_score": base_brier,
            "brier_skill_score": float(1 - brier / base_brier) if base_brier > 0 else float("nan"),
            "log_loss": log_loss,
            "mean_mc_se": float(subset["monte_carlo_se"].mean()),
        })

    reliability_rows: list[dict[str, object]] = []
    for district, subset in [*forecasts.groupby("district"), ("All districts", forecasts)]:
        bins = min(5, len(subset))
        labels = pd.qcut(subset["forecast_probability"].rank(method="first"), bins, labels=False)
        for bin_id in sorted(labels.unique()):
            group = subset.loc[labels == bin_id]
            reliability_rows.append({
                "district": district,
                "bin": int(bin_id) + 1,
                "windows": len(group),
                "mean_forecast_probability": float(group["forecast_probability"].mean()),
                "observed_rate": float(group["observed_trigger"].mean()),
            })
    return pd.DataFrame(score_rows), pd.DataFrame(reliability_rows)


def compare_station_basis_risk(
    grid: pd.Series,
    station: pd.DataFrame,
    threshold_c: float,
    consecutive_nights: int = 2,
    window_days: int = WINDOW_DAYS,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Compare collocated daily grid Tmin with a station CSV (date, tmin_c).

    Pairing is exact-date only. The returned event disagreement counts use
    complete, consecutive, non-overlapping windows so missing station data are
    not silently filled or treated as non-events.
    """
    if not {"date", "tmin_c"}.issubset(station.columns):
        raise ValueError("Station CSV must contain date and tmin_c columns")
    obs = station[["date", "tmin_c"]].copy()
    obs["date"] = pd.to_datetime(obs["date"], errors="coerce").dt.normalize()
    obs["tmin_c"] = pd.to_numeric(obs["tmin_c"], errors="coerce")
    obs = obs.dropna().set_index("date").sort_index()
    if obs.index.has_duplicates:
        raise ValueError("Station CSV contains duplicate dates; select one station and deduplicate first")
    grid_series = pd.Series(grid.to_numpy(dtype=float), index=pd.to_datetime(grid.index).normalize(), name="grid_tmin_c")
    if grid_series.index.has_duplicates:
        raise ValueError("Grid data contains duplicate dates")
    paired = pd.concat([grid_series, obs["tmin_c"].rename("station_tmin_c")], axis=1, join="inner").dropna()
    if paired.empty:
        raise ValueError("No matching dates between grid and station data")
    difference = paired["grid_tmin_c"] - paired["station_tmin_c"]
    paired["grid_below_trigger"] = paired["grid_tmin_c"] < threshold_c
    paired["station_below_trigger"] = paired["station_tmin_c"] < threshold_c
    paired["daily_classification_disagrees"] = paired["grid_below_trigger"] != paired["station_below_trigger"]

    aligned = paired.asfreq("D")
    blocks: list[dict[str, object]] = []
    dates = aligned.index
    if len(dates):
        for season in range(dates.min().year - 1, dates.max().year + 1):
            for month, day in WINDOW_STARTS:
                start_date = date(season, month, day) if month >= 11 else date(season + 1, month, day)
                start = pd.Timestamp(start_date)
                end = start + pd.Timedelta(days=window_days - 1)
                if start < dates.min() or end > dates.max():
                    continue
                block = aligned.loc[start:end]
                if len(block) == window_days and block.notna().all().all():
                    def hit(column: str) -> bool:
                        below = block[column].to_numpy() < threshold_c
                        run = 0
                        for cold in below:
                            run = run + 1 if cold else 0
                            if run >= consecutive_nights:
                                return True
                        return False
                    grid_hit, station_hit = hit("grid_tmin_c"), hit("station_tmin_c")
                    blocks.append({"start": start.date().isoformat(), "end": end.date().isoformat(),
                                   "grid_trigger": grid_hit, "station_trigger": station_hit,
                                   "trigger_disagrees": grid_hit != station_hit})
    cold_season = paired.index.month.isin((11, 12, 1, 2))
    cold_difference = difference.loc[cold_season]
    summary: dict[str, float | int] = {
        "matched_days": int(len(paired)),
        "bias_grid_minus_station_c": float(difference.mean()),
        "mae_c": float(difference.abs().mean()),
        "rmse_c": float(np.sqrt(np.mean(difference.to_numpy() ** 2))),
        "daily_trigger_disagreement_rate": float(paired["daily_classification_disagrees"].mean()),
        "cold_season_days": int(cold_season.sum()),
        "cold_season_daily_trigger_disagreement_rate": float(paired.loc[cold_season, "daily_classification_disagrees"].mean()) if cold_season.any() else float("nan"),
        "cold_season_bias_grid_minus_station_c": float(cold_difference.mean()) if cold_season.any() else float("nan"),
        "cold_season_mae_c": float(cold_difference.abs().mean()) if cold_season.any() else float("nan"),
        "complete_contract_windows": int(len(blocks)),
        "contract_trigger_disagreement_rate": float(np.mean([b["trigger_disagrees"] for b in blocks])) if blocks else float("nan"),
    }
    return summary, pd.DataFrame(blocks)
