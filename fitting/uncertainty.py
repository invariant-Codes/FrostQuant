"""Winter-block bootstrap for fitted cold-tail quote sensitivity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from frostquant.contracts import price
from frostquant.model import Params
from fitting.fit import _fit_tail


def winter_residual_blocks(frame: pd.DataFrame, params: Params) -> dict[int, np.ndarray]:
    """Recover standardized winter OU innovations grouped into Nov–Feb seasons."""
    if "tmin" not in frame:
        raise ValueError("frame must contain a 'tmin' column")
    clean = frame[["tmin"]].copy().dropna().sort_index()
    if len(clean) < 365 * 10:
        raise ValueError("At least ten years of daily temperatures are required")
    dates = clean.index.to_numpy(dtype="datetime64[D]")
    temperatures = pd.to_numeric(clean["tmin"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(temperatures).all():
        raise ValueError("Temperatures must be finite")
    anomalies = temperatures - params.theta(dates)
    innovations = anomalies[1:] - params.phi * anomalies[:-1]
    standard_deviation = params.step_sd(dates[1:])
    standardized = innovations / standard_deviation
    innovation_dates = clean.index[1:]
    winter_mask = innovation_dates.month.isin((11, 12, 1, 2))
    winter_values = standardized[winter_mask]
    if len(winter_values) < 500:
        raise ValueError("Too few winter innovations are available for bootstrap")
    winter_values = (winter_values - winter_values.mean()) / winter_values.std(ddof=1)
    selected_dates = innovation_dates[winter_mask]
    season_years = selected_dates.year + (selected_dates.month >= 11).astype(int)
    return {
        int(year): winter_values[season_years == year]
        for year in np.unique(season_years)
    }


def bootstrap_quote_probability(
    frame: pd.DataFrame,
    params: Params,
    start: str,
    end: str,
    threshold_c: float,
    consecutive_nights: int,
    paths: int = 4000,
    replicates: int = 200,
    seed: int = 0,
) -> dict[str, float | int]:
    """Refit the empirical/GPD cold tail over resampled winter-year blocks.

    Seasonal mean, OU persistence and variance are held fixed. The interval
    therefore measures fitted innovation-tail uncertainty conditional on
    those dynamics. Common seeds make each bootstrap quote use the same Monte
    Carlo uniforms to reduce noise in differences between fits; the full-fit
    Monte Carlo standard error is returned separately.
    """
    if isinstance(replicates, bool) or replicates < 50:
        raise ValueError("at least 50 bootstrap replicates are required")
    if paths < 1000 or paths % 2:
        raise ValueError("paths must be an even integer of at least 1,000")
    blocks = winter_residual_blocks(frame, params)
    years = np.array(sorted(blocks), dtype=int)
    if len(years) < 10:
        raise ValueError("at least ten winter seasons are required for block bootstrap")
    baseline = price(params, start, end, threshold_c, consecutive_nights, paths=paths, seed=seed)
    rng = np.random.default_rng(seed)
    grid = (np.arange(len(params.body_quantiles), dtype=float) + 0.5) / len(params.body_quantiles)
    estimates: list[float] = []
    for _ in range(replicates):
        selected_years = rng.choice(years, size=len(years), replace=True)
        sample = np.concatenate([blocks[int(year)] for year in selected_years])
        sample_sd = float(sample.std(ddof=1))
        if sample_sd <= 0.0 or not np.isfinite(sample_sd):
            continue
        sample = (sample - sample.mean()) / sample_sd
        threshold_u, xi, beta_gpd, tail_mass, _ = _fit_tail(sample)
        boot_params = replace(
            params,
            threshold_u=threshold_u,
            xi=xi,
            beta_gpd=beta_gpd,
            tail_mass=tail_mass,
            body_quantiles=np.quantile(sample, grid),
        )
        quote = price(
            boot_params, start, end, threshold_c, consecutive_nights,
            paths=paths, seed=seed,
        )
        estimates.append(float(quote["probability"]))
    if len(estimates) < replicates * 0.9:
        raise ValueError("too many bootstrap samples had invalid winter-residual scale")
    values = np.asarray(estimates, dtype=float)
    low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
    return {
        "baseline_probability": float(baseline["probability"]),
        "bootstrap_mean": float(values.mean()),
        "bootstrap_median": float(median),
        "ci_low": float(low),
        "ci_high": float(high),
        "replicates": replicates,
        "paths_per_replicate": paths,
        "winter_seasons": int(len(years)),
        "monte_carlo_se": float(baseline["standard_error"]),
    }
