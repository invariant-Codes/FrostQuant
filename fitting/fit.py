"""Fit the seasonal OU process and splice a GPD onto its cold tail."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from frostquant.model import Params, design


@dataclass(frozen=True)
class FitReport:
    params: Params
    harmonic_bic: dict[int, float]
    trend_p_value: float
    selected_q: float
    exceedances: int
    residual_mean: float
    residual_sd: float


def _ols(y: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("Fitting design is rank deficient; check the date range")
    residuals = y - matrix @ coefficients
    rss = max(float(residuals @ residuals), np.finfo(float).tiny)
    return coefficients, residuals, rss


def _select_seasonal_mean(
    temperatures: np.ndarray, dates: np.ndarray
) -> tuple[np.ndarray, int, bool, dict[int, float], float]:
    candidates: list[tuple[float, int, bool, np.ndarray, float]] = []
    bics: dict[int, float] = {}
    for harmonics in (2, 3, 4):
        full_design = design(dates, harmonics=harmonics, trend=True)
        beta_full, residuals_full, rss_full = _ols(temperatures, full_design)
        bic_full = len(temperatures) * np.log(rss_full / len(temperatures)) + full_design.shape[1] * np.log(len(temperatures))
        bics[harmonics] = bic_full

        no_trend = design(dates, harmonics=harmonics, trend=False)
        beta_no_trend, residuals_no_trend, rss_no_trend = _ols(temperatures, no_trend)
        bic_no_trend = len(temperatures) * np.log(rss_no_trend / len(temperatures)) + no_trend.shape[1] * np.log(len(temperatures))

        # The trend's t statistic is estimated from the full OLS covariance.
        dof = len(temperatures) - full_design.shape[1]
        sigma2 = rss_full / max(dof, 1)
        covariance = sigma2 * np.linalg.pinv(full_design.T @ full_design)
        standard_error = float(np.sqrt(max(covariance[1, 1], 0.0)))
        t_value = beta_full[1] / standard_error if standard_error > 0 else 0.0
        p_value = float(2 * stats.t.sf(abs(t_value), max(dof, 1)))
        keep_trend = p_value < 0.05 and bic_full < bic_no_trend

        if keep_trend:
            candidates.append((bic_full, harmonics, True, beta_full, p_value))
        else:
            candidates.append((bic_no_trend, harmonics, False, beta_no_trend, p_value))

    bic, harmonics, keep_trend, beta, p_value = min(candidates, key=lambda item: item[0])
    bics[-1] = bic
    return beta, harmonics, keep_trend, bics, p_value


def _fit_tail(
    winter_residuals: np.ndarray,
    quantiles: tuple[float, ...] = (0.05, 0.07, 0.10, 0.12, 0.15),
) -> tuple[float, float, float, float, int]:
    cold = -winter_residuals
    estimates: list[tuple[float, float, float, float, int]] = []
    for q in quantiles:
        threshold = float(np.quantile(cold, 1.0 - q))
        excess = cold[cold > threshold] - threshold
        if len(excess) < 100:
            continue
        xi, _, beta_gpd = stats.genpareto.fit(excess, floc=0.0)
        xi = float(np.clip(xi, -0.2, 0.4))
        if not -0.2 < xi < 0.4:
            _, _, beta_gpd = stats.genpareto.fit(excess, f0=xi, floc=0.0)
        beta_gpd = float(beta_gpd)
        if np.isfinite(beta_gpd) and beta_gpd > 0:
            estimates.append((q, threshold, xi, beta_gpd, len(excess)))
    if not estimates:
        raise ValueError("Not enough winter cold-tail observations to fit a GPD (need at least 100)")

    # Prefer the highest threshold whose neighbouring shape and modified scale
    # remain stable. Fall back to q=0.10 if stability is not reached.
    stable: list[tuple[float, float, float, float, int]] = []
    for index, estimate in enumerate(estimates):
        q, threshold, xi, beta_gpd, count = estimate
        if index == 0 or index + 1 == len(estimates):
            continue
        previous, following = estimates[index - 1], estimates[index + 1]
        modified_scale = beta_gpd - xi * threshold
        previous_scale = previous[3] - previous[2] * previous[1]
        following_scale = following[3] - following[2] * following[1]
        if max(abs(xi - previous[2]), abs(xi - following[2]),
               abs(modified_scale - previous_scale), abs(modified_scale - following_scale)) <= 0.05:
            stable.append(estimate)
    choices = stable or estimates
    selected = min(choices, key=lambda item: (abs(item[0] - 0.10), item[0]))
    q, threshold, xi, beta_gpd, count = selected
    if not -0.2 <= xi <= 0.4:
        xi = float(np.clip(xi, -0.2, 0.4))
        _, _, beta_gpd = stats.genpareto.fit(cold[cold > threshold] - threshold, f0=xi, floc=0.0)
    tail_mass = float(np.mean(cold > threshold))
    return threshold, float(xi), float(beta_gpd), tail_mass, count


def fit_district(
    frame: pd.DataFrame,
    tail_quantiles: tuple[float, ...] = (0.05, 0.07, 0.10, 0.12, 0.15),
) -> FitReport:
    """Fit parameters from a date-indexed DataFrame with a ``tmin`` column."""
    if "tmin" not in frame:
        raise ValueError("frame must contain a 'tmin' column")
    clean = frame[["tmin"]].copy().dropna().sort_index()
    if len(clean) < 365 * 10:
        raise ValueError("At least ten years of daily temperatures are required")
    dates = clean.index.to_numpy(dtype="datetime64[D]")
    temperatures = clean["tmin"].to_numpy(dtype=float)
    if not np.isfinite(temperatures).all():
        raise ValueError("Temperatures must be finite")

    beta, harmonics, trend, bics, trend_p = _select_seasonal_mean(temperatures, dates)
    anomalies = temperatures - design(dates, harmonics, trend) @ beta
    phi = float(anomalies[:-1] @ anomalies[1:] / max(anomalies[:-1] @ anomalies[:-1], 1e-12))
    if not 0.0 < phi < 1.0:
        raise ValueError(f"Estimated OU phi={phi:.4f} is outside (0, 1); inspect data/model fit")

    innovations = anomalies[1:] - phi * anomalies[:-1]
    variance_design = design(dates[1:], harmonics=2, trend=False)
    variance_coefficients, _, _ = _ols(innovations**2, variance_design)
    variance_floor = 0.1 * float(np.mean(innovations**2))
    conditional_variance = np.maximum(variance_design @ variance_coefficients, variance_floor)
    standardized = innovations / np.sqrt(conditional_variance)

    innovation_dates = pd.DatetimeIndex(clean.index[1:])
    winter = innovation_dates.month.isin((11, 12, 1, 2))
    winter_residuals = standardized[winter]
    if len(winter_residuals) < 500:
        raise ValueError("Too few winter residuals to calibrate the cold tail")
    residual_mean = float(np.mean(winter_residuals))
    residual_sd = float(np.std(winter_residuals, ddof=1))
    if residual_sd <= 0:
        raise ValueError("Winter residuals have zero variance")
    winter_residuals = (winter_residuals - residual_mean) / residual_sd

    threshold, xi, beta_gpd, tail_mass, exceedances = _fit_tail(winter_residuals, tail_quantiles)
    body_grid = (np.arange(1000, dtype=float) + 0.5) / 1000
    body_quantiles = np.quantile(winter_residuals, body_grid)
    params = Params(
        beta=np.asarray(beta),
        variance_coefficients=np.asarray(variance_coefficients),
        phi=phi,
        variance_floor=variance_floor,
        harmonics=harmonics,
        threshold_u=threshold,
        xi=xi,
        beta_gpd=beta_gpd,
        tail_mass=tail_mass,
        body_quantiles=body_quantiles,
        trend=trend,
    )
    return FitReport(
        params=params,
        harmonic_bic=bics,
        trend_p_value=trend_p,
        selected_q=tail_mass,
        exceedances=exceedances,
        residual_mean=residual_mean,
        residual_sd=residual_sd,
    )
