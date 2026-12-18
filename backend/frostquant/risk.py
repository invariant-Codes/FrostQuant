"""Transparent single-policy premium and tail-risk calculations."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata, t as student_t


DEFAULT_RISK_LOADING = 0.15
DEFAULT_EXPENSE_RATIO = 0.10


def premium(
    probability: float,
    sum_insured: float,
    loading: float = DEFAULT_RISK_LOADING,
    expense_ratio: float = DEFAULT_EXPENSE_RATIO,
    confidence: float = 0.99,
) -> dict[str, float]:
    """Price a binary payout with a volatility loading and expense ratio."""
    p = float(probability)
    insured = float(sum_insured)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("probability must be between zero and one")
    if not math.isfinite(insured) or insured <= 0:
        raise ValueError("sum_insured must be finite and positive")
    if not math.isfinite(loading) or not math.isfinite(expense_ratio) or loading < 0 or not 0.0 <= expense_ratio < 1.0:
        raise ValueError("loading must be non-negative and expense_ratio in [0, 1)")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")

    expected_loss = insured * p
    loss_sd = insured * math.sqrt(p * (1.0 - p))
    risk_loading = loading * loss_sd
    gross = (expected_loss + risk_loading) / (1.0 - expense_ratio)
    cvar_single = insured * min(1.0, p / (1.0 - confidence))
    return {
        "expected_loss": expected_loss,
        "loss_standard_deviation": loss_sd,
        "risk_loading": risk_loading,
        "gross_premium": gross,
        "single_policy_cvar": cvar_single,
    }


def value_at_risk(losses: np.ndarray, confidence: float = 0.99) -> tuple[float, float]:
    """Return empirical VaR and CVaR for a vector of portfolio losses."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("losses must be a non-empty finite one-dimensional array")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    var = float(np.quantile(values, confidence))
    cvar = var + float(np.maximum(values - var, 0.0).mean()) / (1.0 - confidence)
    return var, cvar


def repair_correlation(matrix: np.ndarray, eigen_floor: float = 1e-8) -> np.ndarray:
    """Symmetrize and project a rank-correlation estimate to a valid correlation matrix."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("correlation must be a finite square matrix")
    if not 0.0 < eigen_floor < 1.0:
        raise ValueError("eigen_floor must be between zero and one")
    values = (values + values.T) / 2.0
    np.fill_diagonal(values, 1.0)
    eigenvalues, eigenvectors = np.linalg.eigh(values)
    projected = (eigenvectors * np.maximum(eigenvalues, eigen_floor)) @ eigenvectors.T
    scale = np.sqrt(np.diag(projected))
    projected = projected / np.outer(scale, scale)
    np.fill_diagonal(projected, 1.0)
    return projected


def gaussian_copula_correlation(spearman: np.ndarray) -> np.ndarray:
    """Convert a Spearman matrix to Gaussian-copula latent correlations."""
    values = np.asarray(spearman, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Spearman correlation must be a finite square matrix")
    if np.any(values < -1.0) or np.any(values > 1.0):
        raise ValueError("Spearman correlations must be in [-1, 1]")
    return repair_correlation(2.0 * np.sin(np.pi * values / 6.0))


def _aligned_winter_innovations(
    histories: dict[str, object], params_by_district: dict[str, object]
):
    import pandas as pd

    names = [name for name in histories if name in params_by_district]
    if len(names) < 2:
        raise ValueError("at least two districts with histories and fitted parameters are required")
    residuals: dict[str, pd.Series] = {}
    for name in names:
        frame = histories[name]
        params = params_by_district[name]
        values = pd.to_numeric(frame["tmin"], errors="coerce").dropna()
        dates = values.index.to_numpy(dtype="datetime64[D]")
        temperatures = values.to_numpy(dtype=float)
        anomalies = temperatures - params.theta(dates)
        innovations = anomalies[1:] - float(params.phi) * anomalies[:-1]
        innovation_dates = values.index[1:]
        sd = params.step_sd(dates[1:])
        standardized = innovations / sd
        winter_mask = innovation_dates.month.isin((11, 12, 1, 2))
        residuals[name] = pd.Series(standardized[winter_mask], index=innovation_dates[winter_mask])
    aligned = pd.concat(residuals, axis=1, join="inner").dropna()
    if len(aligned) < 100:
        raise ValueError("fewer than 100 aligned winter residual days are available")
    return names, aligned


def estimate_weather_correlation(
    histories: dict[str, object], params_by_district: dict[str, object]
) -> tuple[list[str], np.ndarray, int]:
    """Estimate winter innovation dependence from aligned daily Tmin histories.

    Each history must be a date-indexed frame with a ``tmin`` column; each
    parameter object must implement ``theta`` and ``step_sd`` and expose ``phi``.
    """
    names, aligned = _aligned_winter_innovations(histories, params_by_district)
    spearman = aligned.rank(method="average").corr().to_numpy(dtype=float)
    return names, gaussian_copula_correlation(spearman), int(len(aligned))


def bootstrap_weather_correlation(
    histories: dict[str, object],
    params_by_district: dict[str, object],
    replicates: int = 500,
    seed: int = 0,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Block-bootstrap winter-season years for pairwise dependence intervals.

    Whole Nov–Feb season blocks are sampled with replacement to retain within-
    season serial dependence. Returned intervals cover historical sampling
    uncertainty in latent Gaussian-copula correlations.
    """
    import pandas as pd

    if replicates < 50:
        raise ValueError("at least 50 bootstrap replicates are required")
    names, aligned = _aligned_winter_innovations(histories, params_by_district)
    point = gaussian_copula_correlation(aligned.rank(method="average").corr().to_numpy(dtype=float))
    season_year = aligned.index.year + (aligned.index.month >= 11).astype(int)
    years = np.unique(season_year)
    if len(years) < 10:
        raise ValueError("at least ten aligned winter seasons are required for block bootstrap")
    blocks = {int(year): aligned.loc[season_year == year].to_numpy(dtype=float) for year in years}
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, len(names), len(names)), dtype=float)
    for replicate in range(replicates):
        selected = rng.choice(years, size=len(years), replace=True)
        values = np.concatenate([blocks[int(year)] for year in selected], axis=0)
        ranked = pd.DataFrame(values, columns=names).rank(method="average")
        spearman = ranked.corr().to_numpy(dtype=float)
        samples[replicate] = 2.0 * np.sin(np.pi * spearman / 6.0)
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
    np.fill_diagonal(lower, 1.0)
    np.fill_diagonal(upper, 1.0)
    return names, point, lower, upper, int(len(aligned)), int(len(years))


def simulate_portfolio_losses(
    probabilities: list[float] | np.ndarray,
    exposures: list[float] | np.ndarray,
    correlation: np.ndarray,
    paths: int = 50_000,
    seed: int = 0,
    copula: str = "gaussian",
    degrees_freedom: int = 4,
) -> np.ndarray:
    """Simulate aggregate binary payouts under a Gaussian or t-copula.

    Each district is treated as one exposure whose payout indicator follows
    its quote probability. This captures cross-district dependence, not
    within-district policy-level dependence or basis risk.
    """
    p = np.asarray(probabilities, dtype=float)
    exposure = np.asarray(exposures, dtype=float)
    corr = np.asarray(correlation, dtype=float)
    if p.ndim != 1 or not len(p) or exposure.shape != p.shape:
        raise ValueError("probabilities and exposures must be aligned one-dimensional arrays")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.isfinite(exposure).all() or np.any(exposure < 0.0):
        raise ValueError("exposures must be finite and non-negative")
    if corr.shape != (len(p), len(p)):
        raise ValueError("correlation shape must match the number of exposures")
    if paths < 1000:
        raise ValueError("at least 1,000 paths are required for portfolio tail metrics")
    if copula not in {"gaussian", "t"}:
        raise ValueError("copula must be 'gaussian' or 't'")
    if copula == "t" and degrees_freedom < 2:
        raise ValueError("t-copula degrees_freedom must be at least two")

    corr = repair_correlation(corr)
    cholesky = np.linalg.cholesky(corr)
    rng = np.random.default_rng(seed)
    half = (paths + 1) // 2
    latent = rng.standard_normal((half, len(p)))
    latent = latent @ cholesky.T
    if copula == "t":
        latent = latent / np.sqrt(rng.chisquare(degrees_freedom, size=(half, 1)) / degrees_freedom)
        uniforms = student_t.cdf(latent, df=degrees_freedom)
    else:
        uniforms = ndtr(latent)
    uniforms = np.vstack((uniforms, 1.0 - uniforms))[:paths]
    claims = uniforms < p
    return claims @ exposure


def portfolio_reserve(
    probabilities: list[float] | np.ndarray,
    exposures: list[float] | np.ndarray,
    premiums: list[float] | np.ndarray,
    correlation: np.ndarray,
    paths: int = 50_000,
    confidence: float = 0.99,
    seed: int = 0,
    copula: str = "gaussian",
    replicates: int = 8,
) -> dict[str, float | int | str]:
    """Estimate CVaR-based portfolio reserve and a repeated-batch MC interval.

    The interval reflects simulation noise only. It does not include quote,
    model, weather-correlation, or calibration uncertainty.
    """
    premium_values = np.asarray(premiums, dtype=float)
    if premium_values.ndim != 1 or not np.isfinite(premium_values).all() or np.any(premium_values < 0):
        raise ValueError("premiums must be finite non-negative values")
    if len(premium_values) != len(probabilities):
        raise ValueError("premiums must align with probabilities")
    if isinstance(replicates, bool) or replicates < 2:
        raise ValueError("at least two independent simulation replicates are required")
    batches = [
        simulate_portfolio_losses(
            probabilities, exposures, correlation, paths, seed + replicate, copula
        )
        for replicate in range(replicates)
    ]
    losses = np.concatenate(batches)
    var, cvar = value_at_risk(losses, confidence)
    replicate_cvars = np.array([value_at_risk(batch, confidence)[1] for batch in batches])
    cvar_mc_se = float(np.std(replicate_cvars, ddof=1) / np.sqrt(replicates))
    critical = float(student_t.ppf(0.975, df=replicates - 1))
    cvar_ci_low = max(0.0, cvar - critical * cvar_mc_se)
    cvar_ci_high = cvar + critical * cvar_mc_se
    premium_total = float(premium_values.sum())
    exposure_total = float(np.asarray(exposures, dtype=float).sum())
    reserve = max(0.0, cvar - premium_total)
    return {
        "paths": paths * replicates,
        "paths_per_replicate": paths,
        "replicates": replicates,
        "confidence": confidence,
        "var": var,
        "cvar": cvar,
        "cvar_mc_standard_error": cvar_mc_se,
        "cvar_mc_ci_low": cvar_ci_low,
        "cvar_mc_ci_high": cvar_ci_high,
        "premium_total": premium_total,
        "exposure_total": exposure_total,
        "reserve": reserve,
        "reserve_mc_ci_low": max(0.0, cvar_ci_low - premium_total),
        "reserve_mc_ci_high": max(0.0, cvar_ci_high - premium_total),
        "reserve_ratio": reserve / exposure_total if exposure_total else 0.0,
        "mean_loss": float(losses.mean()),
        "copula": copula,
    }

