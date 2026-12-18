"""Frost-trigger payoff and variance-reduced Monte Carlo pricing."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from scipy.special import ndtr, ndtri

from .model import Params


def window(start: str | date, end: str | date, spinup: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Return simulation dates and an inclusive contract-window mask."""
    first = np.datetime64(start, "D")
    last = np.datetime64(end, "D")
    if last < first:
        raise ValueError("contract end date must be on or after start date")
    if spinup < 0:
        raise ValueError("spinup must be non-negative")
    days = np.arange(first - np.timedelta64(spinup, "D"), last + np.timedelta64(1, "D"))
    return days, days >= first


def trigger(
    temperatures: np.ndarray,
    in_window: np.ndarray,
    threshold_c: float,
    consecutive_nights: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary policy hits and frost-night counts for each path."""
    values = np.asarray(temperatures, dtype=float)
    mask = np.asarray(in_window, dtype=bool)
    if values.ndim != 2 or mask.ndim != 1 or values.shape[1] != len(mask):
        raise ValueError("temperatures and in_window have incompatible shapes")
    if consecutive_nights < 1:
        raise ValueError("consecutive_nights must be at least one")
    if not mask.any():
        raise ValueError("contract window must contain at least one day")

    below = values[:, mask] < float(threshold_c)
    run = np.zeros(values.shape[0], dtype=np.int32)
    longest = np.zeros(values.shape[0], dtype=np.int32)
    for index in range(below.shape[1]):
        run = np.where(below[:, index], run + 1, 0)
        longest = np.maximum(longest, run)
    hit = (longest >= consecutive_nights).astype(float)
    frost_nights = below.sum(axis=1).astype(float)
    return hit, frost_nights


def gauss_night_mean(
    params: Params,
    days: np.ndarray,
    in_window: np.ndarray,
    threshold_c: float,
    initial_anomaly: float = 0.0,
) -> float:
    """Analytic expected count of sub-threshold nights under Gaussian innovations."""
    dates = np.asarray(days, dtype="datetime64[D]")
    mask = np.asarray(in_window, dtype=bool)
    theta = params.theta(dates)
    step_variance = params.step_sd(dates) ** 2
    mean = float(initial_anomaly)
    variance = 0.0
    total = 0.0
    for index in range(len(dates)):
        mean = params.phi * mean
        variance = params.phi**2 * variance + step_variance[index]
        if mask[index]:
            z = (threshold_c - theta[index] - mean) / np.sqrt(max(variance, 1e-15))
            total += float(ndtr(z))
    return total


def price(
    params: Params,
    start: str | date,
    end: str | date,
    threshold_c: float,
    consecutive_nights: int,
    paths: int = 20_000,
    seed: int = 0,
    initial_anomaly: float = 0.0,
    spinup: int = 30,
) -> dict[str, float | int]:
    """Estimate trigger probability using antithetic and control variates."""
    if paths < 2 or paths % 2:
        raise ValueError("paths must be an even integer of at least two")
    days, in_window = window(start, end, spinup)
    half = paths // 2
    rng = np.random.default_rng(seed)
    uniforms = rng.random((half, len(days)))
    paired_uniforms = np.clip(np.vstack((uniforms, 1.0 - uniforms)), 1e-12, 1 - 1e-12)

    evt_temperatures = params.paths(params.innov(paired_uniforms), days, initial_anomaly)
    hit, _ = trigger(evt_temperatures, in_window, threshold_c, consecutive_nights)

    gaussian_innovations = ndtri(paired_uniforms)
    gaussian_temperatures = params.paths(gaussian_innovations, days, initial_anomaly)
    _, cold_nights = trigger(gaussian_temperatures, in_window, threshold_c, 1)
    analytic_count = gauss_night_mean(params, days, in_window, threshold_c, initial_anomaly)

    hit_pairs = 0.5 * (hit[:half] + hit[half:])
    count_pairs = 0.5 * (cold_nights[:half] + cold_nights[half:])
    count_variance = float(np.var(count_pairs, ddof=1)) if half > 1 else 0.0
    if count_variance > 0:
        coefficient = float(np.cov(hit_pairs, count_pairs, ddof=1)[0, 1] / count_variance)
    else:
        coefficient = 0.0
    adjusted = hit_pairs - coefficient * (count_pairs - analytic_count)

    plain_se = float(np.std(hit[:half], ddof=1) / np.sqrt(paths)) if half > 1 else 0.0
    antithetic_se = float(np.std(hit_pairs, ddof=1) / np.sqrt(half)) if half > 1 else 0.0
    standard_error = float(np.std(adjusted, ddof=1) / np.sqrt(half)) if half > 1 else 0.0
    if standard_error > 0:
        variance_reduction = (plain_se / standard_error) ** 2
    elif plain_se > 0:
        variance_reduction = float("inf")
    else:
        variance_reduction = 1.0

    return {
        "probability": float(np.clip(np.mean(adjusted), 0.0, 1.0)),
        "standard_error": standard_error,
        "antithetic_standard_error": antithetic_se,
        "plain_standard_error": plain_se,
        "variance_reduction_factor": float(variance_reduction),
        "control_variate_coefficient": coefficient,
        "paths": paths,
    }


def price_gaussian(
    params: Params,
    start: str | date,
    end: str | date,
    threshold_c: float,
    consecutive_nights: int,
    paths: int = 20_000,
    seed: int = 1,
    initial_anomaly: float = 0.0,
    spinup: int = 30,
) -> dict[str, float | int]:
    """Gaussian-innovation benchmark with ordinary Monte Carlo error."""
    if paths < 2:
        raise ValueError("paths must be at least two")
    days, in_window = window(start, end, spinup)
    rng = np.random.default_rng(seed)
    innovations = rng.standard_normal((paths, len(days)))
    temperatures = params.paths(innovations, days, initial_anomaly)
    hits, _ = trigger(temperatures, in_window, threshold_c, consecutive_nights)
    probability = float(np.mean(hits))
    standard_error = float(np.sqrt(probability * (1.0 - probability) / paths))
    return {"probability": probability, "standard_error": standard_error, "paths": paths}

