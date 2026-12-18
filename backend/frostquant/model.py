"""Seasonal OU model with an empirical body and GPD cold-tail sampler."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


OMEGA = 2.0 * np.pi / 365.25


def design(days: np.ndarray, harmonics: int = 3, trend: bool = True) -> np.ndarray:
    """Build a Fourier seasonal design matrix from ISO dates or datetime64s."""
    dates = np.asarray(days, dtype="datetime64[D]")
    if dates.ndim != 1 or not len(dates):
        raise ValueError("days must be a non-empty one-dimensional date array")
    if harmonics < 0:
        raise ValueError("harmonics must be non-negative")

    year_start = dates.astype("datetime64[Y]").astype("datetime64[D]")
    day_of_year = (dates - year_start).astype(int) + 1.0
    columns = [np.ones(len(dates), dtype=float)]
    if trend:
        origin = np.datetime64("2000-01-01", "D")
        columns.append((dates - origin).astype(int) / 3652.5)
    for harmonic in range(1, harmonics + 1):
        angle = OMEGA * harmonic * day_of_year
        columns.extend((np.cos(angle), np.sin(angle)))
    return np.column_stack(columns)


@dataclass(frozen=True)
class Params:
    beta: np.ndarray
    variance_coefficients: np.ndarray
    phi: float
    variance_floor: float
    harmonics: int
    threshold_u: float
    xi: float
    beta_gpd: float
    tail_mass: float
    body_quantiles: np.ndarray
    trend: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.phi < 1.0:
            raise ValueError("phi must be between zero and one")
        if self.variance_floor <= 0 or self.beta_gpd <= 0:
            raise ValueError("variance_floor and beta_gpd must be positive")
        if not 0.0 < self.tail_mass < 1.0:
            raise ValueError("tail_mass must be between zero and one")
        if not -0.2 <= self.xi <= 0.4:
            raise ValueError("xi must be inside the configured guard rails")
        if np.asarray(self.body_quantiles).ndim != 1 or len(self.body_quantiles) < 20:
            raise ValueError("body_quantiles must contain at least 20 values")

    @property
    def kappa(self) -> float:
        return float(-np.log(self.phi))

    def theta(self, days: np.ndarray) -> np.ndarray:
        return design(days, self.harmonics, self.trend) @ self.beta

    def step_sd(self, days: np.ndarray) -> np.ndarray:
        seasonal = design(days, harmonics=2, trend=False) @ self.variance_coefficients
        # The coefficients model innovation variance. The floor prevents an
        # unstable negative fitted variance from becoming a NaN standard dev.
        return np.sqrt(np.maximum(seasonal, self.variance_floor))

    def innov(self, uniforms: np.ndarray) -> np.ndarray:
        """Transform uniforms through the continuous empirical/GPD splice."""
        u = np.asarray(uniforms, dtype=float)
        if np.any((u <= 0.0) | (u >= 1.0)):
            raise ValueError("uniforms must lie strictly between zero and one")

        n = len(self.body_quantiles)
        grid = (np.arange(n, dtype=float) + 0.5) / n
        result = np.interp(u, grid, self.body_quantiles)
        tail = u < self.tail_mass
        ratio = np.maximum(u[tail] / self.tail_mass, np.finfo(float).tiny)
        if abs(self.xi) < 1e-8:
            excess = -self.beta_gpd * np.log(ratio)
        else:
            excess = self.beta_gpd / self.xi * (ratio ** (-self.xi) - 1.0)
        result[tail] = -(self.threshold_u + excess)
        return result

    def paths(
        self,
        innovations: np.ndarray,
        days: np.ndarray,
        initial_anomaly: float = 0.0,
    ) -> np.ndarray:
        eps = np.asarray(innovations, dtype=float)
        dates = np.asarray(days, dtype="datetime64[D]")
        if eps.ndim != 2 or eps.shape[1] != len(dates):
            raise ValueError("innovations must have shape (paths, number of days)")
        theta = self.theta(dates)
        sd = self.step_sd(dates)
        anomaly = np.full(eps.shape[0], float(initial_anomaly))
        temperatures = np.empty_like(eps)
        for index in range(eps.shape[1]):
            anomaly = self.phi * anomaly + sd[index] * eps[:, index]
            temperatures[:, index] = theta[index] + anomaly
        return temperatures

    def to_dict(self) -> dict[str, object]:
        return {
            "beta": np.asarray(self.beta).tolist(),
            "variance_coefficients": np.asarray(self.variance_coefficients).tolist(),
            "phi": self.phi,
            "variance_floor": self.variance_floor,
            "harmonics": self.harmonics,
            "threshold_u": self.threshold_u,
            "xi": self.xi,
            "beta_gpd": self.beta_gpd,
            "tail_mass": self.tail_mass,
            "body_quantiles": np.asarray(self.body_quantiles).tolist(),
            "trend": self.trend,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Params":
        return cls(
            beta=np.asarray(data["beta"], dtype=float),
            variance_coefficients=np.asarray(data["variance_coefficients"], dtype=float),
            phi=float(data["phi"]),
            variance_floor=float(data["variance_floor"]),
            harmonics=int(data["harmonics"]),
            threshold_u=float(data["threshold_u"]),
            xi=float(data["xi"]),
            beta_gpd=float(data["beta_gpd"]),
            tail_mass=float(data["tail_mass"]),
            body_quantiles=np.asarray(data["body_quantiles"], dtype=float),
            trend=bool(data.get("trend", True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Params":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

