"""Population (between-subject) variability.

Patients differ: one clears a drug twice as fast as another. Population PK
models this by giving each individual their own parameters,

    P_i = P_typical * exp(eta_i),   eta_i ~ Normal(0, omega^2),

so parameters are log-normal and always positive. A coefficient of variation
(CV) of 30% corresponds to ``omega = sqrt(ln(1 + 0.3^2))``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dosing import Regimen
from .models import CompartmentModel


def omega_from_cv(cv: float) -> float:
    """Standard deviation of eta for a log-normal parameter with this CV.

    >>> round(omega_from_cv(0.3), 4)
    0.2936
    """
    return float(np.sqrt(np.log1p(cv**2)))


@dataclass
class PopulationResult:
    time: np.ndarray  #: sample times (h)
    concentrations: np.ndarray  #: shape (n_subjects, n_times) (mg/L)
    params: dict[str, np.ndarray]  #: each subject's sampled parameters

    @property
    def n_subjects(self) -> int:
        return self.concentrations.shape[0]

    def percentiles(self, q=(5, 50, 95)) -> np.ndarray:
        """Concentration percentiles across subjects at each time, shape (len(q), n_times)."""
        return np.percentile(self.concentrations, q, axis=0)

    def fraction_above(self, threshold: float, at_time: float) -> float:
        """Fraction of subjects above ``threshold`` at the sample nearest ``at_time``.

        Use it for *probability of target attainment*, e.g. the share of
        patients whose trough stays above the minimum effective concentration.
        """
        i = int(np.argmin(np.abs(self.time - at_time)))
        return float(np.mean(self.concentrations[:, i] >= threshold))

    def fraction_in_window(self, low: float, high: float, start: float, end: float) -> np.ndarray:
        """Per-subject fraction of ``[start, end]`` spent with ``low <= C <= high``."""
        m = (self.time >= start) & (self.time <= end)
        c = self.concentrations[:, m]
        return np.mean((c >= low) & (c <= high), axis=1)


def simulate_population(
    model: CompartmentModel,
    regimen: Regimen,
    cv: dict[str, float],
    n_subjects: int = 200,
    t_end: float | None = None,
    n_points: int = 601,
    seed: int | None = None,
    correlation: np.ndarray | None = None,
) -> PopulationResult:
    """Simulate ``n_subjects`` virtual patients around a typical ``model``.

    Parameters
    ----------
    cv:
        Between-subject CV for each parameter that varies, e.g.
        ``{"CL": 0.3, "V": 0.2}``. Parameters not listed are the same for everyone.
    correlation:
        Optional correlation matrix of the etas, ordered like ``cv``.
    seed:
        Seed for reproducible sampling.
    """
    names = list(cv)
    unknown = set(names) - set(model.param_names)
    if unknown:
        raise ValueError(f"{type(model).__name__} has no parameter(s) {unknown}")
    rng = np.random.default_rng(seed)
    omega = np.array([omega_from_cv(cv[n]) for n in names])
    corr = np.eye(len(names)) if correlation is None else np.asarray(correlation, float)
    cov = corr * np.outer(omega, omega)
    eta = rng.multivariate_normal(np.zeros(len(names)), cov, size=n_subjects)

    typical = model.params
    if t_end is None:
        t_end = regimen.last_event_time + 24.0
    t = np.linspace(0, t_end, n_points)
    conc = np.empty((n_subjects, t.size))
    sampled = {n: typical[n] * np.exp(eta[:, j]) for j, n in enumerate(names)}
    if "F" in sampled:  # bioavailability cannot exceed 1
        sampled["F"] = np.clip(sampled["F"], 0, 1)
    for i in range(n_subjects):
        individual = model.replace(**{n: float(sampled[n][i]) for n in names})
        res = individual.simulate(regimen, t_end=t_end, t_eval=t, rtol=1e-6, atol=1e-9)
        # simulate() adds dose-time samples; keep the requested grid.
        conc[i] = np.interp(t, res.time, res.concentration)
    return PopulationResult(t, conc, sampled)
