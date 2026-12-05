"""Estimate model parameters from measured concentrations.

The fit minimises weighted residuals with :func:`scipy.optimize.least_squares`
over the *logarithm* of each parameter, which keeps parameters positive and
makes the problem better scaled. Standard errors come from the Jacobian at the
solution, ``cov = s^2 (J^T J)^-1``; because the fit is on log scale, the
standard error of ``log P`` is directly the relative standard error of ``P``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .dosing import Regimen
from .models import CompartmentModel

ERROR_MODELS = ("additive", "proportional")


@dataclass
class FitResult:
    model: CompartmentModel  #: model with the fitted parameters
    estimates: dict[str, float]
    rse: dict[str, float]  #: relative standard error of each estimate (fraction)
    residuals: np.ndarray  #: observed - predicted (mg/L)
    predicted: np.ndarray  #: model prediction at the observation times
    sigma: float  #: residual error SD (mg/L if additive, fraction if proportional)
    aic: float
    success: bool
    message: str

    def ci95(self) -> dict[str, tuple[float, float]]:
        """Approximate 95% confidence intervals (log-normal, from the RSE)."""
        return {
            k: (v * np.exp(-1.96 * self.rse[k]), v * np.exp(1.96 * self.rse[k]))
            for k, v in self.estimates.items()
        }

    def summary(self) -> str:
        lines = [f"{'param':>6} {'estimate':>10} {'RSE %':>7}   95% CI"]
        for k, v in self.estimates.items():
            lo, hi = self.ci95()[k]
            lines.append(f"{k:>6} {v:10.4g} {100 * self.rse[k]:7.1f}   [{lo:.4g}, {hi:.4g}]")
        lines.append(f"sigma = {self.sigma:.4g}, AIC = {self.aic:.2f}")
        return "\n".join(lines)


def fit(
    model: CompartmentModel,
    regimen: Regimen,
    t_obs,
    c_obs,
    params: list[str] | tuple[str, ...],
    error: str = "proportional",
    bounds: dict[str, tuple[float, float]] | None = None,
) -> FitResult:
    """Fit ``params`` of ``model`` to observed concentrations.

    Parameters
    ----------
    model:
        Model holding the initial guesses; parameters not in ``params`` stay fixed.
    regimen:
        The doses that produced the data.
    t_obs, c_obs:
        Sample times (h) and measured concentrations (mg/L).
    params:
        Names of the parameters to estimate, e.g. ``["CL", "V", "ka"]``.
    error:
        ``"proportional"`` (residuals scaled by the prediction; usual for
        bioanalytical assays) or ``"additive"``.
    bounds:
        Optional ``{name: (low, high)}`` limits on the natural scale.
    """
    if error not in ERROR_MODELS:
        raise ValueError(f"error must be one of {ERROR_MODELS}")
    t_obs = np.asarray(t_obs, float)
    c_obs = np.asarray(c_obs, float)
    if t_obs.shape != c_obs.shape or t_obs.size == 0:
        raise ValueError("t_obs and c_obs must be non-empty and the same length.")
    params = list(params)
    unknown = set(params) - set(model.param_names)
    if unknown:
        raise ValueError(f"{type(model).__name__} has no parameter(s) {unknown}")
    if len(params) >= t_obs.size:
        raise ValueError("Need more observations than parameters.")

    x0 = np.log([max(model.params[p], 1e-8) for p in params])
    lo = np.full(len(params), -np.inf)
    hi = np.full(len(params), np.inf)
    for i, p in enumerate(params):
        if p == "F":
            hi[i] = 0.0  # log(1)
        if bounds and p in bounds:
            lo[i], hi[i] = np.log(bounds[p][0]), np.log(bounds[p][1])
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    t_end = float(t_obs.max())

    def predict(x: np.ndarray) -> np.ndarray:
        m = model.replace(**dict(zip(params, np.exp(x))))
        res = m.simulate(regimen, t_end=t_end, t_eval=t_obs, rtol=1e-7, atol=1e-10)
        return np.interp(t_obs, res.time, res.concentration)

    def residuals(x: np.ndarray) -> np.ndarray:
        pred = predict(x)
        r = c_obs - pred
        if error == "proportional":
            r = r / np.maximum(pred, 1e-3 * c_obs.max())
        return r

    sol = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac")
    n, k = t_obs.size, len(params)
    rss = float(np.sum(sol.fun**2))
    sigma = np.sqrt(rss / max(n - k, 1))
    J = sol.jac
    try:
        cov = sigma**2 * np.linalg.inv(J.T @ J)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    est = dict(zip(params, np.exp(sol.x).tolist()))
    pred = predict(sol.x)
    # Gaussian log-likelihood on the weighted scale, up to a constant.
    aic = n * np.log(rss / n) + 2 * k
    if error == "proportional":
        aic += 2 * float(np.sum(np.log(np.maximum(pred, 1e-12))))
    return FitResult(
        model=model.replace(**est),
        estimates=est,
        rse=dict(zip(params, se.tolist())),
        residuals=c_obs - pred,
        predicted=pred,
        sigma=float(sigma),
        aic=float(aic),
        success=bool(sol.success),
        message=str(sol.message),
    )
