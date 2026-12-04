"""Non-compartmental analysis (NCA) of a concentration-time curve."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class NCAResult:
    cmax: float  #: peak concentration (mg/L)
    tmax: float  #: time of the peak (h)
    cmin: float  #: lowest concentration in the window (mg/L)
    auc: float  #: area under the curve over the window (mg*h/L), linear-up/log-down
    cavg: float  #: average concentration, AUC / window length (mg/L)
    lambda_z: float  #: terminal elimination rate constant (1/h), NaN if not estimable
    half_life: float  #: terminal half-life ln(2)/lambda_z (h)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def auc_linear_log(t: np.ndarray, c: np.ndarray) -> float:
    """AUC with the linear-up / log-down trapezoidal rule.

    The log trapezoid is exact for exponential decline, which is what
    first-order elimination produces, so it is the standard choice in PK.
    """
    t = np.asarray(t, float)
    c = np.asarray(c, float)
    dt = np.diff(t)
    c0, c1 = c[:-1], c[1:]
    lin = dt * (c0 + c1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        log = dt * (c0 - c1) / np.log(c0 / c1)
    use_log = (c1 < c0) & (c1 > 0)
    return float(np.sum(np.where(use_log, log, lin)))


def terminal_slope(t: np.ndarray, c: np.ndarray, n_points: int = 0) -> float:
    """Estimate lambda_z by log-linear regression on the terminal phase.

    By default uses the last 25% of strictly positive samples after the peak.
    """
    t = np.asarray(t, float)
    c = np.asarray(c, float)
    imax = int(np.argmax(c))
    tt, cc = t[imax + 1 :], c[imax + 1 :]
    keep = cc > 0
    tt, cc = tt[keep], cc[keep]
    if tt.size < 3:
        return float("nan")
    n = n_points or max(3, tt.size // 4)
    tt, cc = tt[-n:], cc[-n:]
    slope, _ = np.polyfit(tt, np.log(cc), 1)
    return float(-slope) if slope < 0 else float("nan")


def nca(
    t: np.ndarray,
    c: np.ndarray,
    start: float | None = None,
    end: float | None = None,
) -> NCAResult:
    """Compute NCA metrics over the window ``[start, end]``."""
    t = np.asarray(t, float)
    c = np.asarray(c, float)
    lo = t[0] if start is None else start
    hi = t[-1] if end is None else end
    m = (t >= lo) & (t <= hi)
    if m.sum() < 2:
        raise ValueError("Need at least two samples in the window.")
    tw, cw = t[m], c[m]
    imax = int(np.argmax(cw))
    auc = auc_linear_log(tw, cw)
    lz = terminal_slope(tw, cw)
    return NCAResult(
        cmax=float(cw[imax]),
        tmax=float(tw[imax]),
        cmin=float(cw.min()),
        auc=auc,
        cavg=auc / float(tw[-1] - tw[0]),
        lambda_z=lz,
        half_life=float(np.log(2) / lz) if not np.isnan(lz) else float("nan"),
    )
