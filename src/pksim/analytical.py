"""Closed-form solutions for single doses.

These are used to validate the ODE solver in the test suite and are handy on
their own for quick hand calculations. All return concentration in mg/L.
"""

from __future__ import annotations

import numpy as np


def one_cpt_bolus(t, dose: float, CL: float, V: float) -> np.ndarray:
    """C(t) = (D/V) e^{-k t},  k = CL/V."""
    t = np.asarray(t, float)
    k = CL / V
    return np.where(t >= 0, dose / V * np.exp(-k * t), 0.0)


def one_cpt_infusion(t, dose: float, duration: float, CL: float, V: float) -> np.ndarray:
    """Zero-order infusion of rate R = D/T for T hours.

    During: C(t) = R/CL (1 - e^{-k t});
    after:  C(t) = C(T) e^{-k (t - T)}.
    """
    t = np.asarray(t, float)
    k = CL / V
    R = dose / duration
    during = R / CL * (1 - np.exp(-k * np.clip(t, 0, None)))
    c_end = R / CL * (1 - np.exp(-k * duration))
    after = c_end * np.exp(-k * (t - duration))
    return np.where(t < 0, 0.0, np.where(t <= duration, during, after))


def one_cpt_oral(t, dose: float, CL: float, V: float, ka: float, F: float = 1.0) -> np.ndarray:
    """Bateman function: C(t) = F D ka / (V (ka - k)) (e^{-k t} - e^{-ka t})."""
    t = np.asarray(t, float)
    k = CL / V
    if np.isclose(ka, k):  # flip-flop limit ka -> k
        c = F * dose / V * k * t * np.exp(-k * t)
    else:
        c = F * dose * ka / (V * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
    return np.where(t >= 0, c, 0.0)


def two_cpt_bolus(t, dose: float, CL: float, V1: float, Q: float, V2: float) -> np.ndarray:
    """Bi-exponential: C(t) = A e^{-alpha t} + B e^{-beta t}.

    A = D/V1 (alpha - k21)/(alpha - beta),  B = D/V1 (k21 - beta)/(alpha - beta).
    """
    t = np.asarray(t, float)
    k10, k12, k21 = CL / V1, Q / V1, Q / V2
    s = k10 + k12 + k21
    disc = np.sqrt(s * s - 4 * k10 * k21)
    alpha, beta = (s + disc) / 2, (s - disc) / 2
    A = dose / V1 * (alpha - k21) / (alpha - beta)
    B = dose / V1 * (k21 - beta) / (alpha - beta)
    return np.where(t >= 0, A * np.exp(-alpha * t) + B * np.exp(-beta * t), 0.0)


def accumulation_ratio(k: float, tau: float) -> float:
    """R = 1 / (1 - e^{-k tau}): steady-state peak over first-dose peak (IV bolus)."""
    return 1.0 / (1.0 - np.exp(-k * tau))


def css_average(dose: float, tau: float, CL: float, F: float = 1.0) -> float:
    """Average steady-state concentration: Css,avg = F D / (CL tau)."""
    return F * dose / (CL * tau)


def mm_bolus(t, dose: float, V: float, Vmax: float, Km: float) -> np.ndarray:
    """One-compartment IV bolus with pure Michaelis-Menten elimination.

    ``V dC/dt = -Vmax C / (Km + C)`` integrates to
    ``Km ln(C0/C) + (C0 - C) = (Vmax/V) t``, which solves with the Lambert W
    function:  C(t) = Km W( (C0/Km) exp((C0 - Vmax t / V) / Km) ).
    """
    from scipy.special import lambertw

    t = np.asarray(t, float)
    C0 = dose / V
    arg = (C0 / Km) * np.exp((C0 - Vmax * np.clip(t, 0, None) / V) / Km)
    return np.where(t >= 0, Km * lambertw(arg).real, 0.0)


def mm_css_infusion(rate: float, Vmax: float, Km: float, CL: float = 0.0) -> float:
    """Steady-state concentration of a constant infusion ``rate`` (mg/h) under
    Michaelis-Menten elimination: solves ``rate = CL C + Vmax C / (Km + C)``.

    With CL = 0 this is ``Km rate / (Vmax - rate)``, and no steady state exists
    when ``rate >= Vmax``: the drug accumulates without bound.
    """
    if CL == 0:
        if rate >= Vmax:
            return float("inf")
        return Km * rate / (Vmax - rate)
    # CL C^2 + (CL Km + Vmax - rate) C - rate Km = 0, positive root
    b = CL * Km + Vmax - rate
    return (-b + np.sqrt(b * b + 4 * CL * rate * Km)) / (2 * CL)
