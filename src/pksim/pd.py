"""Pharmacodynamics: from concentration to effect.

The Emax model links concentration to effect with a saturating (sigmoid) curve:

    E(C) = E0 + Emax * C^n / (EC50^n + C^n)

When the effect lags behind plasma concentration (hysteresis), a hypothetical
*effect compartment* is used: ``dCe/dt = ke0 (C - Ce)``, and the effect is
driven by Ce instead of C.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EmaxModel:
    """Sigmoid Emax model.

    Parameters
    ----------
    Emax:  maximum effect above baseline (negative for inhibition)
    EC50:  concentration giving half the maximum effect (mg/L)
    E0:    baseline effect with no drug
    hill:  Hill coefficient n (steepness); 1 gives the hyperbolic Emax model
    ke0:   effect-compartment equilibration rate (1/h); ``None`` means the
           effect follows plasma concentration instantly

    >>> EmaxModel(Emax=100, EC50=2).effect(2.0)
    50.0
    """

    Emax: float
    EC50: float
    E0: float = 0.0
    hill: float = 1.0
    ke0: float | None = None

    def __post_init__(self) -> None:
        if self.EC50 <= 0 or self.hill <= 0:
            raise ValueError("EC50 and hill must be positive.")
        if self.ke0 is not None and self.ke0 <= 0:
            raise ValueError("ke0 must be positive.")

    def effect(self, concentration):
        """Effect at a concentration (scalar or array)."""
        c = np.clip(np.asarray(concentration, float), 0, None)
        cn = c**self.hill
        e = self.E0 + self.Emax * cn / (self.EC50**self.hill + cn)
        return float(e) if e.ndim == 0 else e

    def effect_site(self, time: np.ndarray, concentration: np.ndarray) -> np.ndarray:
        """Effect-site concentration Ce(t), starting from 0.

        Integrates ``dCe/dt = ke0 (C - Ce)`` exactly, treating C as linear
        between samples. Returns C unchanged when ``ke0`` is None.
        """
        t = np.asarray(time, float)
        c = np.asarray(concentration, float)
        if self.ke0 is None:
            return c.copy()
        k = self.ke0
        ce = np.zeros_like(c)
        for i in range(1, t.size):
            dt = t[i] - t[i - 1]
            if dt == 0:  # a sample repeated at a bolus time
                ce[i] = ce[i - 1]
                continue
            s = (c[i] - c[i - 1]) / dt
            decay = np.exp(-k * dt)
            ce[i] = c[i] - s / k + (ce[i - 1] - c[i - 1] + s / k) * decay
        return ce

    def response(self, time: np.ndarray, concentration: np.ndarray) -> np.ndarray:
        """Effect over time for a concentration-time curve."""
        return self.effect(self.effect_site(time, concentration))
