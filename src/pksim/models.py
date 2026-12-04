"""Compartment models solved as systems of ordinary differential equations.

Every model tracks drug *amounts* in up to three compartments:

* ``gut``        - absorption depot (oral doses only)
* ``central``    - plasma and well-perfused tissues, where concentration is measured
* ``peripheral`` - slowly equilibrating tissues (two-compartment model only)

and is integrated piecewise between dosing events with
:func:`scipy.integrate.solve_ivp`. Bolus and oral doses are added to the state
at their dose time; infusions add a constant input rate while they run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .dosing import Dose, Regimen, Route
from .nca import NCAResult, nca

GUT, CENTRAL, PERIPHERAL = 0, 1, 2


@dataclass
class SimulationResult:
    """Output of :meth:`CompartmentModel.simulate`."""

    time: np.ndarray  #: sample times (h)
    amounts: np.ndarray  #: shape (3, n): gut, central, peripheral amounts (mg)
    concentration: np.ndarray  #: central concentration (mg/L)
    regimen: Regimen
    model: CompartmentModel = field(repr=False)

    @property
    def gut(self) -> np.ndarray:
        return self.amounts[GUT]

    @property
    def central(self) -> np.ndarray:
        return self.amounts[CENTRAL]

    @property
    def peripheral(self) -> np.ndarray:
        return self.amounts[PERIPHERAL]

    def nca(self, start: float | None = None, end: float | None = None) -> NCAResult:
        """Non-compartmental metrics over ``[start, end]`` (default: whole run)."""
        return nca(self.time, self.concentration, start=start, end=end)

    def eliminated(self) -> np.ndarray:
        """Cumulative amount eliminated (mg), from a mass balance."""
        absorbed_or_given = np.zeros_like(self.time)
        F = self.model.F
        for d in self.regimen:
            if d.route is Route.INFUSION:
                given = np.clip((self.time - d.time) / d.duration, 0, 1) * d.amount
            else:
                given = np.where(self.time >= d.time, d.amount, 0.0)
                if d.route is Route.ORAL:
                    given = given * F
            absorbed_or_given += given
        return absorbed_or_given - self.amounts.sum(axis=0)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "time_h": self.time,
            "concentration_mg_per_L": self.concentration,
            "gut_mg": self.gut,
            "central_mg": self.central,
            "peripheral_mg": self.peripheral,
        }


class CompartmentModel:
    """Linear mammillary model with first-order absorption and elimination.

    Parameters
    ----------
    CL:  clearance from the central compartment (L/h)
    V1:  central volume of distribution (L)
    Q:   inter-compartmental clearance (L/h); 0 gives a one-compartment model
    V2:  peripheral volume (L)
    ka:  first-order absorption rate constant (1/h), used by oral doses
    F:   oral bioavailability (0-1)
    """

    name = "compartment model"

    def __init__(
        self,
        CL: float,
        V1: float,
        Q: float = 0.0,
        V2: float = 1.0,
        ka: float = 1.0,
        F: float = 1.0,
    ) -> None:
        for label, value in {"CL": CL, "V1": V1, "V2": V2}.items():
            if value <= 0:
                raise ValueError(f"{label} must be positive.")
        if Q < 0 or ka < 0:
            raise ValueError("Q and ka must be non-negative.")
        if not 0 <= F <= 1:
            raise ValueError("F must be between 0 and 1.")
        self.CL, self.V1, self.Q, self.V2, self.ka, self.F = CL, V1, Q, V2, ka, F

    # --- micro-constants ---------------------------------------------------
    @property
    def k10(self) -> float:
        """Elimination rate constant from the central compartment (1/h)."""
        return self.CL / self.V1

    @property
    def k12(self) -> float:
        return self.Q / self.V1

    @property
    def k21(self) -> float:
        return self.Q / self.V2

    def system_matrix(self) -> np.ndarray:
        """Matrix ``K`` such that ``dA/dt = K @ A + input(t)``."""
        ka, k10, k12, k21 = self.ka, self.k10, self.k12, self.k21
        return np.array(
            [
                [-ka, 0.0, 0.0],
                [ka, -(k10 + k12), k21],
                [0.0, k12, -k21],
            ]
        )

    def rhs(self, t: float, A: np.ndarray, infusion_rate: float) -> np.ndarray:
        """Right-hand side of the ODE system."""
        dA = self.system_matrix() @ A
        dA[CENTRAL] += infusion_rate
        return dA

    # --- simulation --------------------------------------------------------
    def simulate(
        self,
        regimen: Regimen | Dose,
        t_end: float | None = None,
        n_points: int = 2001,
        t_eval: np.ndarray | None = None,
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ) -> SimulationResult:
        """Integrate the model over ``[0, t_end]`` for a dosing regimen."""
        if isinstance(regimen, Dose):
            regimen = Regimen([regimen])
        if t_end is None:
            if t_eval is not None:
                t_end = float(np.max(t_eval))
            else:
                t_end = regimen.last_event_time + 24.0
        if t_eval is None:
            t_eval = np.linspace(0.0, t_end, n_points)
        t_eval = np.asarray(t_eval, dtype=float)
        t_eval = t_eval[(t_eval >= 0) & (t_eval <= t_end)]
        # Always sample at dose times so peaks after a bolus are captured.
        dose_times = [d.time for d in regimen if d.time <= t_end]
        t_eval = np.unique(np.concatenate([t_eval, dose_times]))

        # Breakpoints: every instant the input changes.
        breaks = {0.0, float(t_end)}
        for d in regimen:
            breaks.add(d.time)
            if d.route is Route.INFUSION:
                breaks.add(d.end_time)
        breaks = sorted(b for b in breaks if 0.0 <= b <= t_end)

        state = np.zeros(3)
        out = np.full((3, t_eval.size), np.nan)
        n_seg = len(breaks) - 1
        for i in range(n_seg):
            t0, t1 = breaks[i], breaks[i + 1]
            # Doses at t0 take effect immediately, so a sample at a dose time
            # shows the post-dose (peak) value.
            state = self._apply_instant_doses(state, regimen, t0)
            mid = 0.5 * (t0 + t1)
            rate = sum(
                d.rate for d in regimen if d.route is Route.INFUSION and d.time <= mid < d.end_time
            )
            last = i == n_seg - 1
            mask = (t_eval >= t0) & ((t_eval <= t1) if last else (t_eval < t1))
            seg_t = np.unique(np.append(t_eval[mask], t1))
            sol = solve_ivp(
                self.rhs,
                (t0, t1),
                state,
                args=(rate,),
                t_eval=seg_t,
                method="LSODA",
                rtol=rtol,
                atol=atol,
            )
            if not sol.success:  # pragma: no cover - defensive
                raise RuntimeError(sol.message)
            out[:, mask] = sol.y[:, : int(mask.sum())]
            state = sol.y[:, -1].copy()
        if n_seg == 0:  # t_end == 0
            out[:, :] = self._apply_instant_doses(state, regimen, 0.0)[:, None]

        out = np.clip(out, 0.0, None)
        conc = out[CENTRAL] / self.V1
        return SimulationResult(t_eval, out, conc, regimen, self)

    def _apply_instant_doses(self, state: np.ndarray, regimen: Regimen, t: float) -> np.ndarray:
        state = state.copy()
        for d in regimen:
            if d.time == t:
                if d.route is Route.IV_BOLUS:
                    state[CENTRAL] += d.amount
                elif d.route is Route.ORAL:
                    state[GUT] += self.F * d.amount
        return state

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._param_str()})"

    def _param_str(self) -> str:
        return f"CL={self.CL}, V1={self.V1}, Q={self.Q}, V2={self.V2}, ka={self.ka}, F={self.F}"


class OneCompartment(CompartmentModel):
    """One-compartment model: the body is a single well-mixed volume ``V``.

    >>> model = OneCompartment(CL=5, V=50)
    >>> round(float(model.half_life), 2)
    6.93
    """

    name = "one-compartment"

    def __init__(self, CL: float, V: float, ka: float = 1.0, F: float = 1.0) -> None:
        super().__init__(CL=CL, V1=V, Q=0.0, V2=1.0, ka=ka, F=F)

    @property
    def V(self) -> float:
        return self.V1

    @property
    def ke(self) -> float:
        """Elimination rate constant (1/h)."""
        return self.k10

    @property
    def half_life(self) -> float:
        """Elimination half-life (h)."""
        return np.log(2) / self.ke

    def _param_str(self) -> str:
        return f"CL={self.CL}, V={self.V1}, ka={self.ka}, F={self.F}"


class TwoCompartment(CompartmentModel):
    """Two-compartment model: central (V1) and peripheral (V2) volumes
    exchanging drug with inter-compartmental clearance ``Q``."""

    name = "two-compartment"

    def __init__(
        self, CL: float, V1: float, Q: float, V2: float, ka: float = 1.0, F: float = 1.0
    ) -> None:
        if Q <= 0:
            raise ValueError("Q must be positive for a two-compartment model.")
        super().__init__(CL=CL, V1=V1, Q=Q, V2=V2, ka=ka, F=F)

    @property
    def macro_constants(self) -> tuple[float, float]:
        """Hybrid rate constants ``(alpha, beta)`` of the distribution and
        terminal phases (1/h), the roots of
        ``s^2 + (k10 + k12 + k21) s + k10 k21 = 0``."""
        a = self.k10 + self.k12 + self.k21
        disc = np.sqrt(a * a - 4 * self.k10 * self.k21)
        return (a + disc) / 2, (a - disc) / 2

    @property
    def alpha_half_life(self) -> float:
        return np.log(2) / self.macro_constants[0]

    @property
    def beta_half_life(self) -> float:
        """Terminal (beta-phase) half-life (h)."""
        return np.log(2) / self.macro_constants[1]

    @property
    def Vss(self) -> float:
        """Volume of distribution at steady state (L)."""
        return self.V1 + self.V2
