"""Compartment models solved as systems of ordinary differential equations.

Every model tracks drug *amounts* in up to four compartments:

* ``gut``         - absorption depot (oral doses only)
* ``central``     - plasma and well-perfused tissues, where concentration is measured
* ``peripheral``  - slowly equilibrating tissues (two- and three-compartment models)
* ``peripheral2`` - a second, deeper tissue compartment (three-compartment model)

and is integrated piecewise between dosing events with
:func:`scipy.integrate.solve_ivp`. Bolus and oral doses are added to the state
at their dose time (oral doses after an optional lag time); infusions add a
constant input rate while they run.

Elimination from the central compartment is first order (``CL``), saturable
Michaelis-Menten (``Vmax``, ``Km``), or both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .dosing import Dose, Regimen, Route
from .nca import NCAResult, nca

GUT, CENTRAL, PERIPHERAL, PERIPHERAL2 = 0, 1, 2, 3
N_STATES = 4


@dataclass
class SimulationResult:
    """Output of :meth:`CompartmentModel.simulate`."""

    time: np.ndarray  #: sample times (h)
    amounts: np.ndarray  #: shape (4, n): gut, central, peripheral, peripheral2 (mg)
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

    @property
    def peripheral2(self) -> np.ndarray:
        return self.amounts[PERIPHERAL2]

    def nca(self, start: float | None = None, end: float | None = None) -> NCAResult:
        """Non-compartmental metrics over ``[start, end]`` (default: whole run)."""
        return nca(self.time, self.concentration, start=start, end=end)

    def eliminated(self) -> np.ndarray:
        """Cumulative amount eliminated (mg), from a mass balance."""
        given = np.zeros_like(self.time)
        for d in self.regimen:
            if d.route is Route.INFUSION:
                given += np.clip((self.time - d.time) / d.duration, 0, 1) * d.amount
            elif d.route is Route.ORAL:
                t_in = d.time + self.model.tlag
                given += np.where(self.time >= t_in, self.model.F * d.amount, 0.0)
            else:
                given += np.where(self.time >= d.time, d.amount, 0.0)
        return given - self.amounts.sum(axis=0)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "time_h": self.time,
            "concentration_mg_per_L": self.concentration,
            "gut_mg": self.gut,
            "central_mg": self.central,
            "peripheral_mg": self.peripheral,
            "peripheral2_mg": self.peripheral2,
        }


class CompartmentModel:
    """Mammillary model with first-order absorption.

    Parameters
    ----------
    CL:   linear clearance from the central compartment (L/h)
    V1:   central volume of distribution (L)
    Q:    inter-compartmental clearance to the first peripheral compartment (L/h)
    V2:   first peripheral volume (L)
    ka:   first-order absorption rate constant (1/h), used by oral doses
    F:    oral bioavailability (0-1)
    Q3:   inter-compartmental clearance to the second peripheral compartment (L/h)
    V3:   second peripheral volume (L)
    tlag: absorption lag time (h): oral doses reach the gut ``tlag`` hours late
    Vmax: maximum rate of saturable (Michaelis-Menten) elimination (mg/h)
    Km:   concentration at half of Vmax (mg/L)

    Total elimination rate from the central compartment is
    ``CL*C + Vmax*C/(Km + C)``. With ``Vmax = 0`` the model is linear.
    """

    name = "compartment model"
    #: Parameters a subclass's constructor takes (used by :meth:`replace` and fitting).
    param_names: tuple[str, ...] = (
        "CL", "V1", "Q", "V2", "ka", "F", "Q3", "V3", "tlag", "Vmax", "Km",
    )

    def __init__(
        self,
        CL: float,
        V1: float,
        Q: float = 0.0,
        V2: float = 1.0,
        ka: float = 1.0,
        F: float = 1.0,
        Q3: float = 0.0,
        V3: float = 1.0,
        tlag: float = 0.0,
        Vmax: float = 0.0,
        Km: float = 1.0,
    ) -> None:
        for label, value in {"V1": V1, "V2": V2, "V3": V3, "Km": Km}.items():
            if value <= 0:
                raise ValueError(f"{label} must be positive.")
        for label, value in {"CL": CL, "Q": Q, "Q3": Q3, "ka": ka, "tlag": tlag,
                             "Vmax": Vmax}.items():
            if value < 0:
                raise ValueError(f"{label} must be non-negative.")
        if CL == 0 and Vmax == 0:
            raise ValueError("Need some elimination: CL > 0 or Vmax > 0.")
        if not 0 <= F <= 1:
            raise ValueError("F must be between 0 and 1.")
        self.CL, self.V1, self.Q, self.V2 = CL, V1, Q, V2
        self.ka, self.F, self.Q3, self.V3 = ka, F, Q3, V3
        self.tlag, self.Vmax, self.Km = tlag, Vmax, Km

    # --- parameters --------------------------------------------------------
    @property
    def params(self) -> dict[str, float]:
        """The model's parameters, by the names its constructor takes."""
        return {name: getattr(self, name) for name in self.param_names}

    def replace(self, **changes: float) -> CompartmentModel:
        """A copy of the model with some parameters changed.

        >>> OneCompartment(CL=5, V=50).replace(CL=10).CL
        10
        """
        unknown = set(changes) - set(self.param_names)
        if unknown:
            raise ValueError(f"Unknown parameter(s) for {type(self).__name__}: {unknown}")
        return type(self)(**{**self.params, **changes})

    @property
    def is_linear(self) -> bool:
        return self.Vmax == 0

    # --- micro-constants ---------------------------------------------------
    @property
    def k10(self) -> float:
        """First-order elimination rate constant from the central compartment (1/h)."""
        return self.CL / self.V1

    @property
    def k12(self) -> float:
        return self.Q / self.V1

    @property
    def k21(self) -> float:
        return self.Q / self.V2

    @property
    def k13(self) -> float:
        return self.Q3 / self.V1

    @property
    def k31(self) -> float:
        return self.Q3 / self.V3

    def system_matrix(self) -> np.ndarray:
        """Matrix ``K`` of the linear part: ``dA/dt = K @ A - MM(A) + input(t)``."""
        ka, k10, k12, k21, k13, k31 = self.ka, self.k10, self.k12, self.k21, self.k13, self.k31
        return np.array(
            [
                [-ka, 0.0, 0.0, 0.0],
                [ka, -(k10 + k12 + k13), k21, k31],
                [0.0, k12, -k21, 0.0],
                [0.0, k13, 0.0, -k31],
            ]
        )

    def rhs(self, t: float, A: np.ndarray, infusion_rate: float, K: np.ndarray) -> np.ndarray:
        """Right-hand side of the ODE system."""
        dA = K @ A
        dA[CENTRAL] += infusion_rate
        if self.Vmax:
            C = max(A[CENTRAL], 0.0) / self.V1
            dA[CENTRAL] -= self.Vmax * C / (self.Km + C)
        return dA

    # --- simulation --------------------------------------------------------
    def _instant_inputs(self, regimen: Regimen) -> list[tuple[float, int, float]]:
        """(time, compartment, amount) for every dose that enters at an instant."""
        events = []
        for d in regimen:
            if d.route is Route.IV_BOLUS:
                events.append((d.time, CENTRAL, d.amount))
            elif d.route is Route.ORAL:
                events.append((d.time + self.tlag, GUT, self.F * d.amount))
        return events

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
                t_end = regimen.last_event_time + self.tlag + 24.0
        if t_eval is None:
            t_eval = np.linspace(0.0, t_end, n_points)
        t_eval = np.asarray(t_eval, dtype=float)
        t_eval = t_eval[(t_eval >= 0) & (t_eval <= t_end)]
        instants = self._instant_inputs(regimen)
        # Always sample at dose times so peaks after a bolus are captured.
        t_eval = np.unique(np.concatenate([t_eval, [e[0] for e in instants if e[0] <= t_end]]))

        # Breakpoints: every instant the input changes.
        breaks = {0.0, float(t_end)}
        breaks.update(e[0] for e in instants)
        for d in regimen:
            if d.route is Route.INFUSION:
                breaks.update((d.time, d.end_time))
        breaks = sorted(b for b in breaks if 0.0 <= b <= t_end)

        K = self.system_matrix()
        state = np.zeros(N_STATES)
        out = np.full((N_STATES, t_eval.size), np.nan)
        n_seg = len(breaks) - 1
        for i in range(n_seg):
            t0, t1 = breaks[i], breaks[i + 1]
            # Doses at t0 take effect immediately, so a sample at a dose time
            # shows the post-dose (peak) value.
            state = self._apply(state, instants, t0)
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
                args=(rate, K),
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
            out[:, :] = self._apply(state, instants, 0.0)[:, None]

        out = np.clip(out, 0.0, None)
        conc = out[CENTRAL] / self.V1
        return SimulationResult(t_eval, out, conc, regimen, self)

    @staticmethod
    def _apply(state: np.ndarray, instants: list, t: float) -> np.ndarray:
        state = state.copy()
        for time, cpt, amount in instants:
            if time == t:
                state[cpt] += amount
        return state

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v:g}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"


class OneCompartment(CompartmentModel):
    """One-compartment model: the body is a single well-mixed volume ``V``.

    >>> model = OneCompartment(CL=5, V=50)
    >>> round(float(model.half_life), 2)
    6.93
    """

    name = "one-compartment"
    param_names = ("CL", "V", "ka", "F", "tlag", "Vmax", "Km")

    def __init__(
        self,
        CL: float,
        V: float,
        ka: float = 1.0,
        F: float = 1.0,
        tlag: float = 0.0,
        Vmax: float = 0.0,
        Km: float = 1.0,
    ) -> None:
        super().__init__(CL=CL, V1=V, ka=ka, F=F, tlag=tlag, Vmax=Vmax, Km=Km)

    @property
    def V(self) -> float:
        return self.V1

    @property
    def ke(self) -> float:
        """First-order elimination rate constant (1/h)."""
        return self.k10

    @property
    def half_life(self) -> float:
        """Elimination half-life (h). With Michaelis-Menten elimination this is
        the low-concentration limit, using ``CL + Vmax/Km`` as the clearance."""
        return np.log(2) * self.V1 / (self.CL + self.Vmax / self.Km)


class TwoCompartment(CompartmentModel):
    """Two-compartment model: central (V1) and peripheral (V2) volumes
    exchanging drug with inter-compartmental clearance ``Q``."""

    name = "two-compartment"
    param_names = ("CL", "V1", "Q", "V2", "ka", "F", "tlag", "Vmax", "Km")

    def __init__(
        self,
        CL: float,
        V1: float,
        Q: float,
        V2: float,
        ka: float = 1.0,
        F: float = 1.0,
        tlag: float = 0.0,
        Vmax: float = 0.0,
        Km: float = 1.0,
    ) -> None:
        if Q <= 0:
            raise ValueError("Q must be positive for a two-compartment model.")
        super().__init__(CL=CL, V1=V1, Q=Q, V2=V2, ka=ka, F=F, tlag=tlag, Vmax=Vmax, Km=Km)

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


class ThreeCompartment(CompartmentModel):
    """Three-compartment model: a central volume (V1) exchanging with a
    shallow (V2, Q) and a deep (V3, Q3) peripheral compartment.

    Typical of drugs, such as many anaesthetics, that distribute slowly into fat.
    """

    name = "three-compartment"
    param_names = ("CL", "V1", "Q", "V2", "Q3", "V3", "ka", "F", "tlag", "Vmax", "Km")

    def __init__(
        self,
        CL: float,
        V1: float,
        Q: float,
        V2: float,
        Q3: float,
        V3: float,
        ka: float = 1.0,
        F: float = 1.0,
        tlag: float = 0.0,
        Vmax: float = 0.0,
        Km: float = 1.0,
    ) -> None:
        if Q <= 0 or Q3 <= 0:
            raise ValueError("Q and Q3 must be positive for a three-compartment model.")
        super().__init__(
            CL=CL, V1=V1, Q=Q, V2=V2, Q3=Q3, V3=V3, ka=ka, F=F, tlag=tlag, Vmax=Vmax, Km=Km
        )

    @property
    def macro_constants(self) -> tuple[float, float, float]:
        """Disposition rate constants ``(alpha, beta, gamma)`` (1/h), fastest
        first: minus the eigenvalues of the disposition part of the system."""
        K = self.system_matrix()[1:, 1:]
        lam = np.sort(-np.linalg.eigvals(K).real)[::-1]
        return float(lam[0]), float(lam[1]), float(lam[2])

    @property
    def terminal_half_life(self) -> float:
        """Half-life of the slowest (gamma) phase (h)."""
        return np.log(2) / self.macro_constants[2]

    @property
    def Vss(self) -> float:
        return self.V1 + self.V2 + self.V3
