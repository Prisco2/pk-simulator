"""Dose events and dosing regimens.

Units used throughout the package: amount in mg, time in h, volume in L,
clearance in L/h and concentration in mg/L.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum


class Route(str, Enum):
    """How a dose enters the body."""

    IV_BOLUS = "iv_bolus"
    INFUSION = "infusion"
    ORAL = "oral"


@dataclass(frozen=True)
class Dose:
    """A single administration.

    Parameters
    ----------
    time:
        Time of administration (h).
    amount:
        Amount administered (mg). For oral doses this is the amount swallowed;
        the model's bioavailability ``F`` decides how much is absorbed.
    route:
        One of :class:`Route`.
    duration:
        Infusion duration (h). Required (and only allowed) for infusions.
    """

    time: float
    amount: float
    route: Route = Route.IV_BOLUS
    duration: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "route", Route(self.route))
        if self.amount < 0:
            raise ValueError("Dose amount must be non-negative.")
        if self.time < 0:
            raise ValueError("Dose time must be non-negative.")
        if self.route is Route.INFUSION:
            if self.duration is None or self.duration <= 0:
                raise ValueError("Infusions need a positive duration.")
        elif self.duration is not None:
            raise ValueError("Only infusions take a duration.")

    @property
    def rate(self) -> float:
        """Zero-order infusion rate (mg/h); 0 for non-infusions."""
        if self.route is Route.INFUSION:
            return self.amount / self.duration  # type: ignore[operator]
        return 0.0

    @property
    def end_time(self) -> float:
        """Time the dose has fully entered the body (infusions) or ``time``."""
        return self.time + (self.duration or 0.0)


@dataclass
class Regimen:
    """An ordered collection of doses."""

    doses: list[Dose] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.doses = sorted(self.doses, key=lambda d: d.time)

    def __iter__(self) -> Iterator[Dose]:
        return iter(self.doses)

    def __len__(self) -> int:
        return len(self.doses)

    def __add__(self, other: Regimen) -> Regimen:
        return Regimen(list(self.doses) + list(other.doses))

    @property
    def total_amount(self) -> float:
        return sum(d.amount for d in self.doses)

    @property
    def last_event_time(self) -> float:
        return max((d.end_time for d in self.doses), default=0.0)

    @classmethod
    def single(
        cls,
        amount: float,
        route: Route | str = Route.IV_BOLUS,
        time: float = 0.0,
        duration: float | None = None,
    ) -> Regimen:
        """A single dose."""
        return cls([Dose(time, amount, Route(route), duration)])

    @classmethod
    def repeated(
        cls,
        amount: float,
        interval: float,
        n_doses: int,
        route: Route | str = Route.IV_BOLUS,
        start: float = 0.0,
        duration: float | None = None,
        loading_dose: float | None = None,
    ) -> Regimen:
        """``n_doses`` equal doses every ``interval`` hours.

        ``loading_dose``, if given, replaces the amount of the first dose.
        """
        if n_doses < 1:
            raise ValueError("n_doses must be at least 1.")
        if interval <= 0:
            raise ValueError("interval must be positive.")
        route = Route(route)
        if route is Route.INFUSION and duration is not None and duration > interval:
            raise ValueError("Infusion duration cannot exceed the dosing interval.")
        doses = []
        for i in range(n_doses):
            amt = loading_dose if (i == 0 and loading_dose is not None) else amount
            doses.append(Dose(start + i * interval, amt, route, duration))
        return cls(doses)

    @classmethod
    def from_events(cls, events: Iterable[tuple]) -> Regimen:
        """Build from tuples ``(time, amount, route[, duration])``."""
        return cls([Dose(*e) for e in events])
