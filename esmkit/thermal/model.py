"""The 5R1C thermal model of a building as the caller describes it, its series resolved over the system's index, and
its result."""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.series import Profile, Series, Values, finite_problems, series_of, series_problems
from .comfort import ComfortBand, ComfortMean, ComfortSeries, comfort_bounds, comfort_windows
from .parameters import ThermalGains, ThermalParameters

#: How far a setpoint may lie outside the band before it counts as outside, K.
SETPOINT_TOLERANCE_K = 1e-9


@dataclass(frozen=True)
class Cooling:
    """Cooling at `price_eur_per_kwh` of heat removed, free unless given (docs/model-deviations.md, item 3); the ceiling
    of the band is hard."""

    price_eur_per_kwh: float = 0.0


@dataclass(frozen=True)
class NoCooling:
    """No cooling, as in an uncooled dwelling. The ceiling of the band is soft at `penalty_eur_per_kh` per Kelvin-hour
    above it, or hard without a penalty, which makes a summer with any solar gain infeasible."""

    penalty_eur_per_kh: float | None = None


@dataclass(frozen=True, eq=False)
class ThermalSeries:
    """The series of a thermal model resolved over the system's index: the outdoor temperature (°C), the gains on the
    nodes (kW, None on the air node where it reuses the surface's), the floor and the ceiling of the band (°C), and the
    window-mean setpoint (°C) with the counted steps per window."""

    outdoor_c: Values
    gain_mass_kw: Values
    gain_surface_kw: Values
    gain_air_kw: Values | None
    lower_c: Values
    upper_c: Values
    setpoint_c: Values | None
    windows: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, eq=False, kw_only=True)
class ThermalModel5R1C:
    """The 5R1C thermal model of a building: its scalars, the outdoor temperature (°C), the heat gains on its nodes,
    the comfort band on the air temperature with an optional window-mean setpoint, and its cooling.

    Three temperatures float over the horizon, the mass, the inner surface and the air, so the thermal mass is a
    dispatchable flexibility in the same LP as storage, PV and prices: the building may pre-heat into cheap hours and
    coast through expensive ones within its band.
    """

    parameters: ThermalParameters
    outdoor_temperature_c: Profile
    gains: ThermalGains
    comfort: ComfortBand | ComfortSeries
    comfort_mean: ComfortMean | None = None
    cooling: Cooling | NoCooling = field(default_factory=Cooling)

    def problems(self, index: pd.DatetimeIndex, path: str) -> list[str]:
        """What keeps this model from being built over `index`, beyond series off the index: values that are not
        finite, negative prices, and a setpoint outside the band."""
        profiles: dict[str, Profile | None] = {
            "outdoor_temperature_c": self.outdoor_temperature_c,
            "gains.mass_kw": self.gains.mass_kw,
            "gains.surface_kw": self.gains.surface_kw,
            "gains.air_kw": self.gains.air_kw,
        }
        if isinstance(self.comfort, ComfortSeries):
            profiles["comfort.upper_c"] = self.comfort.upper_c
        problems = finite_problems(profiles, path) + self._cooling_problems(path)
        if problems or series_problems(self, index, path) or len(index) < 2:  # noqa: PLR2004 - a step needs two stamps
            return problems
        return self._setpoint_problems(self.resolved(index, (index[1] - index[0]) / pd.Timedelta(hours=1)), path)

    def resolved(self, index: pd.DatetimeIndex, step_size_h: float) -> ThermalSeries:
        """The series over `index`, a scalar repeated, the floor released outside the heating period."""
        n_steps = len(index)
        outdoor = series_of(self.outdoor_temperature_c, n_steps)
        lower, upper = comfort_bounds(self.comfort, outdoor, step_size_h)
        air = None if self.gains.air_kw is None else series_of(self.gains.air_kw, n_steps)
        mean = self.comfort_mean
        setpoint = None if mean is None else np.asarray(mean.setpoint_c, dtype=np.float64)
        return ThermalSeries(
            outdoor,
            series_of(self.gains.mass_kw, n_steps),
            series_of(self.gains.surface_kw, n_steps),
            air,
            lower,
            upper,
            setpoint,
            comfort_windows(mean),
        )

    def _cooling_problems(self, path: str) -> list[str]:
        if isinstance(self.cooling, Cooling):
            price = self.cooling.price_eur_per_kwh
            return [] if math.isfinite(price) and price >= 0 else [f"{path}: the cooling price must not be negative"]
        penalty = self.cooling.penalty_eur_per_kh
        if penalty is None or (math.isfinite(penalty) and penalty >= 0):
            return []
        return [f"{path}: the penalty above the band must not be negative"]

    @staticmethod
    def _setpoint_problems(series: ThermalSeries, path: str) -> list[str]:
        if series.setpoint_c is None:
            return []
        counted = np.zeros(len(series.setpoint_c), dtype=bool)
        counted[[step for window in series.windows for step in window]] = True
        setpoint = series.setpoint_c
        outside = counted & (
            (setpoint < series.lower_c - SETPOINT_TOLERANCE_K) | (setpoint > series.upper_c + SETPOINT_TOLERANCE_K)
        )
        if not outside.any():
            return []
        first = int(np.flatnonzero(outside)[0])
        return [
            f"{path}: the setpoint lies outside the band at {int(outside.sum())} steps, first at step {first} "
            f"({setpoint[first]} not in [{series.lower_c[first]}, {series.upper_c[first]}])"
        ]


@dataclass(frozen=True, eq=False)
class ThermalResult:
    """The solved thermal model: the temperatures of air, inner surface and mass (°C), the heat it took and the heat it
    shed into cooling (kW), how far the air lay above the ceiling (K), per step; how far the heat stayed above the
    maximal load (kW, 0 where it held), the Kelvin-hours above the ceiling (the unit EN 15251 and DIN 4108-2 state
    summer comfort in) and the capacity the model reports (kW)."""

    air_temperature_c: Series
    surface_temperature_c: Series
    mass_temperature_c: Series
    heating_kw: Series
    cooling_kw: Series
    comfort_violation_k: Series
    max_load_violation_kw: float
    comfort_violation_kh: float
    design_capacity_kw: float
