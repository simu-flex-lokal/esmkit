"""The comfort band on the air temperature of the thermal model: constant, released outside the heating period, or
the caller's series, and the window-mean setpoint.

The band bounds the air temperature as in Kotzur 2018 (dissertation, Sec. 3.2.2, Eqs. 3.1-3.2); the window-mean
setpoint is an extension recorded in docs/model-deviations.md.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..core.errors import InputError
from ..core.series import Series, Values

#: The floor of a step outside the heating period: none.
NO_FLOOR_C = -np.inf


@dataclass(frozen=True)
class HeatingLimit:
    """The heating limit temperature (Heizgrenztemperatur, °C) and the running-mean window over the outdoor
    temperature (h).

    German practice heats while the outdoor temperature runs below about 15 °C in a refurbished and up to 17 °C in an
    unrefurbished dwelling; a daily mean keeps the heating period from flickering on and off within a day.
    """

    limit_c: float = 17.0
    window_h: float = 24.0


def heating_period(
    outdoor_temperature_c: npt.ArrayLike, limit: HeatingLimit, step_size_h: float
) -> npt.NDArray[np.bool_]:
    """Steps inside the heating period: the centred running mean of the outdoor temperature (°C) over the window is
    below the limit."""
    steps = limit.window_h / step_size_h
    if steps < 1 or not float(steps).is_integer():
        raise InputError(f"The heating window of {limit.window_h} h is no whole number of steps of {step_size_h} h")
    outdoor = pd.Series(np.asarray(outdoor_temperature_c, dtype=np.float64))
    running = outdoor.rolling(int(steps), min_periods=1, center=True).mean()
    return (running < limit.limit_c).to_numpy()


def released_floor(lower_c: npt.ArrayLike, heating: npt.NDArray[np.bool_]) -> Values:
    """The comfort floor (°C) inside the heating period, and no floor outside it.

    Released steps drop the floor only. Nothing then obliges the building to heat, and heat costs money, so cost
    minimisation switches the heating off, as a real system does outside its heating period.
    """
    return np.where(heating, np.asarray(lower_c, dtype=np.float64), NO_FLOOR_C)


@dataclass(frozen=True)
class ComfortBand:
    """A constant band on the air temperature (°C), a setpoint where both bounds agree. With a heating limit the floor
    is released outside the heating period."""

    lower_c: float
    upper_c: float
    heating_limit: HeatingLimit | None = None

    def __post_init__(self) -> None:
        if not self.lower_c <= self.upper_c:
            raise InputError(f"The comfort band's floor {self.lower_c} °C lies above its ceiling {self.upper_c} °C")


@dataclass(frozen=True, eq=False)
class ComfortSeries:
    """The caller's bounds on the air temperature per step (°C), used unchanged; a floor that is not finite is
    none."""

    lower_c: Series
    upper_c: Series


@dataclass(frozen=True, eq=False)
class ComfortMean:
    """A setpoint met on average (°C): steps that share a window id meet the setpoint on their mean, whether or not
    they are contiguous, so the caller decides which hours may compensate each other. NaN in either series marks a
    step that does not count; where it counts, the setpoint lies inside the band."""

    setpoint_c: Series
    window_id: Series


def comfort_bounds(
    comfort: ComfortBand | ComfortSeries, outdoor_temperature_c: Values, step_size_h: float
) -> tuple[Values, Values]:
    """The floor and the ceiling per step (°C), the floor released outside the heating period of a band with a
    heating limit."""
    if isinstance(comfort, ComfortSeries):
        return np.asarray(comfort.lower_c, dtype=np.float64), np.asarray(comfort.upper_c, dtype=np.float64)
    n_steps = len(outdoor_temperature_c)
    lower, upper = np.full(n_steps, comfort.lower_c), np.full(n_steps, comfort.upper_c)
    if comfort.heating_limit is None:
        return lower, upper
    return released_floor(lower, heating_period(outdoor_temperature_c, comfort.heating_limit, step_size_h)), upper


def comfort_windows(mean: ComfortMean | None) -> tuple[tuple[int, ...], ...]:
    """The counted steps per window id, in ascending order of the id; none without a mean."""
    if mean is None:
        return ()
    setpoint, window = np.asarray(mean.setpoint_c, dtype=np.float64), np.asarray(mean.window_id, dtype=np.float64)
    steps = np.flatnonzero(np.isfinite(setpoint) & np.isfinite(window))
    ids = window[steps]
    return tuple(tuple(int(step) for step in steps[ids == each]) for each in np.unique(ids))
