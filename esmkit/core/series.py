"""Parameters given as one value for every step or as a series on the system's index, and the check that every
series of a component lies on that index."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

type Values = npt.NDArray[np.float64]
#: One value per step, on the system's index.
type Series = pd.Series[float]
#: A parameter that is one value for every step (a float) or one value per step (a series on the system's index).
type Profile = float | pd.Series[float]


def values_of(profile: Profile) -> float | Values:
    """A scalar profile as a float, a series as its values."""
    if isinstance(profile, pd.Series):
        return np.asarray(profile, dtype=np.float64)
    return float(profile)


def series_of(profile: Profile, n_steps: int) -> Values:
    """The profile as one value per step, a scalar repeated over `n_steps`."""
    values = values_of(profile)
    return np.full(n_steps, values) if isinstance(values, float) else values


def series_problems(value: object, index: pd.DatetimeIndex, path: str) -> list[str]:
    """Every series in `value`, in its dataclass fields and tuples, that does not lie on `index`; `path` names value
    in the messages."""
    if isinstance(value, pd.Series):
        return [] if value.index.equals(index) else [f"{path} is not on the system's index"]
    if is_dataclass(value) and not isinstance(value, type):
        return [
            problem
            for field in fields(value)
            for problem in series_problems(getattr(value, field.name), index, f"{path}.{field.name}")
        ]
    if isinstance(value, tuple):
        return [problem for i, item in enumerate(value) for problem in series_problems(item, index, f"{path}[{i}]")]
    return []


def finite_problems(profiles: Mapping[str, Profile | None], path: str) -> list[str]:
    """Every profile of `profiles` (by name) that holds a value that is not finite."""
    return [
        f"{path}.{name} is not finite everywhere"
        for name, profile in profiles.items()
        if profile is not None and not np.isfinite(values_of(profile)).all()
    ]
