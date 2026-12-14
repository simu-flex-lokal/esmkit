"""Parameters given as a scalar or as a time series, and the `"@key"` references into the inputs mapping."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .errors import SpecError

#: Marks a parameter as a reference into the inputs mapping, as in `"@price"`.
PROFILE_PREFIX = "@"

type Series = npt.NDArray[np.float64]
type Profile = float | Series


def reference_key(value: Any) -> str | None:
    """The input key a `"@key"` reference names, or None for any other value."""
    if isinstance(value, str) and value.startswith(PROFILE_PREFIX):
        return value[len(PROFILE_PREFIX) :]
    return None


def resolve_profile(value: Any, inputs: Mapping[str, Any], n_steps: int, name: str = "") -> Profile:
    """A scalar parameter as a float, a series parameter as `n_steps` floats; `"@key"` is looked up in `inputs`.

    `name` labels the parameter in error messages.
    """
    if isinstance(value, str):
        key = reference_key(value)
        if key is None:
            raise SpecError(f"String parameter '{value}' of {name} must be an input reference starting with '@'")
        if inputs.get(key) is None:
            raise SpecError(f"Profile reference '{value}' of {name} is not in the inputs mapping")
        value = inputs[key]
    if isinstance(value, pd.Series | pd.DataFrame | pd.Index):
        value = value.to_numpy()
    if np.ndim(value) == 0:
        return float(value)
    values = np.asarray(value, dtype=float).ravel()
    if len(values) != n_steps:
        raise SpecError(f"Profile of {name} has {len(values)} values, expected {n_steps}")
    return values
