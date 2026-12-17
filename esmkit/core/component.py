"""What every component is made of: the buses it hangs on, the context it is built in, what it built, and its base
class."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import pandas as pd

from .errors import InputError
from .series import Profile, Values, series_of, series_problems, values_of
from .solved import Solved


@dataclass(frozen=True)
class Bus:
    """A bus, where the flows of one carrier balance; its name labels it in the model."""

    name: str
    carrier: str | None = None


@dataclass(frozen=True, eq=False)
class BuildContext:
    """What a component is built against: the solph bus of each bus, the time index and the length of a step (h)."""

    buses: Mapping[Bus, Any]
    index: pd.DatetimeIndex
    step_size_h: float

    @property
    def n_steps(self) -> int:
        """The number of steps."""
        return len(self.index)

    @property
    def hours(self) -> float:
        """Length of the modelled horizon, h."""
        return self.n_steps * self.step_size_h

    def bus(self, bus: Bus) -> Any:
        """The solph bus of `bus`."""
        if bus not in self.buses:
            raise InputError(f"Bus '{bus.name}' is not part of the system")
        return self.buses[bus]

    def with_buses(self, buses: Mapping[Bus, Any]) -> "BuildContext":
        """This context with `buses` added, for the parts of a component that lays out buses of its own."""
        return BuildContext({**self.buses, **buses}, self.index, self.step_size_h)

    def values(self, profile: Profile) -> float | Values:
        """A scalar profile as a float, a series as one value per step."""
        return values_of(profile)

    def series(self, profile: Profile) -> Values:
        """The profile as one value per step, a scalar repeated."""
        return series_of(profile, self.n_steps)


@dataclass(frozen=True, eq=False)
class Built:
    """The solph nodes a component built, and for a component made of others each part with what it built, by key."""

    nodes: tuple[Any, ...]
    parts: Mapping[str, tuple["Component[Any]", "Built"]] = field(default_factory=dict)

    def result_of(self, key: str, solved: Solved) -> Any:
        """The result of the part `key`, as its component reads it."""
        component, built = self.parts[key]
        return component.result(solved, built)


class Component[R](ABC):
    """Base of a component: built into solph nodes on the buses it names, and read back as a result of type R.

    A component is a frozen dataclass without value equality (`eq=False`): it holds series, and a solution finds its
    result by the component itself.
    """

    name: str

    def buses(self) -> tuple[Bus, ...]:
        """The buses of the system this component hangs on: its fields that are buses."""
        if not is_dataclass(self):
            return ()
        return tuple(value for item in fields(self) if isinstance(value := getattr(self, item.name), Bus))

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """What keeps this component from being built over `index`, every problem at once."""
        return series_problems(self, index, self.name)

    @abstractmethod
    def build(self, context: BuildContext) -> Built:
        """The solph nodes of this component."""

    @abstractmethod
    def result(self, solved: Solved, built: Built) -> R:
        """The result of this component from the solved model."""
