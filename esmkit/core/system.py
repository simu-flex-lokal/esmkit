"""An energy system: its components over a time index, checked as a whole, and the solph energy system built from
it."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from oemof import solph

from .base import assert_constraint_groups
from .component import BuildContext, Built, Bus, Component
from .errors import InputError

#: The fewest steps a system has: solph infers the length of the last step from the spacing of the index.
MIN_STEPS = 2


@dataclass(frozen=True, eq=False)
class System:
    """An energy system: `components` over `index`, a UTC index of evenly spaced steps.

    Refuses, with every problem at once, an index that is not such, components that share a name, a bus name used
    for two carriers or by a component, and every problem a component reports, a series off the index among them.
    """

    index: pd.DatetimeIndex
    components: Sequence[Component[Any]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))
        problems = [
            *index_problems(self.index),
            *_name_problems(self.components),
            *_bus_problems(self.components),
            *(problem for component in self.components for problem in component.problems(self.index)),
        ]
        if problems:
            raise InputError("Invalid system: " + "; ".join(problems))

    @property
    def step_size_h(self) -> float:
        """The length of a step, h."""
        return float((self.index[1] - self.index[0]) / pd.Timedelta(hours=1))

    @property
    def buses(self) -> tuple[Bus, ...]:
        """The buses the components hang on, each once, in the order they first appear."""
        return tuple(dict.fromkeys(bus for component in self.components for bus in component.buses()))


def index_problems(index: object) -> list[str]:
    """What keeps `index` from being a system's index: a UTC DatetimeIndex of at least two evenly spaced steps."""
    if not isinstance(index, pd.DatetimeIndex):
        return ["the index is no DatetimeIndex"]
    problems = []
    if index.tz is None or str(index.tz) != "UTC":
        problems.append(f"the index is not in UTC but in {index.tz}")
    if len(index) < MIN_STEPS:
        return [*problems, f"the index has {len(index)} steps, at least {MIN_STEPS} are needed"]
    spacing = np.unique(np.diff(index.asi8))
    if len(spacing) != 1 or spacing[0] <= 0:
        problems.append("the steps of the index are not evenly spaced in ascending order")
    return problems


def _name_problems(components: Iterable[Component[Any]]) -> list[str]:
    counts = Counter(component.name for component in components)
    return [f"{count} components are named '{name}'" for name, count in counts.items() if count > 1]


def _bus_problems(components: Sequence[Component[Any]]) -> list[str]:
    buses = {bus for component in components for bus in component.buses()}
    carriers = Counter(bus.name for bus in buses)
    problems = [f"bus '{name}' is declared with {count} carriers" for name, count in carriers.items() if count > 1]
    names = {component.name for component in components}
    problems += [f"bus '{bus.name}' is named like a component" for bus in sorted(buses, key=str) if bus.name in names]
    return problems


def build(system: System) -> tuple[solph.EnergySystem, dict[Component[Any], Built]]:
    """The solph energy system of `system` and what each component built.

    Refuses nodes that share a label: solph labels buses and nodes in one namespace.
    """
    # infer_last_interval closes the horizon from the index spacing, so every step of the index is modelled.
    energy_system = solph.EnergySystem(timeindex=system.index, infer_last_interval=True)
    buses = {bus: solph.Bus(label=bus.name) for bus in system.buses}
    context = BuildContext(buses, system.index, system.step_size_h)
    built = {component: component.build(context) for component in system.components}
    nodes = [*buses.values(), *(node for each in built.values() for node in each.nodes)]
    labels = Counter(str(node.label) for node in nodes)
    duplicates = sorted(label for label, count in labels.items() if count > 1)
    if duplicates:
        raise InputError(f"Nodes share the labels {', '.join(duplicates)}")
    assert_constraint_groups(nodes)
    energy_system.add(*nodes)
    return energy_system, built
