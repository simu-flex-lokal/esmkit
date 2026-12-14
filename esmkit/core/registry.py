"""The registry of component factories, and the view through which a factory reads its parameters.

The registry is the kit's one piece of module-level state: the `factory` decorators fill it when their module is
imported, and afterwards it is only read. That is what lets a spec name a component type registered by a third
party, without a change to the kit.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from oemof import solph

from .errors import ComponentError, SpecError
from .investment import annuity_factor
from .profiles import Profile, Series, resolve_profile

#: The parameters that give a component a fixed size or let the optimisation size it.
CAPACITY_PARAMETERS = (
    "capacity",
    "capex_per_unit",
    "lifetime",
    "opex_fix_share",
    "min_capacity",
    "max_capacity",
    "wacc",
)
HOURS_PER_YEAR = 8760.0


@dataclass(frozen=True)
class BuildContext:
    """What every component is built against: the buses, the input series and the time grid."""

    buses: Mapping[str, solph.Bus]
    inputs: Mapping[str, Any]
    n_steps: int
    step_size_h: float

    @property
    def hours(self) -> float:
        """Length of the modelled horizon, h."""
        return self.n_steps * self.step_size_h


@dataclass(frozen=True)
class ComponentParams:
    """One component's parameters as its factory reads them, with the context it is built in."""

    name: str
    given: Mapping[str, Any]
    context: BuildContext

    def get(self, key: str, default: Any = None) -> Any:
        """The parameter `key`, or `default` where it is absent or None."""
        value = self.given.get(key)
        return default if value is None else value

    def bus(self, key: str) -> solph.Bus:
        """The bus the parameter `key` names."""
        label = self.given.get(key)
        if label is None:
            raise SpecError(f"Component '{self.name}' needs a '{key}'")
        if label not in self.context.buses:
            raise SpecError(f"Component '{self.name}' refers to unknown bus '{label}'")
        return self.context.buses[label]

    def optional_bus(self, key: str) -> solph.Bus | None:
        """The bus the parameter `key` names, or None where it is absent."""
        return None if self.given.get(key) is None else self.bus(key)

    def profile(self, key: str, default: Profile | None = None) -> Profile | None:
        """The parameter `key` as a scalar or as one value per step, or `default` where it is absent."""
        value = self.get(key, default)
        if value is None:
            return None
        return resolve_profile(value, self.context.inputs, self.context.n_steps, f"{self.name}.{key}")

    def series(self, key: str) -> Series | None:
        """As `profile`, with a scalar repeated over every step."""
        value = self.profile(key)
        if value is None:
            return None
        return np.full(self.context.n_steps, value) if np.isscalar(value) else np.asarray(value, dtype=float)

    def capacity(self) -> solph.Investment | float | None:
        """A solph Investment where `capex_per_unit` is given, else the fixed `capacity`; None is unlimited."""
        capex = self.get("capex_per_unit")
        if capex is None:
            return self.get("capacity")
        if self.get("capacity") is not None:
            raise SpecError(f"Component '{self.name}' has both a fixed 'capacity' and 'capex_per_unit'")
        lifetime = self.get("lifetime")
        if lifetime is None:
            raise SpecError(f"Component '{self.name}' has 'capex_per_unit' but no 'lifetime'")
        # Annualised costs are scaled to the modelled horizon, or a short run would pay a full year of capex
        # against a fraction of the yield.
        annual_share = annuity_factor(lifetime, self.get("wacc", 0.0)) + self.get("opex_fix_share", 0.0)
        return solph.Investment(
            ep_costs=capex * annual_share * self.context.hours / HOURS_PER_YEAR,
            minimum=self.get("min_capacity", 0.0),
            maximum=self.get("max_capacity"),
        )


type Builder = Callable[[ComponentParams], list[Any]]


@dataclass(frozen=True)
class Factory:
    """A registered component type: the function that builds its nodes, and the parameters it accepts."""

    build: Builder
    parameters: frozenset[str]


COMPONENT_FACTORIES: dict[str, Factory] = {}


def factory(name: str, parameters: Iterable[str]) -> Callable[[Builder], Builder]:
    """Register the decorated function as the builder of component type `name`, which accepts `parameters`.

    The builder takes the component's `ComponentParams` and returns a list of solph nodes; a component may expand
    into several, as `grid` does.
    """

    def register(build: Builder) -> Builder:
        if name in COMPONENT_FACTORIES:
            raise ComponentError(f"Duplicate component factory '{name}'")
        COMPONENT_FACTORIES[name] = Factory(build, frozenset(parameters))
        return build

    return register


def component_problems(name: str, ctype: str, parameters: Iterable[str]) -> list[str]:
    """What keeps component `name` of type `ctype` from being built: an unknown type or unknown parameters."""
    if ctype not in COMPONENT_FACTORIES:
        available = ", ".join(sorted(COMPONENT_FACTORIES))
        return [f"component '{name}' has unknown type '{ctype}' (available: {available})"]
    unknown = sorted(set(parameters) - COMPONENT_FACTORIES[ctype].parameters)
    if unknown:
        return [f"component '{name}' of type '{ctype}' has unknown parameters: {', '.join(unknown)}"]
    return []


def build_component(ctype: str, params: ComponentParams) -> list[Any]:
    """The solph nodes the factory of `ctype` builds from `params`."""
    problems = component_problems(params.name, ctype, params.given)
    if problems:
        raise SpecError("; ".join(problems))
    return COMPONENT_FACTORIES[ctype].build(params)
