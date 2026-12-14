"""The serialisable system description, its validation, and the builder that turns it into a solph energy system."""

import copy
import json
from collections.abc import Mapping
from typing import Any, Self

import pandas as pd
from oemof import solph

from .base import assert_constraint_groups
from .errors import SpecError
from .profiles import reference_key
from .registry import BuildContext, ComponentParams, build_component, component_problems

#: Bumped whenever the serialised layout changes; `from_dict` refuses others.
SPEC_VERSION = "1"


class SystemSpec:
    """Topology and scalar parameters of an energy system.

    A spec holds no time series: a parameter that varies over time is a `"@key"` string resolved against the
    inputs mapping at build time, which keeps a spec JSON-serialisable and exchangeable.
    """

    def __init__(
        self, buses: Mapping[str, dict[str, Any]] | None = None, components: Mapping[str, dict[str, Any]] | None = None
    ) -> None:
        self.buses: dict[str, dict[str, Any]] = dict(buses or {})
        self.components: dict[str, dict[str, Any]] = dict(components or {})

    def add_bus(self, name: str, carrier: str | None = None) -> str:
        """Declare a bus and return its name."""
        if name in self.buses:
            raise SpecError(f"Duplicate bus '{name}'")
        self.buses[name] = {"carrier": carrier}
        return name

    def add_component(self, name: str, type: str, **params: Any) -> str:
        """Declare a component of a registered type and return its name."""
        if name in self.components:
            raise SpecError(f"Duplicate component '{name}'")
        self.components[name] = dict(params, type=type)
        return name

    def copy(self) -> Self:
        """An independent deep copy of this spec."""
        return type(self)(copy.deepcopy(self.buses), copy.deepcopy(self.components))

    def to_dict(self) -> dict[str, Any]:
        """The spec as a plain, JSON-ready dict."""
        return {
            "version": SPEC_VERSION,
            "buses": copy.deepcopy(self.buses),
            "components": copy.deepcopy(self.components),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Rebuild a spec from its dict form, refusing an unreadable spec version."""
        version = data.get("version", SPEC_VERSION)
        if str(version) != SPEC_VERSION:
            raise SpecError(f"Spec version '{version}' cannot be read by esmkit, which speaks version '{SPEC_VERSION}'")
        return cls(buses=data.get("buses"), components=data.get("components"))

    def to_json(self, **kwargs: Any) -> str:
        """The spec as JSON; keyword arguments go to `json.dumps`."""
        return json.dumps(self.to_dict(), sort_keys=True, **kwargs)

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Rebuild a spec from its JSON form."""
        return cls.from_dict(json.loads(text))

    def __repr__(self) -> str:
        return f"SystemSpec({len(self.buses)} buses, {len(self.components)} components)"


def as_spec(spec: SystemSpec | Mapping[str, Any]) -> SystemSpec:
    """`spec` as a SystemSpec; a dict is read with `SystemSpec.from_dict`."""
    return spec if isinstance(spec, SystemSpec) else SystemSpec.from_dict(spec)


def capacity_params(value: Any) -> dict[str, Any]:
    """A capacity given as a scalar or as a dict of investment parameters, as a params dict."""
    if isinstance(value, dict):
        return dict(value)
    return {"capacity": value}


def required_inputs(spec: SystemSpec | Mapping[str, Any]) -> list[str]:
    """The sorted input keys the spec references through `"@key"`."""
    keys = {
        key
        for params in as_spec(spec).components.values()
        for value in params.values()
        if (key := reference_key(value)) is not None
    }
    return sorted(keys)


def _is_bus_key(key: str) -> bool:
    """Whether a parameter names a bus: by convention it is `bus`, starts with `bus_` or ends with `_bus`."""
    return key == "bus" or key.startswith("bus_") or key.endswith("_bus")


def _component_spec_problems(name: str, params: Mapping[str, Any], buses: Mapping[str, Any]) -> list[str]:
    ctype = params.get("type")
    problems = (
        [f"component '{name}' has no 'type'"]
        if ctype is None
        else component_problems(name, ctype, [key for key in params if key != "type"])
    )
    problems += [
        f"component '{name}' refers to undeclared bus '{value}'"
        for key, value in params.items()
        if _is_bus_key(key) and value is not None and value not in buses
    ]
    return problems


def validate(spec: SystemSpec | Mapping[str, Any]) -> SystemSpec:
    """Check component types, parameters and bus references, report every problem at once, and return the spec."""
    spec = as_spec(spec)
    problems = [
        problem
        for name, params in spec.components.items()
        for problem in _component_spec_problems(name, params, spec.buses)
    ]
    if problems:
        raise SpecError("Invalid spec: " + "; ".join(problems))
    return spec


def check_inputs(spec: SystemSpec | Mapping[str, Any], inputs: Mapping[str, Any], n_steps: int) -> None:
    """Raise SpecError naming every referenced input that is missing or has not `n_steps` values."""
    missing, wrong_length = [], []
    for key in required_inputs(spec):
        value = inputs.get(key)
        if value is None:
            missing.append(key)
            continue
        if isinstance(value, pd.Series | pd.DataFrame):
            value = value.to_numpy()
        if hasattr(value, "__len__") and len(value) != n_steps:
            wrong_length.append(f"{key} ({len(value)} of {n_steps})")
    problems = []
    if missing:
        problems.append(f"the inputs mapping is missing: {', '.join(missing)}")
    if wrong_length:
        problems.append(f"inputs with the wrong number of steps: {', '.join(wrong_length)}")
    if problems:
        raise SpecError("; ".join(problems))


def build_system(
    spec: SystemSpec | Mapping[str, Any], inputs: Mapping[str, Any], timeindex: pd.DatetimeIndex
) -> tuple[solph.EnergySystem, dict[str, Any]]:
    """The solph energy system of a spec and its input series over `timeindex`.

    Validates the spec and the inputs first. Returns the energy system and a mapping of component name to the node
    it created, or to the list of nodes where it created several.
    """
    spec = validate(spec)
    check_inputs(spec, inputs, len(timeindex))
    # infer_last_interval closes the horizon from the index spacing, so every step of the index is modelled.
    energy_system = solph.EnergySystem(timeindex=timeindex, infer_last_interval=True)
    buses = {name: solph.Bus(label=name) for name in spec.buses}
    energy_system.add(*buses.values())
    context = BuildContext(buses, inputs, len(timeindex), float(energy_system.timeincrement[0]))

    nodes = {}
    for name, params in spec.components.items():
        values = {key: value for key, value in params.items() if key != "type"}
        created = build_component(params["type"], ComponentParams(name, values, context))
        energy_system.add(*created)
        nodes[name] = created[0] if len(created) == 1 else created
    assert_constraint_groups(nodes)
    return energy_system, nodes
