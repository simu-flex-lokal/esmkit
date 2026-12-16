"""esmkit - a component kit for building oemof-solph energy system models.

Describe the system as a `SystemSpec` (buses, components, scalars), turn it into an energy system with
`build_system(spec, inputs, timeindex)`, `solve()` it and read the flows back with `node_results()`.
"""

from . import components
from .components import (
    HeatingLimit,
    ThermalZone5R1C,
    ThermalZone5R1CBlock,
    ZoneParameters,
    ZoneSeries,
    heating_period,
    released_floor,
)
from .core.analysis import bus_flows, net_grid_exchange
from .core.base import EsmBlock, EsmComponent, assert_constraint_groups
from .core.errors import ComponentError, EsmkitError, ResultsError, SolveAttempt, SolveError, SpecError, TimeLimitError
from .core.investment import annuity_factor
from .core.profiles import resolve_profile
from .core.registry import (
    CAPACITY_PARAMETERS,
    COMPONENT_FACTORIES,
    BuildContext,
    ComponentParams,
    build_component,
    factory,
)
from .core.results import flow_series, node_results, objective_value, solve
from .core.solverutils import SolveReport, detect_solver, solver_options
from .core.spec import (
    SystemSpec,
    build_system,
    capacity_params,
    check_inputs,
    required_inputs,
    validate,
)

__all__ = [
    "CAPACITY_PARAMETERS",
    "COMPONENT_FACTORIES",
    "BuildContext",
    "ComponentError",
    "ComponentParams",
    "EsmBlock",
    "EsmComponent",
    "EsmkitError",
    "HeatingLimit",
    "ResultsError",
    "SolveAttempt",
    "SolveError",
    "SolveReport",
    "SpecError",
    "SystemSpec",
    "ThermalZone5R1C",
    "ThermalZone5R1CBlock",
    "TimeLimitError",
    "ZoneParameters",
    "ZoneSeries",
    "annuity_factor",
    "assert_constraint_groups",
    "build_component",
    "build_system",
    "bus_flows",
    "capacity_params",
    "check_inputs",
    "components",
    "detect_solver",
    "factory",
    "flow_series",
    "heating_period",
    "net_grid_exchange",
    "node_results",
    "objective_value",
    "released_floor",
    "required_inputs",
    "resolve_profile",
    "solve",
    "solver_options",
    "validate",
]
