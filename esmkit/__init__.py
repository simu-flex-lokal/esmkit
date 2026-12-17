"""esmkit - an energy system model kit on oemof-solph.

Describe a building with its technologies, put it in a system over a UTC index, solve it at least cost and read its
result:

    house = esmkit.Building("house", import_price_eur_per_kwh=price, pv=esmkit.Pv(capacity_kwp=8.0, ...), ...)
    solution = esmkit.solve(esmkit.System(index, (house,)))
    solution[house].grid_exchange_kw

The 5R1C thermal model and its classes are in `esmkit.thermal`; the components with buses, for a topology of one's
own, in `esmkit.components`.
"""

from . import components, thermal
from .building import Building, BuildingResult
from .core.errors import ComponentError, EsmkitError, InputError, ResultsError, SolveAttempt, SolveError, TimeLimitError
from .core.investment import Investment, annuity_factor
from .core.solution import Solution, solve
from .core.solverutils import SolveReport, detect_solver, solver_options
from .core.system import System
from .technologies import Battery, HeatPump, Pv, ThermalStorage

__all__ = [
    "Battery",
    "Building",
    "BuildingResult",
    "ComponentError",
    "EsmkitError",
    "HeatPump",
    "InputError",
    "Investment",
    "Pv",
    "ResultsError",
    "SolveAttempt",
    "SolveError",
    "SolveReport",
    "Solution",
    "System",
    "ThermalStorage",
    "TimeLimitError",
    "annuity_factor",
    "components",
    "detect_solver",
    "solve",
    "solver_options",
    "thermal",
]
