"""Solving a system at least cost, and the solution: the result of every component and the flows on a bus."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd
from oemof import solph

from .component import Bus, Component
from .errors import ResultsError
from .solved import Solved
from .solverutils import SolveReport, solve_model
from .system import System, build


@dataclass(frozen=True, eq=False)
class Solution:
    """A solved system: the result of each component, the objective (EUR), the report of the solve and the model."""

    system: System
    results: Mapping[Component[Any], Any]
    objective_eur: float
    report: SolveReport
    model: Any

    def __getitem__[R](self, component: Component[R]) -> R:
        """The result of `component`, one of the system's."""
        if component not in self.results:
            raise ResultsError(f"Component '{component.name}' is not part of the solved system")
        return cast(R, self.results[component])

    def bus_flows(self, bus: Bus) -> pd.DataFrame:
        """Every flow on `bus` in kW, one column per node: into the bus positive, out of it negative.

        Generation, import and discharge are positive; demand, export and charging negative. A node doing both nets to
        one column, so a storage reads positive while discharging.
        """
        solved = Solved(self.model, self.system.index)
        columns: dict[str, pd.Series[float]] = {}
        for source, target in self.model.flows:
            if str(source.label) == bus.name:
                label, flow = str(target.label), -solved.flow(source, target)
            elif str(target.label) == bus.name:
                label, flow = str(source.label), solved.flow(source, target)
            else:
                continue
            columns[label] = columns[label] + flow if label in columns else flow
        if not columns:
            raise ResultsError(f"No node of the system touches bus '{bus.name}'")
        return pd.DataFrame(columns, index=self.system.index)


def solve(
    system: System,
    solver: str | None = None,
    *,
    tee: bool = False,
    options: Mapping[str, Any] | None = None,
    time_limit_s: float | None = None,
) -> Solution:
    """`system` operated at least cost; SolveError unless the solve ends optimal.

    `solver` is detected when omitted, and `options` replace the solver's defaults. `time_limit_s` bounds the solve,
    every run of the HiGHS ladder together (s; None: no limit); reaching it raises TimeLimitError, a SolveError.
    """
    energy_system, built = build(system)
    model = solph.Model(energy_system)
    report = solve_model(model, solver=solver, tee=tee, options=options, time_limit_s=time_limit_s)
    solved = Solved(model, system.index)
    results = {component: component.result(solved, built[component]) for component in system.components}
    return Solution(system, results, solved.value(model.objective), report, model)
