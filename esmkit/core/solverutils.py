"""Solver selection and invocation: which solver, with which options, and whether it ended optimal."""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pyomo.opt as opt
from pyomo.contrib import appsi
from pyomo.contrib.appsi.base import TerminationCondition as AppsiTermination
from pyomo.opt import TerminationCondition

from .errors import SolveError, SpecError

LOGGER = logging.getLogger(__name__)

#: Tried in this order when no solver is named: commercial and faster ones first, the free HiGHS last.
DETECTED_SOLVERS = ("gurobi", "cplex", "scip", "cbc", "highs")

DEFAULT_OPTIONS: Mapping[str, Mapping[str, Any]] = {
    "gurobi": {
        "Threads": 3,
        "OptimalityTol": 1e-8,
        "Method": 2,
        "Crossover": 0,
        "Cuts": 0,
        "NodeMethod": 2,
        "IntFeasTol": 1e-9,
    },
    "cplex": {"threads": 3, "lp_method": 4, "barrier_crossover_algorithm": -1},
    "scip": {},
    "cbc": {"primalT": 1e-3},
    "highs": {},
}

#: Options a solver other than HiGHS runs with when the caller gives none.
UNGIVEN_OPTIONS: Mapping[str, Any] = {"Threads": 1, "LogFile": ""}

# Interior point without crossover or scaling: the setting that copes best with the badly conditioned models this
# kit produces.
HIGHS_OPTIONS: Mapping[str, Any] = {"solver": "ipm", "simplex_scale_strategy": "off", "run_crossover": "off"}

# Tried in order, each merged onto HIGHS_OPTIONS: the aggressive interior point setting first, then tamer ones.
HIGHS_FALLBACKS: tuple[Mapping[str, Any], ...] = (
    {},
    {"simplex_scale_strategy": "choose"},
    {"presolve": "off"},
    {"solver": "pdlp"},
)

OPTIMAL = "optimal"


@dataclass(frozen=True)
class SolveReport:
    """How a solve ended: the solver, its termination condition and the options of the run that ended so."""

    solver: str
    termination_condition: str
    options: Mapping[str, Any]


def solver_options(solver: str, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The options for `solver`: the given ones, completed by the solver's defaults."""
    if solver not in DEFAULT_OPTIONS:
        raise SpecError(f"Solver '{solver}' is unknown; use one of {', '.join(DEFAULT_OPTIONS)}")
    return {**DEFAULT_OPTIONS[solver], **(given or {})}


def detect_solver() -> str:
    """The solver to use: `$SOLVER` if set, else the first available of DETECTED_SOLVERS."""
    if "SOLVER" in os.environ:
        return os.environ["SOLVER"]
    for candidate in DETECTED_SOLVERS:
        if opt.SolverFactory(candidate).available(exception_flag=False):
            return candidate
    raise LookupError(
        "No MILP solver found. Recommended: install the free, open-source HiGHS solver via `pip install "
        "esmkit[highs]` (or `uv sync --extra highs` in this repo) - no license required. Alternatively, install a "
        "commercial solver (`pip install esmkit[gurobi]`/`uv sync --extra gurobi`, which needs a Gurobi license) or "
        "install cplex/scip/cbc separately (e.g. `apt install coinor-cbc`), and declare it with the environment "
        "variable 'SOLVER' if it isn't auto-detected."
    )


def solve_highs(model: Any, *, tee: bool = False, options: Mapping[str, Any] | None = None) -> SolveReport:
    """Solve with HiGHS, walking the fallback ladder until a run ends optimal; SolveError lists every attempt.

    Explicit `options` disable the ladder: only that one setting is tried.
    """
    if options:
        attempts = [{**HIGHS_OPTIONS, **options}]
    else:
        attempts = [{**HIGHS_OPTIONS, **fallback} for fallback in HIGHS_FALLBACKS]
    failures = []
    for number, attempt in enumerate(attempts, start=1):
        highs = appsi.solvers.Highs()
        highs.config.stream_solver = tee
        # Only an optimal attempt writes its values back into the model.
        highs.config.load_solution = False
        highs.highs_options = dict(attempt)
        results = highs.solve(model)
        if results.termination_condition == AppsiTermination.optimal:
            results.solution_loader.load_vars()
            return SolveReport("highs", OPTIMAL, attempt)
        failures.append(f"  {attempt} -> {results.termination_condition}")
        if number < len(attempts):
            LOGGER.warning(
                "HiGHS ended %s with %s, retrying with other settings.", results.termination_condition, attempt
            )
    raise SolveError("highs found no optimal solution. Settings tried:\n" + "\n".join(failures))


def solve_by_factory(model: Any, solver: str, *, tee: bool = False, options: Mapping[str, Any]) -> SolveReport:
    """Solve through pyomo's SolverFactory; SolveError unless the run ends optimal."""
    factory = opt.SolverFactory(solver)
    factory.options = dict(options)
    results = factory.solve(model, tee=tee, load_solutions=False)
    condition = results.solver.termination_condition
    if condition != TerminationCondition.optimal:
        raise SolveError(f"{solver} found no optimal solution: it ended {condition} with {dict(options)}")
    model.solutions.load_from(results)
    return SolveReport(solver, OPTIMAL, options)


def solve_model(
    model: Any, solver: str | None = None, *, tee: bool = False, options: Mapping[str, Any] | None = None
) -> SolveReport:
    """Solve a pyomo model with the given or the detected solver; SolveError unless it ends optimal."""
    solver = solver or detect_solver()
    # glpk is a MILP solver, but it does not survive these models: it is refused up front rather than allowed to
    # return a wrong or infeasible answer.
    if solver == "glpk":
        raise SpecError("Solver 'glpk' fails on badly conditioned energy system models such as the 5R1C thermal zone")
    if solver == "highs":
        return solve_highs(model, tee=tee, options=options)
    return solve_by_factory(model, solver, tee=tee, options=solver_options(solver, options or UNGIVEN_OPTIONS))
