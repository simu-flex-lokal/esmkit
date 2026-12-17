"""Solver selection and invocation: which solver, with which options, and whether it ended optimal."""

import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyomo.opt as opt
from pyomo.contrib import appsi
from pyomo.contrib.appsi.base import TerminationCondition as AppsiTermination
from pyomo.opt import TerminationCondition

from .errors import InputError, SolveAttempt, SolveError, TimeLimitError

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

#: The option each solver other than HiGHS takes its time limit from, in s.
TIME_LIMIT_OPTIONS: Mapping[str, str] = {
    "gurobi": "TimeLimit",
    "cplex": "timelimit",
    "scip": "limits/time",
    "cbc": "sec",
}

# Interior point without crossover or scaling: the setting that copes best with the badly conditioned models this
# kit produces. One thread, as every other solver runs without given options: callers solve many systems in parallel
# processes, and the interior point method runs serially.
HIGHS_OPTIONS: Mapping[str, Any] = {
    "solver": "ipm",
    "simplex_scale_strategy": "off",
    "run_crossover": "off",
    "threads": 1,
}

# Tried in order, each merged onto HIGHS_OPTIONS: the aggressive interior point setting first, then tamer ones. PDLP is
# not among them: on dispatch models where every interior point setting had failed it never ended optimal, and it ran
# for minutes up to its iteration limit before it gave up.
HIGHS_FALLBACKS: tuple[Mapping[str, Any], ...] = (
    {},
    {"simplex_scale_strategy": "choose"},
    {"presolve": "off"},
)

OPTIMAL = "optimal"
TIME_LIMIT = "maxTimeLimit"
#: Termination conditions that prove a model has no optimum under any setting: the ladder stops there.
PROOFS_WITHOUT_OPTIMUM = frozenset({"infeasible", "infeasibleOrUnbounded", "unbounded"})


@dataclass(frozen=True)
class SolveReport:
    """How a solve ended: the solver, its termination condition and the options of the run that ended so."""

    solver: str
    termination_condition: str
    options: Mapping[str, Any]


def solver_options(solver: str, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The options for `solver`: the given ones, completed by the solver's defaults."""
    if solver not in DEFAULT_OPTIONS:
        raise InputError(f"Solver '{solver}' is unknown; use one of {', '.join(DEFAULT_OPTIONS)}")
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


def solve_highs(
    model: Any, *, tee: bool = False, options: Mapping[str, Any] | None = None, time_limit_s: float | None = None
) -> SolveReport:
    """Solve with HiGHS, walking the fallback ladder until a run ends optimal; SolveError lists every attempt.

    Explicit `options` disable the ladder: only that one setting is tried. The ladder stops at a run that proves the
    model has no optimum, and at the time limit, which bounds all runs together (TimeLimitError).
    """
    settings = [{**HIGHS_OPTIONS, **options}] if options else [{**HIGHS_OPTIONS, **step} for step in HIGHS_FALLBACKS]
    deadline = None if time_limit_s is None else time.monotonic() + time_limit_s
    attempts: list[SolveAttempt] = []
    for setting in settings:
        remaining_s = None if deadline is None else max(deadline - time.monotonic(), 0.0)
        condition = _highs_run(model, setting, tee=tee, time_limit_s=remaining_s)
        if condition == OPTIMAL:
            return SolveReport("highs", OPTIMAL, setting)
        attempts.append(SolveAttempt(setting, condition))
        if condition == TIME_LIMIT or condition in PROOFS_WITHOUT_OPTIMUM:
            break
        if len(attempts) < len(settings):
            LOGGER.warning("HiGHS ended %s with %s, retrying with other settings.", condition, setting)
    raise _solve_error("highs", attempts, time_limit_s)


def _highs_run(model: Any, setting: Mapping[str, Any], *, tee: bool, time_limit_s: float | None) -> str:
    """One HiGHS run with `setting` and at most `time_limit_s`; its termination condition."""
    highs = appsi.solvers.Highs()
    highs.config.stream_solver = tee
    # Only an optimal run writes its values back into the model.
    highs.config.load_solution = False
    highs.config.time_limit = time_limit_s
    highs.highs_options = dict(setting)
    results = highs.solve(model)
    if results.termination_condition == AppsiTermination.optimal:
        results.solution_loader.load_vars()
    return str(results.termination_condition.name)


def solve_by_factory(
    model: Any, solver: str, *, tee: bool = False, options: Mapping[str, Any], time_limit_s: float | None = None
) -> SolveReport:
    """Solve through pyomo's SolverFactory, with the time limit as the solver's own option; SolveError unless the run
    ends optimal."""
    factory = opt.SolverFactory(solver)
    given = {**options} if time_limit_s is None else {**options, TIME_LIMIT_OPTIONS[solver]: time_limit_s}
    factory.options = dict(given)
    results = factory.solve(model, tee=tee, load_solutions=False)
    condition = results.solver.termination_condition
    if condition != TerminationCondition.optimal:
        raise _solve_error(solver, [SolveAttempt(given, str(condition.name))], time_limit_s)
    model.solutions.load_from(results)
    return SolveReport(solver, OPTIMAL, given)


def _solve_error(solver: str, attempts: Sequence[SolveAttempt], time_limit_s: float | None) -> SolveError:
    """The error of a solve whose runs all ended without an optimum: TimeLimitError where the last reached the limit."""
    tried = "\n".join(f"  {dict(attempt.options)} -> {attempt.termination_condition}" for attempt in attempts)
    if attempts[-1].termination_condition == TIME_LIMIT:
        message = f"{solver} found no optimal solution within the time limit of {time_limit_s:g} s"
        return TimeLimitError(f"{message}. Settings tried:\n{tried}", attempts)
    return SolveError(f"{solver} found no optimal solution. Settings tried:\n{tried}", attempts)


def solve_model(
    model: Any,
    solver: str | None = None,
    *,
    tee: bool = False,
    options: Mapping[str, Any] | None = None,
    time_limit_s: float | None = None,
) -> SolveReport:
    """Solve a pyomo model with the given or the detected solver in at most `time_limit_s` (s; None: no limit);
    SolveError unless it ends optimal, TimeLimitError where it reaches the limit first."""
    if time_limit_s is not None and not (math.isfinite(time_limit_s) and time_limit_s > 0):
        raise InputError(f"The time limit must be a positive number of seconds, got {time_limit_s}")
    solver = solver or detect_solver()
    # glpk is a MILP solver, but it does not survive these models: it is refused up front rather than allowed to
    # return a wrong or infeasible answer.
    if solver == "glpk":
        raise InputError("Solver 'glpk' fails on badly conditioned energy system models such as the 5R1C thermal model")
    if solver == "highs":
        return solve_highs(model, tee=tee, options=options, time_limit_s=time_limit_s)
    given = solver_options(solver, options or UNGIVEN_OPTIONS)
    return solve_by_factory(model, solver, tee=tee, options=given, time_limit_s=time_limit_s)
