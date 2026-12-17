"""Solver handling: every solver's termination is checked, the HiGHS fallback ladder, explicit options, the time limit,
glpk."""

import pandas as pd
import pytest
from conftest import thermal_model, thermal_system
from pyomo.opt import SolverResults, TerminationCondition

from esmkit import InputError, SolveError, System, TimeLimitError, solve, solver_options
from esmkit.components import Bus, Demand, Grid
from esmkit.core import solverutils

# Ends at HiGHS's iteration limit: neither optimal nor a proof that there is no optimum, so the ladder goes on.
DOOMED = {"ipm_iteration_limit": 1}


def thermal():
    """The reference thermal model on a heat supply, and its load."""
    system, _, load = thermal_system(*thermal_model())
    return system, load


def infeasible_system():
    """A fixed demand of 2 kW behind a grid that delivers at most 1 kW."""
    elec = Bus("elec")
    parts = (
        Grid("grid", bus=elec, import_price_eur_per_kwh=0.3, max_import_kw=1.0),
        Demand("d", bus=elec, profile_kw=2.0),
    )
    return System(pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC"), parts)


def conditions(error):
    return [attempt.termination_condition for attempt in error.attempts]


def test_a_solve_reports_how_it_ended():
    report = solve(thermal()[0], solver="highs").report
    assert (report.solver, report.termination_condition) == ("highs", "optimal")


def test_highs_runs_on_one_thread():
    report = solve(thermal()[0], solver="highs").report
    assert report.options["threads"] == 1


def test_highs_retries_with_other_settings(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", (DOOMED, {}))
    system, load = thermal()
    solution = solve(system, solver="highs")
    assert solution.report.termination_condition == "optimal"
    assert solution[load].heating_kw.sum() > 0


def test_highs_reports_every_attempt_when_all_fail(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", (DOOMED, DOOMED))
    system, _ = thermal()
    with pytest.raises(SolveError, match="no optimal solution") as raised:
        solve(system, solver="highs")
    assert conditions(raised.value) == ["maxIterations", "maxIterations"]
    assert str(raised.value).count("ipm_iteration_limit") == 2


def test_highs_tries_interior_point_settings_only(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_OPTIONS", {**solverutils.HIGHS_OPTIONS, **DOOMED})
    system, _ = thermal()
    with pytest.raises(SolveError) as raised:
        solve(system, solver="highs")
    assert [attempt.options["solver"] for attempt in raised.value.attempts] == ["ipm", "ipm", "ipm"]


def test_highs_stops_where_a_run_proves_the_model_infeasible():
    system = infeasible_system()
    with pytest.raises(SolveError) as raised:
        solve(system, solver="highs")
    assert conditions(raised.value) == ["infeasible"]
    assert not isinstance(raised.value, TimeLimitError)


def test_an_infeasible_model_is_a_solve_error_and_a_runtime_error():
    system = infeasible_system()
    with pytest.raises(RuntimeError, match="no optimal solution"):
        solve(system, solver="highs")


def test_a_solve_that_reaches_its_time_limit_ends_with_a_time_limit_error():
    system, _ = thermal()
    with pytest.raises(TimeLimitError, match="no optimal solution within the time limit of 1e-06 s") as raised:
        solve(system, solver="highs", time_limit_s=1e-6)
    assert conditions(raised.value) == ["maxTimeLimit"]
    assert isinstance(raised.value, SolveError)


def test_the_time_limit_holds_with_explicit_options():
    system, _ = thermal()
    with pytest.raises(TimeLimitError):
        solve(system, solver="highs", options={"simplex_scale_strategy": "choose"}, time_limit_s=1e-6)


def test_a_time_limit_must_be_positive():
    system, _ = thermal()
    with pytest.raises(InputError, match="time limit"):
        solve(system, solver="highs", time_limit_s=0.0)


def test_explicit_options_are_used_as_given(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", ({},))
    system, _ = thermal()
    with pytest.raises(SolveError) as raised:
        solve(system, solver="highs", options=DOOMED)
    assert conditions(raised.value) == ["maxIterations"]


class StubSolver:
    """A SolverFactory product that ends with `condition` and records how it was called."""

    def __init__(self, condition):
        self.condition = condition
        self.options = {}
        self.calls = []

    def solve(self, _model, tee, load_solutions):
        self.calls.append((tee, load_solutions))
        results = SolverResults()
        results.solver.termination_condition = self.condition
        return results


def test_every_other_solver_is_checked_for_its_termination(monkeypatch):
    stub = StubSolver(TerminationCondition.infeasible)
    monkeypatch.setattr(solverutils.opt, "SolverFactory", lambda _name: stub)
    system = infeasible_system()
    with pytest.raises(SolveError, match="gurobi found no optimal solution") as raised:
        solve(system, solver="gurobi")
    assert stub.calls == [(False, False)]
    assert stub.options["Threads"] == 1
    assert conditions(raised.value) == ["infeasible"]


@pytest.mark.parametrize(
    ("solver", "option"), [("gurobi", "TimeLimit"), ("cplex", "timelimit"), ("scip", "limits/time"), ("cbc", "sec")]
)
def test_every_other_solver_gets_the_time_limit_as_its_own_option(monkeypatch, solver, option):
    stub = StubSolver(TerminationCondition.maxTimeLimit)
    monkeypatch.setattr(solverutils.opt, "SolverFactory", lambda _name: stub)
    system, _ = thermal()
    with pytest.raises(TimeLimitError, match=f"{solver} found no optimal solution within the time limit of 60 s"):
        solve(system, solver=solver, time_limit_s=60.0)
    assert stub.options[option] == 60.0


def test_given_options_complete_the_defaults_and_win():
    options = solver_options("gurobi", {"Threads": 8})
    assert options["Threads"] == 8
    assert options["Method"] == 2
    with pytest.raises(InputError, match="unknown"):
        solver_options("lindo")


def test_glpk_is_refused_with_a_reason():
    with pytest.raises(InputError, match="glpk"):
        solverutils.solve_model(None, solver="glpk")
