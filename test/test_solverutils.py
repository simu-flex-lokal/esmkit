"""Solver handling: every solver's termination is checked, the HiGHS fallback ladder, explicit options, glpk."""

import pandas as pd
import pytest
from conftest import zone_inputs, zone_spec
from pyomo.opt import SolverResults, TerminationCondition

from esmkit import SolveError, SpecError, SystemSpec, build_system, node_results, solve, solver_options
from esmkit.core import solverutils

DOOMED = {"time_limit": 1e-6}


def zone_system():
    params, inputs, index = zone_inputs()
    return build_system(zone_spec(params), inputs, index)


def infeasible_system():
    """A fixed demand of 2 kW behind a grid that delivers at most 1 kW."""
    spec = SystemSpec()
    spec.add_bus("elec")
    spec.add_component("grid", "grid", bus="elec", import_price=0.3, max_import=1.0)
    spec.add_component("demand", "demand", bus="elec", profile=2.0)
    return build_system(spec, {}, pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC"))


def test_a_solve_reports_how_it_ended():
    es, _ = zone_system()
    _, report = solve(es, solver="highs")
    assert (report.solver, report.termination_condition) == ("highs", "optimal")


def test_highs_retries_with_other_settings(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", (DOOMED, {}))
    es, nodes = zone_system()
    model, report = solve(es, solver="highs")
    assert report.termination_condition == "optimal"
    assert node_results(model, nodes)["thermalzone"]["timeseries"]["Heating Load"].sum() > 0


def test_highs_reports_every_attempt_when_all_fail(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", (DOOMED, DOOMED))
    es, _ = zone_system()
    with pytest.raises(SolveError, match="no optimal solution") as raised:
        solve(es, solver="highs")
    assert str(raised.value).count("time_limit") == 2


def test_an_infeasible_model_is_a_solve_error_and_a_runtime_error():
    es, _ = infeasible_system()
    with pytest.raises(RuntimeError, match="no optimal solution"):
        solve(es, solver="highs")


def test_explicit_options_are_used_as_given(monkeypatch):
    monkeypatch.setattr(solverutils, "HIGHS_FALLBACKS", ({},))
    es, _ = zone_system()
    with pytest.raises(SolveError):
        solve(es, solver="highs", options=DOOMED)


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
    es, _ = infeasible_system()
    with pytest.raises(SolveError, match="gurobi found no optimal solution: it ended infeasible"):
        solve(es, solver="gurobi")
    assert stub.calls == [(False, False)]
    assert stub.options["Threads"] == 1


def test_given_options_complete_the_defaults_and_win():
    options = solver_options("gurobi", {"Threads": 8})
    assert options["Threads"] == 8
    assert options["Method"] == 2
    with pytest.raises(SpecError, match="unknown"):
        solver_options("lindo")


def test_glpk_is_refused_with_a_reason():
    with pytest.raises(SpecError, match="glpk"):
        solverutils.solve_model(None, solver="glpk")
