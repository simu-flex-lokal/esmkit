"""The system as a whole: what it refuses, with every problem at once; how components are built and read back; a
component of one's own; investments; and the solution's lookups."""

from dataclasses import KW_ONLY, dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import on
from oemof import solph
from pyomo.core.base.block import ScalarBlock

from esmkit import ComponentError, InputError, Investment, ResultsError, System, annuity_factor, solve
from esmkit.components import (
    BuildContext,
    Built,
    Bus,
    Component,
    Demand,
    EsmComponent,
    Grid,
    Meter,
    Pv,
    Solved,
    Source,
    assert_constraint_groups,
)
from esmkit.core.system import build

ELEC = Bus("elec", carrier="electricity")


def hours(n=24, tz="UTC", freq="h"):
    return pd.date_range("2026-01-01", periods=n, freq=freq, tz=tz)


def grid_and_demand(demand_kw=1.0):
    return (Grid("grid", bus=ELEC, import_price_eur_per_kwh=0.3), Demand("demand", bus=ELEC, profile_kw=demand_kw))


# --- what a system refuses ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (hours(tz=None), "not in UTC"),
        (hours(tz="Europe/Berlin"), "not in UTC"),
        (hours(n=1), "at least 2"),
        (hours().delete(5), "not evenly spaced"),
    ],
    ids=["naive", "local", "one step", "gap"],
)
def test_the_index_is_a_utc_index_of_evenly_spaced_steps(index, message):
    with pytest.raises(InputError, match=message):
        System(index, grid_and_demand())


def test_every_problem_is_reported_at_once():
    index = hours()
    off_index = on(hours(n=12), np.ones(12))
    parts = (
        Grid("grid", bus=ELEC, import_price_eur_per_kwh=float("nan")),
        Demand("grid", bus=ELEC, profile_kw=off_index),
        Source("elec", bus=Bus("elec", carrier="heat")),
    )
    with pytest.raises(InputError) as raised:
        System(index, parts)
    message = str(raised.value)
    assert "2 components are named 'grid'" in message
    assert "bus 'elec' is declared with 2 carriers" in message
    assert "bus 'elec' is named like a component" in message
    assert "grid.import_price_eur_per_kwh is not finite everywhere" in message
    assert "grid.profile_kw is not on the system's index" in message


def test_nodes_that_share_a_label_are_refused():
    index = hours()
    # A grid named "x" builds the nodes "x.import" and "x.export"; a source named "x.import" collides.
    parts = (
        Grid("x", bus=ELEC, import_price_eur_per_kwh=0.3),
        Source("x.import", bus=ELEC),
        Demand("d", bus=ELEC, profile_kw=1.0),
    )
    with pytest.raises(InputError, match="share the labels x.import"):
        solve(System(index, parts))


def test_the_system_does_not_change_the_components_it_is_given():
    index = hours()
    parts = list(grid_and_demand())
    before = list(parts)
    system = System(index, parts)
    assert parts == before
    assert system.components == tuple(before)


# --- building and reading back ------------------------------------------------------------------------------------


def test_every_step_of_the_index_is_modelled():
    index = hours(n=6)
    grid, demand = grid_and_demand(demand_kw=2.0)
    solution = solve(System(index, (grid, demand)))
    assert solution[grid].import_kw.index.equals(index)
    assert solution.objective_eur == pytest.approx(6 * 2.0 * 0.3, rel=1e-9)


def test_quarter_hours_count_a_quarter_of_an_hour():
    index = hours(n=8, freq="15min")
    grid, demand = grid_and_demand(demand_kw=2.0)
    assert solve(System(index, (grid, demand))).objective_eur == pytest.approx(2 * 2.0 * 0.3, rel=1e-9)


def test_a_grid_without_export_is_one_node_and_exports_nothing():
    index = hours()
    grid, demand = grid_and_demand()
    solution = solve(System(index, (grid, demand)))
    assert solution[grid].export_kw.abs().max() == 0
    np.testing.assert_allclose(solution[grid].net_exchange_kw, 1.0)


def test_a_meter_passes_what_it_is_given():
    index = hours()
    pv_bus = Bus("pv_bus", carrier="electricity")
    pv = Pv("pv", bus=pv_bus, yield_kw_per_kwp=0.5, capacity_kwp=4.0, is_curtailable=False)
    meter = Meter("feed", upstream_bus=pv_bus, downstream_bus=ELEC)
    grid = Grid("grid", bus=ELEC, import_price_eur_per_kwh=0.3, export_price_eur_per_kwh=0.0)
    solution = solve(System(index, (pv, meter, grid, Demand("demand", bus=ELEC, profile_kw=1.0))))
    np.testing.assert_allclose(solution[meter].power_kw, 2.0)
    np.testing.assert_allclose(solution[grid].export_kw, 1.0, atol=1e-9)


def test_bus_flows_balance_and_sign_supply_positive():
    index = hours()
    grid, demand = grid_and_demand(demand_kw=1.5)
    flows = solve(System(index, (grid, demand))).bus_flows(ELEC)
    assert set(flows.columns) == {"grid.import", "demand"}
    np.testing.assert_allclose(flows["grid.import"], 1.5)
    np.testing.assert_allclose(flows["demand"], -1.5)
    np.testing.assert_allclose(flows.sum(axis=1), 0.0, atol=1e-9)


def test_a_component_outside_the_system_has_no_result():
    index = hours()
    solution = solve(System(index, grid_and_demand()))
    with pytest.raises(ResultsError, match="not part of the solved system"):
        solution[Demand("other", bus=ELEC, profile_kw=1.0)]
    with pytest.raises(ResultsError, match="touches bus 'nowhere'"):
        solution.bus_flows(Bus("nowhere"))


# --- a component of one's own -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FlatSource(Component[float]):
    """A source of one's own: unlimited supply at a constant price; its result is the energy it supplied, kWh."""

    name: str
    _: KW_ONLY
    bus: Bus
    price_eur_per_kwh: float

    def build(self, context: BuildContext) -> Built:
        flow = solph.Flow(variable_costs=self.price_eur_per_kwh)
        return Built((solph.components.Source(label=self.name, outputs={context.bus(self.bus): flow}),))

    def result(self, solved: Solved, built: Built) -> float:
        source = built.nodes[0]
        return float(solved.flow(source, next(iter(source.outputs))).sum())


def test_a_component_of_ones_own_takes_part_like_any_other():
    index = hours()
    own = FlatSource("own", bus=ELEC, price_eur_per_kwh=0.1)
    solution = solve(System(index, (own, Demand("demand", bus=ELEC, profile_kw=2.0))))
    assert solution[own] == pytest.approx(48.0)
    assert own.buses() == (ELEC,)


def test_bases_are_complete_or_uninstantiable():
    with pytest.raises(TypeError):
        Component()  # type: ignore[abstract]

    class Incomplete(EsmComponent):
        pass

    with pytest.raises(TypeError):
        Incomplete()


def test_block_without_constraint_group_is_rejected():
    class SilentBlock(ScalarBlock):
        def _create(self, group=None):
            pass

    class Silent(EsmComponent):
        def constraint_group(self):
            return SilentBlock

    with pytest.raises(ComponentError, match="silently ignore"):
        assert_constraint_groups([Silent(label="silent")])


# --- investments --------------------------------------------------------------------------------------------------


def test_annuity_factor():
    assert annuity_factor(20, 0.0) == pytest.approx(1.0 / 20)
    assert annuity_factor(20, 0.05) == pytest.approx(0.080242, abs=1e-6)


def test_investment_scaling_is_resolution_independent():
    def ep_costs(index):
        investment = Investment(capex_eur_per_unit=1000.0, lifetime_a=20.0, wacc_ratio=0.05)
        pv = Pv("pv", bus=ELEC, yield_kw_per_kwp=0.5, capacity_kwp=investment)
        _, built = build(System(index, (pv, Demand("demand", bus=ELEC, profile_kw=1.0))))
        source = built[pv].nodes[0]
        return source.outputs[next(iter(source.outputs))].investment.ep_costs[0]

    assert ep_costs(hours(n=72)) == pytest.approx(ep_costs(hours(n=288, freq="15min")), rel=1e-12)


def test_a_meaningless_investment_is_refused():
    investment = Investment(capex_eur_per_unit=-1.0, lifetime_a=0.0, min_capacity=5.0, max_capacity=1.0)
    index = hours()
    with pytest.raises(InputError) as raised:
        System(index, (*grid_and_demand(), Pv("pv", bus=ELEC, yield_kw_per_kwp=0.5, capacity_kwp=investment)))
    message = str(raised.value)
    assert "lifetime must be positive" in message
    assert "must not be negative" in message
    assert "maximum capacity lies below the minimum" in message
