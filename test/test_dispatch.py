"""Dispatch behaviour of the stock components: storage, PV, heat pump and the thermal mass all react to prices the
way they should."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from conftest import on, solved, thermal_model, thermal_system

from esmkit import InputError, Investment, System, solve
from esmkit.components import Battery, Bus, Demand, Grid, HeatPump, Pv, Source, ThermalStorage
from esmkit.thermal import ComfortBand

ELEC = Bus("elec", carrier="electricity")
HEAT = Bus("heat", carrier="heat")


def hours(n=48):
    return pd.date_range("2010-01-01", periods=n, freq="h", tz="UTC")


def two_prices(index, cheap=0.05, expensive=0.40):
    return on(index, np.where(index.hour < 12, cheap, expensive))


def sunshine(index):
    return on(index, np.clip(np.sin((index.hour - 6) / 12 * np.pi), 0, None))


def test_battery_shifts_energy_into_expensive_hours():
    index = hours()
    price = two_prices(index)
    battery = Battery("battery", charge_bus=ELEC, discharge_bus=ELEC, capacity_kwh=10.0)
    grid = Grid("grid", bus=ELEC, import_price_eur_per_kwh=price)
    solution = solve(System(index, (grid, Demand("demand", bus=ELEC, profile_kw=1.0), battery)))
    stored = solution[battery]
    assert stored.charge_kw.sum() > 0, "the battery is never used"
    assert stored.charge_kw[price > 0.1].sum() == pytest.approx(0.0, abs=1e-6)
    assert stored.discharge_kw[price < 0.1].sum() == pytest.approx(0.0, abs=1e-6)


def test_storage_is_periodically_balanced():
    index = hours()
    battery = Battery("battery", charge_bus=ELEC, discharge_bus=ELEC, capacity_kwh=10.0)
    grid = Grid("grid", bus=ELEC, import_price_eur_per_kwh=two_prices(index))
    content = solve(System(index, (grid, Demand("demand", bus=ELEC, profile_kw=1.0), battery)))[battery].content_kwh
    assert len(content) == len(index) + 1
    assert content.iloc[0] == pytest.approx(content.iloc[-1], abs=1e-6)


def test_thermal_storage_standby_loss():
    index = hours()
    supply = Source("supply", bus=HEAT, price_eur_per_kwh=0.10)
    demand = Demand("demand", bus=HEAT, profile_kw=1.0)
    buffer = ThermalStorage(
        "buffer",
        charge_bus=HEAT,
        discharge_bus=HEAT,
        capacity_kwh=20.0,
        standby_loss_kw=0.05,
        charge_efficiency_ratio=1.0,
        discharge_efficiency_ratio=1.0,
    )
    solution = solve(System(index, (supply, demand, buffer)))
    # The standby loss is proportional to capacity, not to content, so it is unavoidable and exactly predictable:
    # everything the buffer is charged with is lost again.
    lost = solution[supply].supply_kw.sum() - solution[demand].demand_kw.sum()
    assert lost == pytest.approx(0.05 * len(index), abs=1e-6)
    assert solution[buffer].charge_kw.sum() == pytest.approx(0.05 * len(index), abs=1e-6)


def test_charge_price_keeps_a_storage_out_of_arbitrage():
    def charged(charge_price):
        index = hours()
        supply = Source("supply", bus=HEAT, price_eur_per_kwh=two_prices(index))
        buffer = ThermalStorage(
            "buffer",
            charge_bus=HEAT,
            discharge_bus=HEAT,
            capacity_kwh=20.0,
            charge_efficiency_ratio=1.0,
            discharge_efficiency_ratio=1.0,
            charge_price_eur_per_kwh=charge_price,
        )
        solution = solve(System(index, (supply, Demand("demand", bus=HEAT, profile_kw=1.0), buffer)))
        return solution[buffer].charge_kw.sum()

    assert charged(0.0) > 1.0
    # shifting earns 0.35 EUR/kWh here, less than charging costs
    assert charged(0.40) == pytest.approx(0.0, abs=1e-6)


def test_pv_self_consumption_beats_export():
    index = hours()
    sun = sunshine(index)
    grid = Grid("grid", bus=ELEC, import_price_eur_per_kwh=0.35, export_price_eur_per_kwh=0.08)
    pv = Pv("pv", bus=ELEC, yield_kw_per_kwp=sun, capacity_kwp=3.0)
    solution = solve(System(index, (grid, Demand("demand", bus=ELEC, profile_kw=1.0), pv)))
    generation, exchange = solution[pv].power_kw, solution[grid]
    assert generation.sum() > 0
    sunny = sun > 0
    assert exchange.import_kw[sunny].sum() < exchange.import_kw[~sunny].sum()
    assert exchange.export_kw.sum() == pytest.approx(np.clip(generation - 1.0, 0, None).sum(), abs=1e-6)


def test_pv_investment_sizes_to_the_optimum():
    index = hours()
    investment = Investment(capex_eur_per_unit=800.0, lifetime_a=25.0, wacc_ratio=0.05, max_capacity=10.0)
    pv = Pv("pv", bus=ELEC, yield_kw_per_kwp=sunshine(index), capacity_kwp=investment)
    grid = Grid("grid", bus=ELEC, import_price_eur_per_kwh=0.35)
    capacity = solve(System(index, (grid, Demand("demand", bus=ELEC, profile_kw=1.0), pv)))[pv].capacity_kwp
    # The optimum is interior, so the maximum is not what determines it: pin the value instead.
    assert capacity == pytest.approx(3.8637, rel=1e-3)
    assert capacity < 10.0, "max_capacity must not be the binding constraint"


def test_heat_pump_couples_two_buses():
    index = hours(24)
    cop = on(index, np.where(np.arange(24) < 12, 3.0, 0.0))
    heat_pump = HeatPump("hp", electricity_bus=ELEC, heat_bus=HEAT, cop_ratio=cop, capacity_kw=5.0)
    parts = (
        Grid("grid", bus=ELEC, import_price_eur_per_kwh=0.30),
        heat_pump,
        Source("backup", bus=HEAT, price_eur_per_kwh=10.0),
        Demand("demand", bus=HEAT, profile_kw=2.0),
    )
    result = solve(System(index, parts))[heat_pump]
    assert result.heat_kw[cop == 0].sum() == pytest.approx(0.0, abs=1e-6)
    assert result.electricity_kw[cop > 0].sum() == pytest.approx(result.heat_kw[cop > 0].sum() / 3.0, rel=1e-6)
    assert result.capacity_kw == 5.0


def test_a_heat_pump_without_capacity_needs_a_positive_cop_at_every_step():
    index = hours(24)
    cop = on(index, np.where(np.arange(24) < 12, 3.0, 0.0))
    heat_pump = HeatPump("hp", electricity_bus=ELEC, heat_bus=HEAT, cop_ratio=cop)
    with pytest.raises(InputError, match="needs a capacity"):
        System(index, (Grid("grid", bus=ELEC), heat_pump, Demand("demand", bus=HEAT, profile_kw=2.0)))


def _spiky(index):
    return on(index, np.where((index.hour >= 17) & (index.hour < 21), 1.50, 0.05))


def test_thermal_mass_preheats_before_price_spikes():
    model, index = thermal_model()
    expensive = (index.hour >= 17) & (index.hour < 21)
    _, result = solved(model, index, heat_price=_spiky(index))
    share_in_spike = result.heating_kw[expensive].sum() / result.heating_kw.sum()
    assert share_in_spike < 0.15, f"{share_in_spike:.1%} of the heat in the spike: the thermal mass is not used"
    assert result.air_temperature_c.max() > 20.0 + 1.0
    assert result.mass_temperature_c.max() - result.mass_temperature_c.min() > 0.5
    assert (result.air_temperature_c >= 20.0 - 1e-4).all()
    assert (result.air_temperature_c <= 26.0 + 1e-4).all()


def test_flexibility_reduces_cost():
    flexible, index = thermal_model()
    rigid = dataclasses.replace(flexible, comfort=ComfortBand(20.0, 20.0))
    flexible_solution, _ = solved(flexible, index, heat_price=_spiky(index))
    rigid_solution, _ = solved(rigid, index, heat_price=_spiky(index))
    assert flexible_solution.objective_eur < rigid_solution.objective_eur


def test_thermal_model_and_storage_in_one_solve():
    model, index = thermal_model()
    expensive = (index.hour >= 17) & (index.hour < 21)
    system, supply, load = thermal_system(model, index, heat_price=_spiky(index))
    buffer = ThermalStorage(
        "buffer", charge_bus=load.heat_bus, discharge_bus=load.heat_bus, capacity_kwh=30.0, standby_loss_kw=0.02
    )
    solution = solve(System(index, (*system.components, buffer)))
    supplied = solution[supply].supply_kw
    assert supplied[expensive].sum() / supplied.sum() < 0.05
    assert solution[buffer].charge_kw.sum() > 0, "the buffer is never used"
