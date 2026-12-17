"""The building: how it wires its technologies (which bus each part sits on, with which parameters), what it refuses,
and what its wiring does once solved."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from conftest import on, thermal_model

from esmkit import Battery, Building, HeatPump, InputError, Pv, System, ThermalStorage, solve
from esmkit import components as stock
from esmkit.building import (
    BACKUP_HEATER,
    BATTERY,
    ELECTRICITY_DEMAND,
    GRID,
    HEAT_PUMP,
    HOT_WATER,
    PV,
    PV_FEED,
    SPACE_HEAT,
    THERMAL_STORAGE,
    balcony_pv_key,
)
from esmkit.thermal import ThermalLoad

INDEX = pd.date_range("2026-01-05", periods=48, freq="h", tz="UTC")
SUN = on(INDEX, np.clip(np.sin(np.pi * (INDEX.hour.to_numpy() - 7) / 10), 0, None))
NIGHT_CHEAP = on(INDEX, np.where((INDEX.hour >= 22) | (INDEX.hour < 6), 0.10, 0.40))

ROOFTOP = Pv(capacity_kwp=6.0, yield_kw_per_kwp=SUN)
BALCONIES = (Pv(capacity_kwp=0.8, yield_kw_per_kwp=0.5 * SUN), Pv(capacity_kwp=0.6, yield_kw_per_kwp=0.3 * SUN))
PV_ONLY_BATTERY = Battery(capacity_kwh=6.0, power_kw=3.0, is_pv_only=True)
HEAT_PUMP_9_KW = HeatPump(capacity_kw=9.0, cop_ratio=3.0, backup_heater_kw=7.9)
BUFFER = ThermalStorage(capacity_kwh=3.489, standby_loss_kw=0.07, efficiency_ratio=0.99)


def house(**changes):
    building = Building(
        "house",
        import_price_eur_per_kwh=NIGHT_CHEAP,
        export_price_eur_per_kwh=0.08,
        electricity_demand_kw=0.5,
        pv=ROOFTOP,
        battery=PV_ONLY_BATTERY,
        heat_pump=HEAT_PUMP_9_KW,
        thermal_storage=BUFFER,
        hot_water_kw=0.3,
        space_heat=1.5,
    )
    return dataclasses.replace(building, **changes)


def bus_names(part):
    return sorted({bus.name for bus in part.buses()})


# --- the wiring ---------------------------------------------------------------------------------------------------


def test_a_heat_pump_building_has_one_heat_bus_for_space_heat_and_hot_water():
    # LL48
    parts = house().parts()
    on_heat = sorted(key for key, part in parts.items() if "house.heat_bus" in bus_names(part))
    assert on_heat == [BACKUP_HEATER, HEAT_PUMP, HOT_WATER, SPACE_HEAT, THERMAL_STORAGE]
    heat_pump = parts[HEAT_PUMP]
    assert isinstance(heat_pump, stock.HeatPump)
    assert (heat_pump.electricity_bus.name, heat_pump.capacity_kw, heat_pump.cop_ratio) == (
        "house.electricity_bus",
        9.0,
        3.0,
    )


def test_the_backup_heater_turns_each_kwh_of_electricity_into_one_of_heat_up_to_its_size():
    # D34
    heater = house().parts()[BACKUP_HEATER]
    assert isinstance(heater, stock.HeatPump)
    assert (heater.cop_ratio, heater.capacity_kw) == (1.0, 7.9)
    assert bus_names(heater) == ["house.electricity_bus", "house.heat_bus"]


def test_a_heat_pump_without_backup_heater_stands_alone():
    assert BACKUP_HEATER not in house(heat_pump=HeatPump(capacity_kw=9.0, cop_ratio=3.0)).parts()


def test_a_building_without_heat_pump_keeps_its_heat_out_of_the_electricity_system():
    # LL47
    building = house(heat_pump=None, thermal_storage=None, hot_water_kw=0.0, space_heat=None)
    assert sorted(building.parts()) == [BATTERY, ELECTRICITY_DEMAND, GRID, PV, PV_FEED]


def test_the_grid_imports_at_the_tariff_and_exports_at_the_feed_in_price():
    # LL49
    grid = house().parts()[GRID]
    assert isinstance(grid, stock.Grid)
    assert grid.import_price_eur_per_kwh is NIGHT_CHEAP
    assert grid.export_price_eur_per_kwh == 0.08
    assert (grid.max_import_kw, grid.max_export_kw) == (None, None)


def test_the_pv_has_its_size_and_may_be_curtailed():
    # LL49
    pv = house(battery=None).parts()[PV]
    assert isinstance(pv, stock.Pv)
    assert (pv.capacity_kwp, pv.is_curtailable, pv.bus.name) == (6.0, True, "house.electricity_bus")
    assert pv.yield_kw_per_kwp is SUN


def test_each_balcony_pv_is_a_pv_of_its_own_on_the_electricity_bus():
    # LL30
    parts = house(pv=None, battery=None, balcony_pv=BALCONIES).parts()
    assert PV not in parts
    balconies = [parts[balcony_pv_key(n)] for n in range(2)]
    assert [bus_names(pv) for pv in balconies] == [["house.electricity_bus"]] * 2
    assert [pv.name for pv in balconies] == ["house.balcony_pv_0", "house.balcony_pv_1"]


def test_a_battery_that_charges_from_the_pv_only_sits_with_the_pv_on_a_bus_of_its_own():
    # LL45
    parts = house(balcony_pv=BALCONIES[:1]).parts()
    assert bus_names(parts[PV]) == ["house.pv_bus"]
    assert bus_names(parts[balcony_pv_key(0)]) == ["house.electricity_bus"]
    feed = parts[PV_FEED]
    assert isinstance(feed, stock.Meter)
    assert (feed.upstream_bus.name, feed.downstream_bus.name, feed.price_eur_per_kwh) == (
        "house.pv_bus",
        "house.electricity_bus",
        0.0,
    )
    battery = parts[BATTERY]
    assert isinstance(battery, stock.Battery)
    assert (battery.charge_bus.name, battery.discharge_bus.name) == ("house.pv_bus", "house.electricity_bus")
    assert (battery.capacity_kwh, battery.charge_power_kw, battery.discharge_power_kw) == (6.0, 3.0, 3.0)


def test_a_battery_may_charge_from_the_grid_where_it_is_not_pv_only():
    parts = house(battery=Battery(capacity_kwh=6.0, power_kw=3.0)).parts()
    assert PV_FEED not in parts
    assert bus_names(parts[BATTERY]) == bus_names(parts[PV]) == ["house.electricity_bus"]


def test_the_thermal_storage_has_the_capacity_efficiency_standby_loss_and_charge_price_it_is_given():
    storage = house(thermal_storage=dataclasses.replace(BUFFER, charge_price_eur_per_kwh=0.05)).parts()[THERMAL_STORAGE]
    assert isinstance(storage, stock.ThermalStorage)
    assert (storage.capacity_kwh, storage.standby_loss_kw, storage.charge_price_eur_per_kwh) == (3.489, 0.07, 0.05)
    assert storage.charge_efficiency_ratio == storage.discharge_efficiency_ratio == 0.99
    assert storage.charge_bus == storage.discharge_bus == house().heat_bus


def test_space_heat_is_a_fixed_demand_or_the_thermal_model_on_the_heat_bus():
    assert isinstance(house().parts()[SPACE_HEAT], stock.Demand)
    model, _ = thermal_model(n=48)
    thermal = house(space_heat=model).parts()[SPACE_HEAT]
    assert isinstance(thermal, ThermalLoad)
    assert (thermal.name, thermal.heat_bus, thermal.model) == ("house.thermal_model", house().heat_bus, model)


def test_every_part_carries_the_buildings_name_so_two_buildings_share_no_label():
    names = [part.name for part in house(balcony_pv=BALCONIES).parts().values()]
    assert all(name.startswith("house.") for name in names)
    System(INDEX, (house(), house(name="flat")))


# --- what a building refuses --------------------------------------------------------------------------------------


def test_a_battery_that_charges_from_the_pv_only_needs_pv():
    # LL46
    with pytest.raises(InputError, match="charges from the PV only needs PV"):
        System(INDEX, (house(pv=None, balcony_pv=BALCONIES),))


def test_heat_needs_the_heat_pump_and_every_such_problem_is_named():
    with pytest.raises(InputError) as raised:
        System(INDEX, (house(heat_pump=None),))
    message = str(raised.value)
    assert all(f"{what} needs the heat pump" in message for what in ("a thermal storage", "space heat", "hot water"))


def test_the_problems_of_its_parts_are_named_by_part():
    off_index = on(INDEX[:24], np.ones(24))
    with pytest.raises(InputError, match=r"house\.hot_water\.profile_kw is not on the system's index"):
        System(INDEX, (house(hot_water_kw=off_index),))


# --- what the wiring does -----------------------------------------------------------------------------------------


def test_the_electricity_balances_at_the_grid_connection():
    building = house(battery=None, balcony_pv=BALCONIES)
    result = solve(System(INDEX, (building,)))[building]
    generated = result.pv.power_kw + sum(pv.power_kw for pv in result.balcony_pv)
    heat_pumps = result.heat_pump.electricity_kw + result.backup_heater.electricity_kw
    np.testing.assert_allclose(result.grid_exchange_kw, 0.5 + heat_pumps - generated, atol=1e-6)


def test_a_battery_that_charges_from_the_pv_only_never_charges_from_the_grid():
    # LL45: the night is cheap and the PV too small to fill the battery, so a battery that may charge from the grid
    # does.
    def charged(battery):
        small = Pv(capacity_kwp=0.5, yield_kw_per_kwp=SUN)
        building = house(
            pv=small, battery=battery, heat_pump=None, thermal_storage=None, hot_water_kw=0.0, space_heat=None
        )
        result = solve(System(INDEX, (building,)))[building]
        return result.battery.charge_kw, result.pv.power_kw

    charge, pv = charged(PV_ONLY_BATTERY)
    assert (charge <= pv + 1e-6).all()
    assert charge[SUN == 0].abs().max() < 1e-6
    grid_charge, _ = charged(dataclasses.replace(PV_ONLY_BATTERY, is_pv_only=False))
    assert grid_charge[SUN == 0].sum() > 1.0


def test_the_heat_pump_and_its_backup_heater_cover_the_heat_bus():
    building = house(battery=None)
    result = solve(System(INDEX, (building,)))[building]
    supplied = result.heat_pump.heat_kw + result.backup_heater.heat_kw
    stored = result.thermal_storage.charge_kw - result.thermal_storage.discharge_kw
    np.testing.assert_allclose(supplied - stored, 1.5 + 0.3, atol=1e-6)
    np.testing.assert_allclose(result.backup_heater.electricity_kw, result.backup_heater.heat_kw, atol=1e-9)


def test_the_backup_heater_covers_what_the_heat_pump_cannot():
    # D34: 9 kW of heat pump against 12 kW of space heat and hot water.
    building = house(battery=None, thermal_storage=None, space_heat=11.7)
    result = solve(System(INDEX, (building,)))[building]
    np.testing.assert_allclose(result.heat_pump.heat_kw, 9.0, atol=1e-6)
    np.testing.assert_allclose(result.backup_heater.heat_kw, 3.0, atol=1e-6)


def test_the_thermal_model_is_held_in_its_band_by_the_heat_pump():
    model, _ = thermal_model(n=48, start="2026-01-05")
    building = house(battery=None, space_heat=model)
    result = solve(System(INDEX, (building,)))[building]
    assert result.thermal is not None
    assert (result.thermal.air_temperature_c >= 20.0 - 1e-4).all()
    heat_bus = result.heat_pump.heat_kw + result.backup_heater.heat_kw
    stored = result.thermal_storage.charge_kw - result.thermal_storage.discharge_kw
    np.testing.assert_allclose(heat_bus - stored, result.thermal.heating_kw + 0.3, atol=1e-6)
