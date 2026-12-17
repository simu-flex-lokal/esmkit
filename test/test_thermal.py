"""The 5R1C thermal model against hand-computed references: the steady state of its network, its energy balance, the
comfort band it is given by parameters or by series, its cooling, and the least heat it takes on its own."""

import dataclasses

import numpy as np
import pyomo.environ as po
import pytest
from conftest import COOL_COST, HEAT_COST, PARAMETERS, on, solved, thermal_model, thermal_system

from esmkit import InputError, solve
from esmkit.thermal import (
    ComfortBand,
    ComfortSeries,
    HeatingLimit,
    NoCooling,
    ThermalGains,
    ThermalParameters,
    heat_demand,
    heating_period,
)

P = PARAMETERS
#: The conductance from the mass node to outside: the opaque elements and the door, kW/K.
H_EM = P.wall_kw_per_k + P.roof_kw_per_k + P.floor_kw_per_k + P.door_kw_per_k


def steady_state(t_air, t_e):
    """The 5R1C network in steady state, solved by hand: heat to hold t_air (kW), and t_s and t_m (°C).

    The surface sees outside through the windows and, in series, through the mass; the air through ventilation and,
    in series, through the surface.
    """
    h_ms, h_is = P.mass_surface_kw_per_k, P.surface_air_kw_per_k
    surface_out = P.window_kw_per_k + h_ms * H_EM / (h_ms + H_EM)
    t_s = (h_is * t_air + surface_out * t_e) / (h_is + surface_out)
    t_m = (h_ms * t_s + H_EM * t_e) / (h_ms + H_EM)
    heat = P.ventilation_kw_per_k * (t_air - t_e) + h_is * (t_air - t_s)
    return heat, t_s, t_m


def steady(n, outdoor_c, **changes):
    """A model at a constant outdoor temperature without gains, held at 20 °C."""
    model, index = thermal_model(n=n, comfort=ComfortBand(20.0, 20.0))
    gains = ThermalGains(mass_kw=0.0, surface_kw=0.0)
    return dataclasses.replace(model, outdoor_temperature_c=outdoor_c, gains=gains, **changes), index


def losses(model, result):
    t_e = model.outdoor_temperature_c.to_numpy()
    return (
        H_EM * (result.mass_temperature_c - t_e)
        + P.window_kw_per_k * (result.surface_temperature_c - t_e)
        + P.ventilation_kw_per_k * (result.air_temperature_c - t_e)
    )


def test_the_steady_state_is_the_heat_loss_of_the_network():
    _, result = solved(*steady(48, -5.0))
    heat, t_s, t_m = steady_state(20.0, -5.0)
    np.testing.assert_allclose(result.heating_kw, heat, atol=1e-6)
    np.testing.assert_allclose(result.surface_temperature_c, t_s, atol=1e-6)
    np.testing.assert_allclose(result.mass_temperature_c, t_m, atol=1e-6)
    assert result.cooling_kw.abs().max() < 1e-6


def test_with_tight_coupling_the_steady_state_is_transmission_plus_ventilation():
    tight = dataclasses.replace(PARAMETERS, mass_surface_kw_per_k=1e4, surface_air_kw_per_k=1e4)
    _, result = solved(*steady(24, 0.0, parameters=tight))
    expected = (H_EM + P.window_kw_per_k + P.ventilation_kw_per_k) * 20.0
    np.testing.assert_allclose(result.heating_kw, expected, rtol=1e-4)


def test_heat_and_gains_equal_the_losses_over_a_cyclic_horizon():
    model, index = thermal_model()
    _, result = solved(model, index)
    # Without an air gain the air node reuses the surface gain, so it counts twice (docs/model-deviations.md, item 1).
    gains = model.gains.mass_kw + 2 * model.gains.surface_kw
    supplied = result.heating_kw - result.cooling_kw + gains
    assert supplied.sum() == pytest.approx(losses(model, result).sum(), rel=1e-6)


def test_a_given_air_gain_replaces_the_second_surface_gain():
    model, index = thermal_model()
    air = on(index, np.full(len(index), 0.1))
    model = dataclasses.replace(model, gains=dataclasses.replace(model.gains, air_kw=air))
    _, result = solved(model, index)
    gains = model.gains.mass_kw + model.gains.surface_kw + air
    assert (result.heating_kw - result.cooling_kw + gains).sum() == pytest.approx(losses(model, result).sum(), rel=1e-6)


def test_an_initial_mass_temperature_opens_the_horizon():
    model, index = thermal_model(n=48, parameters=dataclasses.replace(PARAMETERS, initial_mass_temperature_c=15.0))
    _, result = solved(model, index)
    assert result.mass_temperature_c.iloc[0] == pytest.approx(15.0, abs=1e-6)


def test_the_model_is_an_lp_that_keeps_its_band():
    model, index = thermal_model()
    solution, result = solved(model, index)
    assert not any(var.is_binary() for var in solution.model.component_data_objects(po.Var))
    assert (result.air_temperature_c >= 20.0 - 1e-4).all()
    assert (result.air_temperature_c <= 26.0 + 1e-4).all()


def test_heat_flows_through_the_bus_and_the_energy_is_the_whole_objective():
    model, index = thermal_model()
    system, supply, load = thermal_system(model, index)
    solution = solve(system)
    result = solution[load]
    np.testing.assert_allclose(solution[supply].supply_kw, result.heating_kw, atol=1e-6)
    expected = result.heating_kw.sum() * HEAT_COST + result.cooling_kw.sum() * COOL_COST
    assert solution.objective_eur == pytest.approx(expected, rel=1e-6)


def test_every_series_off_the_index_is_named():
    model, index = thermal_model()
    with pytest.raises(InputError) as raised:
        thermal_system(model, index[:100])
    message = str(raised.value)
    assert all(name in message for name in ("outdoor_temperature_c", "gains.mass_kw", "gains.surface_kw"))


def test_the_design_capacity_defaults_to_the_maximal_load():
    assert dataclasses.replace(PARAMETERS, design_capacity_kw=None).reported_capacity_kw == PARAMETERS.max_load_kw


def test_the_parameters_refuse_every_meaningless_value_at_once():
    with pytest.raises(InputError) as raised:
        dataclasses.replace(PARAMETERS, heat_capacity_kwh_per_k=0.0, window_kw_per_k=-0.1, max_load_kw=float("nan"))
    message = str(raised.value)
    assert "heat_capacity_kwh_per_k must be positive" in message
    assert "window_kw_per_k must not be negative" in message
    assert "max_load_kw is not finite" in message


def test_a_band_with_its_floor_above_its_ceiling_is_refused():
    with pytest.raises(InputError, match="lies above its ceiling"):
        ComfortBand(22.0, 21.0)


# --- the comfort band ---------------------------------------------------------------------------------------------


def resolved(model, index):
    return model.resolved(index, 1.0)


def test_the_band_is_set_by_parameters():
    model, index = thermal_model(n=24, comfort=ComfortBand(21.0, 21.0))
    series = resolved(model, index)
    np.testing.assert_array_equal(series.lower_c, np.full(24, 21.0))
    np.testing.assert_array_equal(series.upper_c, np.full(24, 21.0))


def test_a_callers_series_is_passed_unchanged():
    model, index = thermal_model(n=24)
    lower = on(index, np.where(index.hour < 6, 17.0, 20.0))
    series = resolved(dataclasses.replace(model, comfort=ComfortSeries(lower, on(index, np.full(24, 26.0)))), index)
    np.testing.assert_array_equal(series.lower_c, lower.to_numpy())


def centred_daily_mean_below(t_e, limit_c):
    """The heating period by its definition: the mean over steps i-12 .. i+11 of an hourly t_e is below the limit."""
    means = [np.mean(t_e[max(0, i - 12) : i + 12]) for i in range(len(t_e))]
    return np.array(means) < limit_c


def test_the_heating_period_is_where_the_centred_daily_mean_stays_below_the_limit():
    t_e = np.concatenate([np.full(36, 10.0), np.full(36, 22.0), np.full(24, 12.0)])
    heating = heating_period(t_e, HeatingLimit(limit_c=17.0, window_h=24.0), step_size_h=1.0)
    np.testing.assert_array_equal(heating, centred_daily_mean_below(t_e, 17.0))
    assert heating[:30].all() and not heating[50:60].any()


def test_the_heating_window_counts_in_hours_at_any_step_length():
    hourly = np.repeat([10.0, 22.0, 10.0], 24)
    quarterly = np.repeat(hourly, 4)
    limit = HeatingLimit(limit_c=17.0, window_h=24.0)
    by_hour = heating_period(hourly, limit, step_size_h=1.0)
    by_quarter = heating_period(quarterly, limit, step_size_h=0.25)
    assert by_quarter.sum() == pytest.approx(4 * by_hour.sum(), abs=4)
    with pytest.raises(InputError, match="no whole number of steps"):
        heating_period(hourly, HeatingLimit(window_h=1.5), step_size_h=1.0)


def spring(**changes):
    """Two days at 0 °C, two at 22 °C, held at 21 °C below the heating limit of 17 °C."""
    model, index = thermal_model(n=96, comfort=ComfortBand(21.0, 21.0, HeatingLimit(17.0)))
    outdoor = on(index, np.repeat([0.0, 0.0, 22.0, 22.0], 24))
    return dataclasses.replace(model, outdoor_temperature_c=outdoor, **changes), index


def test_above_the_heating_limit_the_floor_is_released():
    model, index = spring()
    series = resolved(model, index)
    heating = heating_period(model.outdoor_temperature_c, HeatingLimit(17.0), 1.0)
    np.testing.assert_array_equal(np.isfinite(series.lower_c), heating)
    np.testing.assert_array_equal(series.lower_c[heating], 21.0)
    np.testing.assert_array_equal(series.upper_c, np.full(96, 21.0))


def test_outside_the_heating_period_the_model_draws_no_heat():
    model, index = spring(cooling=NoCooling(penalty_eur_per_kh=1.0))
    _, result = solved(model, index)
    released = ~heating_period(model.outdoor_temperature_c, HeatingLimit(17.0), 1.0)
    assert result.heating_kw[released].max() < 1e-6
    assert result.heating_kw[~released].min() > 0


# --- cooling ------------------------------------------------------------------------------------------------------


def test_without_cooling_the_heat_stays_in_and_the_soft_ceiling_reports_its_kelvin_hours():
    model, index = spring(cooling=NoCooling(penalty_eur_per_kh=1.0))
    solution, result = solved(model, index)
    assert result.cooling_kw.abs().max() < 1e-9
    assert result.comfort_violation_kh == pytest.approx(result.comfort_violation_k.sum(), rel=1e-9)
    assert result.comfort_violation_kh > 0
    heat_cost = result.heating_kw.sum() * HEAT_COST
    assert solution.objective_eur == pytest.approx(heat_cost + result.comfort_violation_kh * 1.0, rel=1e-6)


def test_with_cooling_the_ceiling_is_hard_and_the_heat_removed_is_priced():
    model, index = spring()
    solution, result = solved(model, index)
    assert result.comfort_violation_k.abs().max() < 1e-9
    assert result.cooling_kw.sum() > 0
    expected = result.heating_kw.sum() * HEAT_COST + result.cooling_kw.sum() * COOL_COST
    assert solution.objective_eur == pytest.approx(expected, rel=1e-6)


def test_negative_cooling_prices_and_penalties_are_refused():
    model, index = thermal_model(n=24, cooling=NoCooling(penalty_eur_per_kh=-1.0))
    with pytest.raises(InputError, match="must not be negative"):
        thermal_system(model, index)


# --- the model alone ----------------------------------------------------------------------------------------------


def test_alone_the_model_takes_the_least_heat_that_holds_its_band():
    model, index = steady(48, -5.0)
    heat, _, _ = steady_state(20.0, -5.0)
    result = heat_demand(model, index)
    np.testing.assert_allclose(result.heating_kw, heat, atol=1e-6)
    assert result.design_capacity_kw == PARAMETERS.design_capacity_kw


def test_the_maximal_load_bounds_the_heat_and_the_slack_is_reported():
    small = dataclasses.replace(PARAMETERS, max_load_kw=0.5)
    _, result = solved(*steady(24, -5.0, parameters=small))
    heat, _, _ = steady_state(20.0, -5.0)
    assert result.max_load_violation_kw == pytest.approx(heat - 0.5, rel=1e-6)


def test_thermal_parameters_take_the_units_in_their_names():
    names = {field.name for field in dataclasses.fields(ThermalParameters)}
    assert all(name.endswith(("_kw_per_k", "_kwh_per_k", "_kw", "_eur_per_kw", "_c")) for name in names)
