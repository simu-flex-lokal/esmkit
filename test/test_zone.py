"""The 5R1C zone against hand-computed references: the steady state of its network, its energy balance, and the
comfort band it is given by parameters or by series."""

import numpy as np
import pyomo.environ as po
import pytest
from conftest import COOL_COST, HEAT_COST, ZONE_PARAMS, ZONE_SERIES, zone_inputs, zone_spec
from oemof import solph

from esmkit import (
    HeatingLimit,
    SpecError,
    ThermalZone5R1C,
    ZoneParameters,
    ZoneSeries,
    build_system,
    heating_period,
    node_results,
    objective_value,
    solve,
)

H = ZONE_PARAMS["H"]
#: The conductance from the mass node to outside: the opaque elements and the door, kW/K.
H_EM = H["Walls"] + H["Roof"] + H["Floor"] + ZONE_PARAMS["H_door"]


def solved(params, inputs, index, **zone_kwargs):
    es, nodes = build_system(zone_spec(params, **zone_kwargs), inputs, index)
    model, _ = solve(es)
    return model, nodes, node_results(model, nodes, index=index)["thermalzone"]


def steady_state(t_air, t_e):
    """The 5R1C network in steady state, solved by hand: heat to hold t_air (kW), and t_s and t_m (degC).

    The surface sees outside through the windows and, in series, through the mass; the air through ventilation and,
    in series, through the surface.
    """
    surface_out = H["Windows"] + ZONE_PARAMS["H_ms"] * H_EM / (ZONE_PARAMS["H_ms"] + H_EM)
    t_s = (ZONE_PARAMS["H_is"] * t_air + surface_out * t_e) / (ZONE_PARAMS["H_is"] + surface_out)
    t_m = (ZONE_PARAMS["H_ms"] * t_s + H_EM * t_e) / (ZONE_PARAMS["H_ms"] + H_EM)
    heat = H["Ventilation"] * (t_air - t_e) + ZONE_PARAMS["H_is"] * (t_air - t_s)
    return heat, t_s, t_m


def test_the_steady_state_is_the_heat_loss_of_the_network():
    params, inputs, index = zone_inputs(n=48, comfort=(20.0, 20.0))
    inputs |= {"T_e": np.full(48, -5.0), "gain_mass": np.zeros(48), "gain_surface": np.zeros(48)}
    _, _, zone = solved(params, inputs, index)
    heat, t_s, t_m = steady_state(20.0, -5.0)
    frame = zone["timeseries"]
    np.testing.assert_allclose(frame["Heating Load"], heat, atol=1e-6)
    np.testing.assert_allclose(frame["T_s"], t_s, atol=1e-6)
    np.testing.assert_allclose(frame["T_m"], t_m, atol=1e-6)
    assert frame["Cooling Load"].abs().max() < 1e-6


def test_with_tight_coupling_the_steady_state_is_transmission_plus_ventilation():
    params, inputs, index = zone_inputs(n=24, comfort=(20.0, 20.0))
    params |= {"H_ms": 1e4, "H_is": 1e4}
    inputs |= {"T_e": np.full(24, 0.0), "gain_mass": np.zeros(24), "gain_surface": np.zeros(24)}
    _, _, zone = solved(params, inputs, index)
    expected = (H_EM + H["Windows"] + H["Ventilation"]) * 20.0
    np.testing.assert_allclose(zone["timeseries"]["Heating Load"], expected, rtol=1e-4)


def test_heat_and_gains_equal_the_losses_over_a_cyclic_horizon():
    params, inputs, index = zone_inputs()
    _, _, zone = solved(params, inputs, index)
    frame = zone["timeseries"]
    t_e = inputs["T_e"]
    losses = (
        H_EM * (frame["T_m"] - t_e) + H["Windows"] * (frame["T_s"] - t_e) + H["Ventilation"] * (frame["T_air"] - t_e)
    )
    # Without gain_air the air node reuses gain_surface, so it counts twice (docs/model-deviations.md, item 1).
    gains = inputs["gain_mass"] + 2 * inputs["gain_surface"]
    supplied = frame["Heating Load"] - frame["Cooling Load"] + gains
    assert supplied.sum() == pytest.approx(losses.sum(), rel=1e-6)


def test_a_given_air_gain_replaces_the_second_surface_gain():
    params, inputs, index = zone_inputs()
    inputs["gain_air"] = np.full(len(index), 0.1)
    _, _, zone = solved(params, inputs, index, gain_air="@gain_air")
    frame = zone["timeseries"]
    t_e = inputs["T_e"]
    losses = (
        H_EM * (frame["T_m"] - t_e) + H["Windows"] * (frame["T_s"] - t_e) + H["Ventilation"] * (frame["T_air"] - t_e)
    )
    gains = inputs["gain_mass"] + inputs["gain_surface"] + inputs["gain_air"]
    assert (frame["Heating Load"] - frame["Cooling Load"] + gains).sum() == pytest.approx(losses.sum(), rel=1e-6)


def test_an_initial_mass_temperature_opens_the_horizon():
    params, inputs, index = zone_inputs(n=48)
    _, _, zone = solved(params, inputs, index, initial_T_m=15.0)
    assert zone["timeseries"]["T_m"].iloc[0] == pytest.approx(15.0, abs=1e-6)


def test_the_zone_is_an_lp_that_keeps_its_band():
    params, inputs, index = zone_inputs()
    model, _, zone = solved(params, inputs, index)
    assert not any(var.is_binary() for var in model.component_data_objects(po.Var))
    t_air = zone["timeseries"]["T_air"].to_numpy()
    assert (inputs["comfort_lb"] - 1e-4 <= t_air).all()
    assert (inputs["comfort_ub"] + 1e-4 >= t_air).all()


def test_heat_flows_through_the_bus_and_is_the_whole_objective():
    params, inputs, index = zone_inputs()
    model, nodes, zone = solved(params, inputs, index)
    supply = nodes["heat_supply"]
    from_supply = np.array([po.value(model.flow[supply, nodes["thermalzone"].heat_bus, t]) for t in model.TIMESTEPS])
    frame = zone["timeseries"]
    np.testing.assert_allclose(from_supply, frame["Heating Load"], atol=1e-6)
    expected = frame["Heating Load"].sum() * HEAT_COST + frame["Cooling Load"].sum() * COOL_COST
    assert objective_value(model) == pytest.approx(expected, rel=1e-6)


def test_series_must_match_the_time_index():
    params, inputs, index = zone_inputs()
    short = {key: values[:100] for key, values in inputs.items()}
    with pytest.raises(SpecError, match="wrong number of steps") as raised:
        build_system(zone_spec(params), short, index)
    assert all(f"{key} (100 of 168)" in str(raised.value) for key in ZONE_SERIES)


def zone_series(**changes):
    _, inputs, _ = zone_inputs()
    return ZoneSeries(**(inputs | changes))


def test_series_must_agree_with_each_other():
    with pytest.raises(SpecError, match="differing lengths"):
        zone_series(gain_mass=np.zeros(100))


def test_the_design_capacity_defaults_to_max_load():
    params = {key: value for key, value in ZONE_PARAMS.items() if key != "design_capacity"}
    assert ZoneParameters(**params).reported_capacity == ZONE_PARAMS["max_load"]


def test_the_envelope_needs_exactly_its_five_elements():
    with pytest.raises(SpecError, match=r"missing \['Ventilation'\], unknown \['Door'\]"):
        ZoneParameters(**(ZONE_PARAMS | {"H": {"Walls": 1, "Roof": 1, "Floor": 1, "Windows": 1, "Door": 1}}))


def test_a_zone_that_cannot_cool_takes_no_cool_bus():
    with pytest.raises(SpecError, match="can_cool=False"):
        ThermalZone5R1C(
            "zone",
            solph.Bus(label="heat"),
            ZoneParameters(**(ZONE_PARAMS | {"can_cool": False})),
            zone_series(),
            cool_bus=solph.Bus(label="cool"),
        )


def test_missing_zone_parameters_are_named_together():
    _, inputs, index = zone_inputs()
    params = {key: value for key, value in ZONE_PARAMS.items() if key not in ("C_m", "max_load")}
    with pytest.raises(SpecError, match="needs C_m, max_load"):
        build_system(zone_spec(params), inputs, index)


# --- the comfort band ---------------------------------------------------------------------------------------------


def built_zone(inputs, index, **zone_kwargs):
    spec = zone_spec(ZONE_PARAMS, **zone_kwargs)
    _, nodes = build_system(spec, inputs, index)
    return nodes["thermalzone"]


def test_the_band_is_set_by_parameters():
    _, inputs, index = zone_inputs(n=24)
    zone = built_zone(inputs, index, comfort_lb=21.0, comfort_ub=21.0)
    np.testing.assert_array_equal(zone.series.comfort_lb, np.full(24, 21.0))
    np.testing.assert_array_equal(zone.series.comfort_ub, np.full(24, 21.0))


def test_a_callers_series_is_passed_unchanged():
    _, inputs, index = zone_inputs(n=24)
    inputs["comfort_lb"] = np.where(index.hour < 6, 17.0, 20.0)
    zone = built_zone(inputs, index)
    np.testing.assert_array_equal(zone.series.comfort_lb, inputs["comfort_lb"])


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
    with pytest.raises(SpecError, match="no whole number of steps"):
        heating_period(hourly, HeatingLimit(window_h=1.5), step_size_h=1.0)


def test_above_the_heating_limit_the_floor_is_released():
    _, inputs, index = zone_inputs(n=96)
    inputs["T_e"] = np.repeat([0.0, 0.0, 22.0, 22.0], 24)
    zone = built_zone(inputs, index, comfort_lb=21.0, comfort_ub=21.0, heating_limit_c=17.0)
    heating = heating_period(inputs["T_e"], HeatingLimit(17.0), 1.0)
    np.testing.assert_array_equal(np.isfinite(zone.series.comfort_lb), heating)
    np.testing.assert_array_equal(zone.series.comfort_lb[heating], 21.0)
    np.testing.assert_array_equal(zone.series.comfort_ub, np.full(96, 21.0))


def test_outside_the_heating_period_the_zone_draws_no_heat():
    _, inputs, index = zone_inputs(n=96, comfort=(21.0, 21.0))
    inputs["T_e"] = np.repeat([0.0, 0.0, 22.0, 22.0], 24)
    spec = zone_spec(
        ZONE_PARAMS,
        comfort_lb=21.0,
        comfort_ub=21.0,
        heating_limit_c=17.0,
        can_cool=False,
        cool_bus=None,
        comfort_ub_penalty=1.0,
    )
    es, nodes = build_system(spec, inputs, index)
    zone = node_results(solve(es)[0], nodes, index=index)["thermalzone"]["timeseries"]
    released = ~heating_period(inputs["T_e"], HeatingLimit(17.0), 1.0)
    assert zone["Heating Load"][released].max() < 1e-6
    assert zone["Heating Load"][~released].min() > 0


@pytest.mark.parametrize(
    ("zone_kwargs", "message"),
    [
        ({"heating_limit_c": 17.0}, "applies to a scalar comfort_lb only"),
        ({"comfort_lb": 21.0, "comfort_ub": 21.0, "heating_window_h": 24.0}, "no heating_limit_c"),
    ],
    ids=["series with a limit", "window without a limit"],
)
def test_the_heating_limit_is_refused_where_it_would_be_ignored_or_change_a_series(zone_kwargs, message):
    _, inputs, index = zone_inputs(n=24)
    with pytest.raises(SpecError, match=message):
        built_zone(inputs, index, **zone_kwargs)
