"""The window-mean comfort setpoint of the thermal model: off by default, the same as the constraint written by hand,
energy neutral over a cyclic horizon, and strict about its inputs."""

import dataclasses

import numpy as np
import pyomo.environ as po
import pytest
from conftest import on, solved, thermal_model, thermal_system
from oemof import solph

from esmkit import InputError
from esmkit.core.solverutils import solve_model
from esmkit.core.system import build
from esmkit.thermal import ComfortBand, ComfortMean, NoCooling

N = 168


def _price(index):
    """A daily price with a cheap night and an expensive evening, EUR/kWh."""
    hour = index.hour.to_numpy()
    return on(index, 0.08 + 0.03 * np.sin(2 * np.pi * (hour - 9) / 24) + 0.02 * (hour == 18))


def _model(lower, upper, mean=None):
    """The model between lower and upper (°C) without cooling; `mean` is the (setpoint, window ids) pair."""
    model, index = thermal_model(n=N, comfort=ComfortBand(lower, upper), cooling=NoCooling(penalty_eur_per_kh=10.0))
    if mean is not None:
        model = dataclasses.replace(model, comfort_mean=ComfortMean(on(index, mean[0]), on(index, mean[1])))
    return model, index


def _built(lower, upper, mean=None):
    """The solph model of the thermal model on a heat supply at the daily price, built but not solved."""
    model, index = _model(lower, upper, mean)
    system, _, load = thermal_system(model, index, heat_price=_price(index))
    energy_system, built = build(system)
    return solph.Model(energy_system), built[load].nodes[0]


def _objective(model):
    solve_model(model)
    return float(po.value(model.objective))


def _days():
    return (np.arange(N) // 24).astype(float)


def test_off_by_default():
    model, _ = _built(19, 21)
    assert len(model.ThermalBlock5R1C.comfort_mean) == 0


def test_nan_setpoint_counts_nothing():
    plain, _ = _built(19, 21)
    nan, _ = _built(19, 21, mean=(np.full(N, np.nan), _days()))
    assert len(nan.ThermalBlock5R1C.comfort_mean) == 0
    assert _objective(nan) == pytest.approx(_objective(plain), rel=1e-9)


def test_matches_the_constraint_written_by_hand():
    """The component must give exactly what the prototype added to the pyomo model after building it."""
    built, _ = _built(19, 21, mean=(np.full(N, 20.0), _days()))
    by_hand, node = _built(19, 21)
    block = by_hand.ThermalBlock5R1C
    days = [list(range(d * 24, (d + 1) * 24)) for d in range(N // 24)]
    by_hand.window_mean = po.Constraint(
        range(len(days)),
        rule=lambda _model, d: (
            sum(block.T_air[node, t] - block.comfort_violation[node, t] for t in days[d]) >= 20.0 * len(days[d])
        ),
    )
    assert _objective(built) == pytest.approx(_objective(by_hand), rel=1e-8)


def _solved(lower, upper, mean=None):
    model, index = _model(lower, upper, mean)
    return solved(model, index, heat_price=_price(index))


def test_window_mean_is_met_and_band_is_used_both_ways():
    _, result = _solved(19, 21, mean=(np.full(N, 20.0), _days()))
    credit = (result.air_temperature_c - result.comfort_violation_k).to_numpy().reshape(-1, 24).mean(axis=1)
    assert (credit >= 20.0 - 1e-6).all()
    assert result.air_temperature_c.min() < 19.5 and result.air_temperature_c.max() > 20.5


def test_shifting_around_the_setpoint_costs_no_heat():
    """Over a cyclic horizon the total heat depends only on the mean air temperature, so one window over the whole
    horizon must need exactly the heat of holding the setpoint."""
    fixed_solution, fixed = _solved(20, 20)
    assert fixed.comfort_violation_kh < 1e-6
    mean_solution, mean = _solved(19, 21, mean=(np.full(N, 20.0), np.zeros(N)))
    assert mean.heating_kw.sum() == pytest.approx(fixed.heating_kw.sum(), rel=1e-6)
    assert mean_solution.objective_eur < fixed_solution.objective_eur - 1.0


def test_window_ids_need_not_be_contiguous():
    hour = np.arange(N) % 24
    awake = np.where((hour >= 6) & (hour < 22), _days(), np.nan)
    _, node = _built(19, 21, mean=(np.full(N, 20.0), awake))
    windows = node.series.windows
    assert len(windows) == N // 24
    assert all(len(steps) == 16 for steps in windows)
    assert all(6 <= t % 24 < 22 for steps in windows for t in steps)


def test_setpoint_outside_the_band_is_rejected():
    model, index = _model(19, 21, mean=(np.full(N, 21.5), _days()))
    with pytest.raises(InputError, match="outside the band"):
        thermal_system(model, index)


def test_setpoint_outside_the_band_is_fine_where_it_does_not_count():
    setpoint = np.full(N, 25.0)
    setpoint[24:] = 20.0
    windows = _days()
    windows[:24] = np.nan
    model, index = _model(19, 21, mean=(setpoint, windows))
    thermal_system(model, index)
    assert len(model.resolved(index, 1.0).windows) == N // 24 - 1


def test_setpoint_and_window_must_lie_on_the_index():
    model, index = _model(19, 21)
    short = index[:-1]
    mean = ComfortMean(on(short, np.full(N - 1, 20.0)), on(short, _days()[:-1]))
    with pytest.raises(InputError, match="comfort_mean.setpoint_c is not on the system's index"):
        thermal_system(dataclasses.replace(model, comfort_mean=mean), index)
