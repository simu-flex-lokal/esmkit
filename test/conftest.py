"""A reference thermal model on winter days, and the small system the thermal tests build on."""

import dataclasses

import numpy as np
import pandas as pd

from esmkit import Solution, System, solve
from esmkit.components import Bus, Source
from esmkit.thermal import ComfortBand, Cooling, ThermalGains, ThermalLoad, ThermalModel5R1C, ThermalParameters

HEAT_COST = 0.08
COOL_COST = 0.02

#: The scalars of a single-family house: conductances in kW/K, the heat capacity in kWh/K, the maximal load in kW.
PARAMETERS = ThermalParameters(
    mass_surface_kw_per_k=3.94,
    surface_air_kw_per_k=2.69,
    heat_capacity_kwh_per_k=8.42,
    wall_kw_per_k=0.178,
    roof_kw_per_k=0.092,
    floor_kw_per_k=0.067,
    window_kw_per_k=0.096,
    ventilation_kw_per_k=0.087,
    door_kw_per_k=0.006,
    max_load_kw=20.0,
    design_capacity_kw=20.0,
)


def hours(n, start="2026-01-05"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def on(index, values):
    return pd.Series(np.asarray(values, dtype=float), index=index)


def daylight(index):
    """A clear winter day: 0 at night, 1 at noon UTC."""
    return np.clip(np.sin(np.pi * (index.hour.to_numpy() - 7) / 10), 0, None)


#: The band of the reference model, °C.
WINTER_BAND = ComfortBand(20.0, 26.0)


def thermal_model(n=168, start="2026-01-05", mean_c=0.0, comfort=WINTER_BAND, **changes):
    """Winter days: the outdoor temperature swings 4 K around `mean_c`, the sun warms mass and surface, the band is
    `comfort`, cooling costs COOL_COST. Returns the model and its index."""
    index = hours(n, start)
    sun = daylight(index)
    model = ThermalModel5R1C(
        parameters=PARAMETERS,
        outdoor_temperature_c=on(index, mean_c + 4.0 * np.sin(2 * np.pi * (index.hour.to_numpy() - 9) / 24)),
        gains=ThermalGains(mass_kw=on(index, 0.2 + 0.8 * sun), surface_kw=on(index, 0.3 + 0.5 * sun)),
        comfort=comfort,
        cooling=Cooling(price_eur_per_kwh=COOL_COST),
    )
    return dataclasses.replace(model, **changes), index


def thermal_system(model, index, heat_price=HEAT_COST):
    """The model on a heat bus fed by a priced heat supply, so the objective is pure energy cost. Returns the system,
    the supply and the load."""
    heat = Bus("heat", carrier="heat")
    supply = Source("heat_supply", bus=heat, price_eur_per_kwh=heat_price)
    load = ThermalLoad("thermal_model", heat_bus=heat, model=model)
    return System(index, (supply, load)), supply, load


def solved(model, index, heat_price=HEAT_COST) -> tuple[Solution, object]:
    """The solution of the model's system and the model's result."""
    system, _, load = thermal_system(model, index, heat_price)
    solution = solve(system)
    return solution, solution[load]
