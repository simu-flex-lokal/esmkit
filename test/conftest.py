"""A reference zone with plain inputs, and the small spec the zone tests build on."""

import numpy as np
import pandas as pd

from esmkit import SystemSpec

HEAT_COST = 0.08
COOL_COST = 0.02
ZONE_SERIES = ("T_e", "gain_mass", "gain_surface", "comfort_lb", "comfort_ub")

#: The scalars of a single-family house: conductances in kW/K, C_m in kWh/K, max_load in kW.
ZONE_PARAMS = {
    "H_ms": 3.94,
    "H_is": 2.69,
    "H_door": 0.006,
    "C_m": 8.42,
    "H": {"Walls": 0.178, "Roof": 0.092, "Floor": 0.067, "Windows": 0.096, "Ventilation": 0.087},
    "max_load": 20.0,
    "design_capacity": 20.0,
}


def hours(n, start="2026-01-05"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def daylight(index):
    """A clear winter day: 0 at night, 1 at noon UTC."""
    return np.clip(np.sin(np.pi * (index.hour.to_numpy() - 7) / 10), 0, None)


def zone_inputs(n=168, start="2026-01-05", mean_c=0.0, comfort=(20.0, 26.0)):
    """Winter days: T_e swings 4 K around `mean_c`, the sun warms mass and surface, the band is `comfort`."""
    index = hours(n, start)
    sun = daylight(index)
    inputs = {
        "T_e": mean_c + 4.0 * np.sin(2 * np.pi * (index.hour.to_numpy() - 9) / 24),
        "gain_mass": 0.2 + 0.8 * sun,
        "gain_surface": 0.3 + 0.5 * sun,
        "comfort_lb": np.full(n, comfort[0]),
        "comfort_ub": np.full(n, comfort[1]),
    }
    return dict(ZONE_PARAMS), inputs, index


def zone_spec(params, heat_cost=HEAT_COST, cool_cost=COOL_COST, **zone_kwargs):
    """One zone between a priced heat and a priced cool supply, so the objective is pure energy cost."""
    spec = SystemSpec()
    spec.add_bus("heat", carrier="heat")
    spec.add_bus("cool", carrier="cool")
    spec.add_component("heat_supply", "source", bus="heat", price=heat_cost)
    spec.add_component("cool_supply", "source", bus="cool", price=cool_cost)
    zone = {"heat_bus": "heat", "cool_bus": "cool"} | {key: "@" + key for key in ZONE_SERIES} | params | zone_kwargs
    spec.add_component("thermalzone", "zone5r1c", **zone)
    return spec
