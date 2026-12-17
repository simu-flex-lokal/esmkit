"""The scalars of the 5R1C thermal model of a building and the heat gains on its nodes.

The model is the building as one thermal zone per DIN EN ISO 13790, annex C, in the formulation of Schuetz et al.
2017: H_ms (`mass_surface_kw_per_k`) couples mass and surface, H_is (`surface_air_kw_per_k`) surface and air, C_m
(`heat_capacity_kwh_per_k`) is the heat capacity of the mass. The opaque elements and the door hang off the mass node
(H_tr,em, Schuetz Eq. 20), the windows off the surface node (H_tr,w, Eq. 21), ventilation off the air node (H_ve,
Eq. 22).
"""

import math
from dataclasses import dataclass, fields

from ..core.errors import InputError
from ..core.series import Profile

#: The scalars that must be positive; the others must not be negative.
_POSITIVE = ("mass_surface_kw_per_k", "surface_air_kw_per_k", "heat_capacity_kwh_per_k")


@dataclass(frozen=True, kw_only=True)
class ThermalParameters:
    """The scalars of a thermal model: conductances in kW/K, the heat capacity in kWh/K.

    `max_load_kw` is the heating and cooling power the supply can deliver; the slack above it costs
    `max_load_penalty_eur_per_kw`. `design_capacity_kw` is the capacity the result reports, `max_load_kw` where omitted.
    `initial_mass_temperature_c` (°C) pins the first mass temperature instead of closing the horizon cyclically.
    """

    mass_surface_kw_per_k: float
    surface_air_kw_per_k: float
    heat_capacity_kwh_per_k: float
    wall_kw_per_k: float
    roof_kw_per_k: float
    floor_kw_per_k: float
    window_kw_per_k: float
    ventilation_kw_per_k: float
    max_load_kw: float
    door_kw_per_k: float = 0.0
    design_capacity_kw: float | None = None
    max_load_penalty_eur_per_kw: float = 100.0
    initial_mass_temperature_c: float | None = None

    def __post_init__(self) -> None:
        problems = []
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None or item.name == "initial_mass_temperature_c":
                continue
            if not math.isfinite(value):
                problems.append(f"{item.name} is not finite")
            elif item.name in _POSITIVE and not value > 0:
                problems.append(f"{item.name} must be positive")
            elif item.name not in _POSITIVE and value < 0:
                problems.append(f"{item.name} must not be negative")
        if problems:
            raise InputError("Invalid thermal parameters: " + "; ".join(problems))

    @property
    def mass_loss_kw_per_k(self) -> float:
        """The conductance from the mass node to the outside, H_tr,em with the door, kW/K."""
        return self.wall_kw_per_k + self.roof_kw_per_k + self.floor_kw_per_k + self.door_kw_per_k

    @property
    def reported_capacity_kw(self) -> float:
        """The capacity the result reports, kW."""
        return self.max_load_kw if self.design_capacity_kw is None else self.design_capacity_kw


@dataclass(frozen=True, eq=False, kw_only=True)
class ThermalGains:
    """The solar and internal heat gains on the nodes, kW: on the mass (φ_m), the surface (φ_st) and the air (φ_ia,
    Schuetz Eq. 14). Without `air_kw` the air node reuses `surface_kw` (docs/model-deviations.md, item 1)."""

    mass_kw: Profile
    surface_kw: Profile
    air_kw: Profile | None = None
