"""The technologies a building has, as `esmkit.Building` takes them: sizes, technical parameters and series, without
buses, since the building lays out its buses itself."""

from dataclasses import dataclass

from .components.stock import DEFAULT_STORAGE_EFFICIENCY
from .core.series import Profile


@dataclass(frozen=True, eq=False, kw_only=True)
class Pv:
    """A PV system of `capacity_kwp` yielding `yield_kw_per_kwp` (kW per kWp installed); where `is_curtailable`, the
    yield bounds the output, else it fixes it."""

    capacity_kwp: float
    yield_kw_per_kwp: Profile
    is_curtailable: bool = True


@dataclass(frozen=True, kw_only=True)
class Battery:
    """A battery of `capacity_kwh` charging and discharging at up to `power_kw` with the efficiency of each direction.
    Where `is_pv_only`, it charges from the building's PV only, never from the grid."""

    capacity_kwh: float
    power_kw: float
    charge_efficiency_ratio: float = DEFAULT_STORAGE_EFFICIENCY
    discharge_efficiency_ratio: float = DEFAULT_STORAGE_EFFICIENCY
    is_pv_only: bool = False


@dataclass(frozen=True, eq=False, kw_only=True)
class HeatPump:
    """A heat pump of `capacity_kw` of heat at `cop_ratio`, with an electric backup heater beside it of
    `backup_heater_kw` of heat, one kWh of heat per kWh of electricity (0: none)."""

    capacity_kw: float
    cop_ratio: Profile
    backup_heater_kw: float = 0.0


@dataclass(frozen=True, kw_only=True)
class ThermalStorage:
    """A thermal storage of `capacity_kwh` with a constant `standby_loss_kw`, `efficiency_ratio` in each direction, and
    `charge_price_eur_per_kwh` on each kWh of heat charged."""

    capacity_kwh: float
    standby_loss_kw: float = 0.0
    efficiency_ratio: float = DEFAULT_STORAGE_EFFICIENCY
    charge_price_eur_per_kwh: float = 0.0
