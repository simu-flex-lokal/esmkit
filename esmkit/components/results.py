"""The results of the stock components, kW per step on the system's index unless stated otherwise."""

from dataclasses import dataclass

from ..core.series import Series


@dataclass(frozen=True, eq=False)
class GridResult:
    """The import from and the export into the grid."""

    import_kw: Series
    export_kw: Series

    @property
    def net_exchange_kw(self) -> Series:
        """The net exchange at the grid connection, positive while drawing from the grid."""
        return self.import_kw - self.export_kw


@dataclass(frozen=True, eq=False)
class SourceResult:
    """What a source supplied."""

    supply_kw: Series


@dataclass(frozen=True, eq=False)
class DemandResult:
    """What a demand drew."""

    demand_kw: Series


@dataclass(frozen=True, eq=False)
class MeterResult:
    """What a meter passed on to its downstream bus."""

    power_kw: Series


@dataclass(frozen=True, eq=False)
class PvResult:
    """The power a PV fed in, and its capacity (kWp), invested or fixed."""

    power_kw: Series
    capacity_kwp: float


@dataclass(frozen=True, eq=False)
class HeatPumpResult:
    """The electricity a heat pump drew and the heat it delivered, and its capacity (kW of heat; None: unlimited)."""

    electricity_kw: Series
    heat_kw: Series
    capacity_kw: float | None


@dataclass(frozen=True, eq=False)
class StorageResult:
    """What a storage took in and gave out, its content at the bounds of the steps (kWh, one value more than there are
    steps) and its capacity (kWh), invested or fixed."""

    charge_kw: Series
    discharge_kw: Series
    content_kwh: Series
    capacity_kwh: float
