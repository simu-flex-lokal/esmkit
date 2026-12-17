"""One building with its technologies as one component: the buses it lays out, its technologies wired on them, and
its result.

The electricity bus carries the grid connection, the household demand, the balcony PV and the PV, and the battery.
A battery that charges from the PV only sits behind a PV bus of its own, which passes the PV on to the electricity
bus, so that no grid power reaches it. With a heat pump, one heat bus serves the space heat and the hot water, with
the backup heater and the thermal storage where present. The space heat is a fixed demand or the thermal model.
"""

from dataclasses import KW_ONLY, dataclass
from typing import Any

import pandas as pd
from oemof import solph

from .components import stock
from .components.results import GridResult, HeatPumpResult, PvResult, StorageResult
from .core.component import BuildContext, Built, Bus, Component
from .core.series import Profile, Series
from .core.solved import Solved
from .technologies import Battery, HeatPump, Pv, ThermalStorage
from .thermal.load import ThermalLoad
from .thermal.model import ThermalModel5R1C, ThermalResult

#: The parts of a building by key, as `Building.parts` gives them.
GRID, ELECTRICITY_DEMAND, PV, PV_FEED, BATTERY = "grid", "electricity_demand", "pv", "pv_feed", "battery"
HEAT_PUMP, BACKUP_HEATER, THERMAL_STORAGE = "heat_pump", "backup_heater", "thermal_storage"
HOT_WATER, SPACE_HEAT = "hot_water", "space_heat"


def balcony_pv_key(number: int) -> str:
    """The key of the balcony PV `number` among the parts of a building."""
    return f"balcony_pv_{number}"


@dataclass(frozen=True, eq=False)
class BuildingResult:
    """The solved building: its grid connection, and each technology's result, None where it has none; the balcony
    PV in the order given."""

    grid: GridResult
    pv: PvResult | None
    balcony_pv: tuple[PvResult, ...]
    battery: StorageResult | None
    heat_pump: HeatPumpResult | None
    backup_heater: HeatPumpResult | None
    thermal_storage: StorageResult | None
    thermal: ThermalResult | None

    @property
    def grid_exchange_kw(self) -> Series:
        """The net exchange at the grid connection, positive while drawing from the grid, kW."""
        return self.grid.net_exchange_kw


@dataclass(frozen=True, eq=False)
class Building(Component[BuildingResult]):
    """A building with its technologies: the grid connection at `import_price_eur_per_kwh` and
    `export_price_eur_per_kwh`, the household demand, PV, balcony PV, battery, heat pump with its backup heater,
    thermal storage, hot water and space heat, a fixed demand (kW) or the thermal model.

    Hot water, space heat and thermal storage need the heat pump; a battery that charges from the PV only needs PV.
    """

    name: str
    _: KW_ONLY
    import_price_eur_per_kwh: Profile
    export_price_eur_per_kwh: Profile = 0.0
    electricity_demand_kw: Profile = 0.0
    pv: Pv | None = None
    balcony_pv: tuple[Pv, ...] = ()
    battery: Battery | None = None
    heat_pump: HeatPump | None = None
    thermal_storage: ThermalStorage | None = None
    hot_water_kw: Profile = 0.0
    space_heat: ThermalModel5R1C | Profile | None = None

    @property
    def electricity_bus(self) -> Bus:
        """The bus of the grid connection and the demand."""
        return Bus(f"{self.name}.electricity_bus", carrier="electricity")

    @property
    def pv_bus(self) -> Bus:
        """The bus of a PV whose battery charges from it only."""
        return Bus(f"{self.name}.pv_bus", carrier="electricity")

    @property
    def heat_bus(self) -> Bus:
        """The bus of the heat pump."""
        return Bus(f"{self.name}.heat_bus", carrier="heat")

    @property
    def is_pv_split(self) -> bool:
        """Whether the PV feeds a bus of its own, which the battery charges from."""
        return self.battery is not None and self.battery.is_pv_only

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """What keeps the building from being wired, else the problems of its parts."""
        problems = self._wiring_problems()
        if problems:
            return problems
        return [problem for part in self.parts().values() for problem in part.problems(index)]

    def parts(self) -> dict[str, Component[Any]]:
        """The components the building is made of, by key, on its buses."""
        parts = self._electricity_side()
        if self.heat_pump is not None:
            parts |= self._heat_side(self.heat_pump)
        return parts

    def build(self, context: BuildContext) -> Built:
        """The building's buses and the nodes of its parts on them."""
        buses = [self.electricity_bus, *([self.pv_bus] if self.is_pv_split else [])]
        buses += [self.heat_bus] if self.heat_pump is not None else []
        own = {bus: solph.Bus(label=bus.name) for bus in buses}
        inner = context.with_buses(own)
        parts = {key: (part, part.build(inner)) for key, part in self.parts().items()}
        nodes = (*own.values(), *(node for _, built in parts.values() for node in built.nodes))
        return Built(nodes, parts)

    def result(self, solved: Solved, built: Built) -> BuildingResult:
        """The result of each part."""

        def optional(key: str) -> Any:
            return built.result_of(key, solved) if key in built.parts else None

        return BuildingResult(
            grid=built.result_of(GRID, solved),
            pv=optional(PV),
            balcony_pv=tuple(built.result_of(balcony_pv_key(n), solved) for n in range(len(self.balcony_pv))),
            battery=optional(BATTERY),
            heat_pump=optional(HEAT_PUMP),
            backup_heater=optional(BACKUP_HEATER),
            thermal_storage=optional(THERMAL_STORAGE),
            thermal=optional(SPACE_HEAT) if isinstance(self.space_heat, ThermalModel5R1C) else None,
        )

    def _wiring_problems(self) -> list[str]:
        problems = []
        if self.is_pv_split and self.pv is None:
            problems.append(f"{self.name}: a battery that charges from the PV only needs PV")
        if self.heat_pump is None:
            needing = {"a thermal storage": self.thermal_storage is not None, "space heat": self.space_heat is not None}
            needing["hot water"] = isinstance(self.hot_water_kw, pd.Series) or self.hot_water_kw != 0
            problems += [f"{self.name}: {what} needs the heat pump" for what, given in needing.items() if given]
        return problems

    def _electricity_side(self) -> dict[str, Component[Any]]:
        name, electricity = self.name, self.electricity_bus
        pv_bus = self.pv_bus if self.is_pv_split else electricity
        parts: dict[str, Component[Any]] = {
            GRID: stock.Grid(
                f"{name}.grid",
                bus=electricity,
                import_price_eur_per_kwh=self.import_price_eur_per_kwh,
                export_price_eur_per_kwh=self.export_price_eur_per_kwh,
            ),
            ELECTRICITY_DEMAND: stock.Demand(
                f"{name}.electricity_demand", bus=electricity, profile_kw=self.electricity_demand_kw
            ),
        }
        if self.pv is not None:
            parts[PV] = _pv(f"{name}.pv", pv_bus, self.pv)
        parts |= {
            balcony_pv_key(n): _pv(f"{name}.{balcony_pv_key(n)}", electricity, pv)
            for n, pv in enumerate(self.balcony_pv)
        }
        if self.is_pv_split:
            parts[PV_FEED] = stock.Meter(f"{name}.pv_feed", upstream_bus=pv_bus, downstream_bus=electricity)
        if self.battery is not None:
            parts[BATTERY] = _battery(f"{name}.battery", pv_bus, electricity, self.battery)
        return parts

    def _heat_side(self, heat_pump: HeatPump) -> dict[str, Component[Any]]:
        name, electricity, heat = self.name, self.electricity_bus, self.heat_bus
        parts: dict[str, Component[Any]] = {
            HEAT_PUMP: stock.HeatPump(
                f"{name}.heat_pump",
                electricity_bus=electricity,
                heat_bus=heat,
                cop_ratio=heat_pump.cop_ratio,
                capacity_kw=heat_pump.capacity_kw,
            ),
            HOT_WATER: stock.Demand(f"{name}.hot_water", bus=heat, profile_kw=self.hot_water_kw),
        }
        if heat_pump.backup_heater_kw > 0:
            # One kWh of heat per kWh of electricity: a heat pump with a COP of 1 is the same converter.
            parts[BACKUP_HEATER] = stock.HeatPump(
                f"{name}.backup_heater",
                electricity_bus=electricity,
                heat_bus=heat,
                cop_ratio=1.0,
                capacity_kw=heat_pump.backup_heater_kw,
            )
        if self.thermal_storage is not None:
            parts[THERMAL_STORAGE] = _thermal_storage(f"{name}.thermal_storage", heat, self.thermal_storage)
        if isinstance(self.space_heat, ThermalModel5R1C):
            parts[SPACE_HEAT] = ThermalLoad(f"{name}.thermal_model", heat_bus=heat, model=self.space_heat)
        elif self.space_heat is not None:
            parts[SPACE_HEAT] = stock.Demand(f"{name}.space_heat", bus=heat, profile_kw=self.space_heat)
        return parts


def _pv(name: str, bus: Bus, pv: Pv) -> stock.Pv:
    return stock.Pv(
        name,
        bus=bus,
        yield_kw_per_kwp=pv.yield_kw_per_kwp,
        capacity_kwp=pv.capacity_kwp,
        is_curtailable=pv.is_curtailable,
    )


def _battery(name: str, charge_bus: Bus, discharge_bus: Bus, battery: Battery) -> stock.Battery:
    return stock.Battery(
        name,
        charge_bus=charge_bus,
        discharge_bus=discharge_bus,
        capacity_kwh=battery.capacity_kwh,
        charge_power_kw=battery.power_kw,
        discharge_power_kw=battery.power_kw,
        charge_efficiency_ratio=battery.charge_efficiency_ratio,
        discharge_efficiency_ratio=battery.discharge_efficiency_ratio,
    )


def _thermal_storage(name: str, heat: Bus, storage: ThermalStorage) -> stock.ThermalStorage:
    return stock.ThermalStorage(
        name,
        charge_bus=heat,
        discharge_bus=heat,
        capacity_kwh=storage.capacity_kwh,
        charge_efficiency_ratio=storage.efficiency_ratio,
        discharge_efficiency_ratio=storage.efficiency_ratio,
        standby_loss_kw=storage.standby_loss_kw,
        charge_price_eur_per_kwh=storage.charge_price_eur_per_kwh,
    )
