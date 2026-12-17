"""The stock components with their buses, for a topology of one's own: grid connection, source, demand, meter, PV,
heat pump, battery and thermal storage, each mapped onto plain solph nodes.

Units are kW, kWh and EUR/kWh throughout. A profile is one value for every step or a series on the system's index.
"""

from dataclasses import KW_ONLY, dataclass
from typing import Any

import numpy as np
import pandas as pd
from oemof import solph

from ..core.component import BuildContext, Built, Bus, Component
from ..core.investment import Capacity, Investment, capacity_problems, nominal
from ..core.series import Profile, finite_problems
from ..core.solved import Solved
from .results import DemandResult, GridResult, HeatPumpResult, MeterResult, PvResult, SourceResult, StorageResult

#: The efficiency of each direction of a storage unless given, so 0.9025 for the round trip.
DEFAULT_STORAGE_EFFICIENCY = 0.95


def _target(node: Any) -> Any:
    return next(iter(node.outputs))


def _origin(node: Any) -> Any:
    return next(iter(node.inputs))


def _capacity_of(solved: Solved, node: Any, capacity: Capacity | None) -> float | None:
    """The capacity the optimisation invested in, or the fixed one."""
    return solved.invested(node) if isinstance(capacity, Investment) else capacity


@dataclass(frozen=True, eq=False)
class Grid(Component[GridResult]):
    """A grid connection on `bus`: import at `import_price_eur_per_kwh` up to `max_import_kw`, and where
    `export_price_eur_per_kwh` is given export at that price up to `max_export_kw` (None: unlimited)."""

    name: str
    _: KW_ONLY
    bus: Bus
    import_price_eur_per_kwh: Profile = 0.0
    export_price_eur_per_kwh: Profile | None = None
    max_import_kw: float | None = None
    max_export_kw: float | None = None

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index and prices that are not finite."""
        prices: dict[str, Profile | None] = {
            "import_price_eur_per_kwh": self.import_price_eur_per_kwh,
            "export_price_eur_per_kwh": self.export_price_eur_per_kwh,
        }
        return [*super().problems(index), *finite_problems(prices, self.name)]

    def build(self, context: BuildContext) -> Built:
        """An import Source, and an export Sink where an export price is given."""
        bus = context.bus(self.bus)
        imported = solph.Flow(
            variable_costs=context.values(self.import_price_eur_per_kwh), nominal_capacity=self.max_import_kw
        )
        nodes = [solph.components.Source(label=f"{self.name}.import", outputs={bus: imported})]
        if self.export_price_eur_per_kwh is not None:
            # Revenue is a cost with the opposite sign.
            exported = solph.Flow(
                variable_costs=-context.values(self.export_price_eur_per_kwh), nominal_capacity=self.max_export_kw
            )
            nodes.append(solph.components.Sink(label=f"{self.name}.export", inputs={bus: exported}))
        return Built(tuple(nodes))

    def result(self, solved: Solved, built: Built) -> GridResult:
        """Import and export, kW."""
        source = built.nodes[0]
        imported = solved.flow(source, _target(source))
        if len(built.nodes) == 1:
            return GridResult(imported, imported * 0.0)
        sink = built.nodes[1]
        return GridResult(imported, solved.flow(_origin(sink), sink))


@dataclass(frozen=True, eq=False)
class Source(Component[SourceResult]):
    """A supply on `bus` at `price_eur_per_kwh` (free unless given) up to `capacity_kw` (None: unlimited)."""

    name: str
    _: KW_ONLY
    bus: Bus
    price_eur_per_kwh: Profile = 0.0
    capacity_kw: float | None = None

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index and a price that is not finite."""
        return [*super().problems(index), *finite_problems({"price_eur_per_kwh": self.price_eur_per_kwh}, self.name)]

    def build(self, context: BuildContext) -> Built:
        """A solph Source."""
        flow = solph.Flow(variable_costs=context.values(self.price_eur_per_kwh), nominal_capacity=self.capacity_kw)
        return Built((solph.components.Source(label=self.name, outputs={context.bus(self.bus): flow}),))

    def result(self, solved: Solved, built: Built) -> SourceResult:
        """The supply, kW."""
        source = built.nodes[0]
        return SourceResult(solved.flow(source, _target(source)))


@dataclass(frozen=True, eq=False)
class Demand(Component[DemandResult]):
    """A fixed demand on `bus`: it draws `profile_kw` in every step."""

    name: str
    _: KW_ONLY
    bus: Bus
    profile_kw: Profile

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index and a demand that is not finite."""
        return [*super().problems(index), *finite_problems({"profile_kw": self.profile_kw}, self.name)]

    def build(self, context: BuildContext) -> Built:
        """A solph Sink whose inflow is pinned to the profile."""
        flow = solph.Flow(fix=context.values(self.profile_kw), nominal_capacity=1.0)
        return Built((solph.components.Sink(label=self.name, inputs={context.bus(self.bus): flow}),))

    def result(self, solved: Solved, built: Built) -> DemandResult:
        """The demand, kW."""
        sink = built.nodes[0]
        return DemandResult(solved.flow(_origin(sink), sink))


@dataclass(frozen=True, eq=False)
class Meter(Component[MeterResult]):
    """A metered link from `upstream_bus` to `downstream_bus`: `price_eur_per_kwh` on what enters, `efficiency_ratio`
    of it leaves, at most `max_power_kw` (None: unlimited)."""

    name: str
    _: KW_ONLY
    upstream_bus: Bus
    downstream_bus: Bus
    price_eur_per_kwh: Profile = 0.0
    efficiency_ratio: float = 1.0
    max_power_kw: float | None = None

    def build(self, context: BuildContext) -> Built:
        """A solph Converter."""
        downstream = context.bus(self.downstream_bus)
        converter = solph.components.Converter(
            label=self.name,
            inputs={context.bus(self.upstream_bus): solph.Flow(variable_costs=context.values(self.price_eur_per_kwh))},
            outputs={downstream: solph.Flow(nominal_capacity=self.max_power_kw)},
            conversion_factors={downstream: self.efficiency_ratio},
        )
        return Built((converter,))

    def result(self, solved: Solved, built: Built) -> MeterResult:
        """What left towards the downstream bus, kW."""
        converter = built.nodes[0]
        return MeterResult(solved.flow(converter, _target(converter)))


@dataclass(frozen=True, eq=False)
class Pv(Component[PvResult]):
    """Photovoltaics on `bus`: `capacity_kwp`, fixed or sized by an investment, times `yield_kw_per_kwp` (kW per kWp
    installed). Where `is_curtailable`, the yield bounds the output, else it fixes it."""

    name: str
    _: KW_ONLY
    bus: Bus
    yield_kw_per_kwp: Profile
    capacity_kwp: Capacity
    is_curtailable: bool = True

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index, a yield that is not finite and a meaningless capacity."""
        problems = [*super().problems(index), *finite_problems({"yield_kw_per_kwp": self.yield_kw_per_kwp}, self.name)]
        return [*problems, *capacity_problems(self.capacity_kwp, f"{self.name}.capacity_kwp")]

    def build(self, context: BuildContext) -> Built:
        """A solph Source driven by the yield."""
        yield_kw_per_kwp = context.values(self.yield_kw_per_kwp)
        limit = {"maximum": yield_kw_per_kwp} if self.is_curtailable else {"fix": yield_kw_per_kwp}
        flow = solph.Flow(nominal_capacity=nominal(self.capacity_kwp, context.hours), **limit)
        return Built((solph.components.Source(label=self.name, outputs={context.bus(self.bus): flow}),))

    def result(self, solved: Solved, built: Built) -> PvResult:
        """The power fed in (kW) and the capacity (kWp)."""
        source = built.nodes[0]
        capacity = _capacity_of(solved, source, self.capacity_kwp)
        return PvResult(solved.flow(source, _target(source)), float(capacity or 0.0))


@dataclass(frozen=True, eq=False)
class HeatPump(Component[HeatPumpResult]):
    """A heat pump lifting electricity from `electricity_bus` onto `heat_bus` at `cop_ratio`, up to `capacity_kw` of
    heat, fixed or sized by an investment (None: unlimited, which needs a positive COP in every step)."""

    name: str
    _: KW_ONLY
    electricity_bus: Bus
    heat_bus: Bus
    cop_ratio: Profile
    capacity_kw: Capacity | None = None

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index, a COP that is not finite or negative, a meaningless capacity, and steps without a
        positive COP for a heat pump of unlimited capacity."""
        problems = [*super().problems(index), *finite_problems({"cop_ratio": self.cop_ratio}, self.name)]
        problems += capacity_problems(self.capacity_kw, f"{self.name}.capacity_kw")
        if problems:
            return problems
        cop = np.atleast_1d(np.asarray(self.cop_ratio, dtype=np.float64))
        if (cop < 0).any():
            problems.append(f"{self.name}.cop_ratio is negative")
        if self.capacity_kw is None and not (cop > 0).all():
            problems.append(f"{self.name} has steps without a positive COP, which needs a capacity")
        return problems

    def build(self, context: BuildContext) -> Built:
        """A solph Converter; steps without a positive COP switch the heat pump off."""
        cop = context.series(self.cop_ratio)
        is_available = cop > 0
        # solph keys a conversion factor on its flow, here the input, so the factor is the electricity per unit of
        # heat, 1/COP. Steps without a positive COP have no inverse; the output's maximum switches them off.
        electricity_per_heat = np.divide(1.0, cop, out=np.zeros_like(cop), where=is_available)
        capacity = nominal(self.capacity_kw, context.hours)
        output = solph.Flow() if capacity is None else solph.Flow(nominal_capacity=capacity, maximum=is_available * 1.0)
        electricity = context.bus(self.electricity_bus)
        converter = solph.components.Converter(
            label=self.name,
            inputs={electricity: solph.Flow()},
            outputs={context.bus(self.heat_bus): output},
            conversion_factors={electricity: electricity_per_heat},
        )
        return Built((converter,))

    def result(self, solved: Solved, built: Built) -> HeatPumpResult:
        """The electricity drawn and the heat delivered (kW), and the capacity (kW of heat)."""
        converter = built.nodes[0]
        electricity = solved.flow(_origin(converter), converter)
        heat = solved.flow(converter, _target(converter))
        return HeatPumpResult(electricity, heat, _capacity_of(solved, converter, self.capacity_kw))


@dataclass(frozen=True, eq=False)
class _Storage(Component[StorageResult]):
    """A storage charged from `charge_bus` and discharged onto `discharge_bus`.

    `capacity_kwh`, fixed or sized by an investment; charge and discharge power (kW, None: unlimited) and efficiency
    of each direction; `self_discharge_share_per_h` of the content lost per hour and `standby_loss_kw` lost in every
    step; the content between `min_soc_share` and `max_soc_share` of the capacity; `charge_price_eur_per_kwh` on each
    kWh charged. A charge price above what shifting can earn keeps the storage out of any arbitrage: it is then used
    only where the system is infeasible without it. The content ends where it starts, unless `initial_soc_share` pins
    the start, which opens the horizon, or `is_balanced` is False.
    """

    name: str
    _: KW_ONLY
    charge_bus: Bus
    discharge_bus: Bus
    capacity_kwh: Capacity
    charge_power_kw: float | None = None
    discharge_power_kw: float | None = None
    charge_efficiency_ratio: float = DEFAULT_STORAGE_EFFICIENCY
    discharge_efficiency_ratio: float = DEFAULT_STORAGE_EFFICIENCY
    self_discharge_share_per_h: float = 0.0
    standby_loss_kw: Profile = 0.0
    min_soc_share: float = 0.0
    max_soc_share: float = 1.0
    charge_price_eur_per_kwh: Profile = 0.0
    initial_soc_share: float | None = None
    is_balanced: bool = True

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index, values that are not finite, shares outside [0, 1] and a meaningless capacity."""
        profiles = {"standby_loss_kw": self.standby_loss_kw, "charge_price_eur_per_kwh": self.charge_price_eur_per_kwh}
        problems = [*super().problems(index), *finite_problems(profiles, self.name)]
        problems += capacity_problems(self.capacity_kwh, f"{self.name}.capacity_kwh")
        shares = {
            "charge_efficiency_ratio": self.charge_efficiency_ratio,
            "discharge_efficiency_ratio": self.discharge_efficiency_ratio,
            "self_discharge_share_per_h": self.self_discharge_share_per_h,
            "min_soc_share": self.min_soc_share,
            "max_soc_share": self.max_soc_share,
        }
        if self.initial_soc_share is not None:
            shares["initial_soc_share"] = self.initial_soc_share
        problems += [f"{self.name}.{name} lies outside [0, 1]" for name, value in shares.items() if not 0 <= value <= 1]
        if self.min_soc_share > self.max_soc_share:
            problems.append(f"{self.name}: min_soc_share lies above max_soc_share")
        return problems

    def build(self, context: BuildContext) -> Built:
        """A solph GenericStorage."""
        charge = solph.Flow(
            nominal_capacity=self.charge_power_kw, variable_costs=context.values(self.charge_price_eur_per_kwh)
        )
        storage = solph.components.GenericStorage(
            label=self.name,
            loss_rate=self.self_discharge_share_per_h,
            fixed_losses_absolute=context.values(self.standby_loss_kw),
            inflow_conversion_factor=self.charge_efficiency_ratio,
            outflow_conversion_factor=self.discharge_efficiency_ratio,
            min_storage_level=self.min_soc_share,
            max_storage_level=self.max_soc_share,
            balanced=self.is_balanced and self.initial_soc_share is None,
            initial_storage_level=self.initial_soc_share,
            inputs={context.bus(self.charge_bus): charge},
            outputs={context.bus(self.discharge_bus): solph.Flow(nominal_capacity=self.discharge_power_kw)},
            nominal_capacity=nominal(self.capacity_kwh, context.hours),
        )
        return Built((storage,))

    def result(self, solved: Solved, built: Built) -> StorageResult:
        """Charge and discharge (kW), the content (kWh) and the capacity (kWh)."""
        storage = built.nodes[0]
        charge = solved.flow(_origin(storage), storage)
        discharge = solved.flow(storage, _target(storage))
        capacity = float(_capacity_of(solved, storage, self.capacity_kwh) or 0.0)
        return StorageResult(charge, discharge, solved.storage_content(storage), capacity)


@dataclass(frozen=True, eq=False)
class Battery(_Storage):
    """An electricity storage, as `_Storage` describes it."""


@dataclass(frozen=True, eq=False)
class ThermalStorage(_Storage):
    """A heat storage, as `_Storage` describes it; its standby loss is a constant `standby_loss_kw`."""
