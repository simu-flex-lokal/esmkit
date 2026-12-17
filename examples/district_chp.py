"""A component of one's own: a CHP unit defined outside the library.

Nothing in esmkit knows about combined heat and power. This script defines a `Chp` component in user code, derived
from `esmkit.components.Component`, and puts it into a system exactly like a stock component: no fork, no patch, no
import of anything private. A component is a frozen dataclass that names its buses, builds its solph nodes on them
and reads its result back from the solved model.

The system is a small district: a gas grid, an electricity grid with a time-varying import price, a backup boiler, a
heat and an electricity demand, and the CHP tying gas, power and heat together. Run it with
`SOLVER=highs uv run python examples/district_chp.py`.
"""

import logging
from dataclasses import KW_ONLY, dataclass

import numpy as np
import pandas as pd
from oemof import solph

from esmkit import System, solve
from esmkit.components import BuildContext, Built, Bus, Component, Demand, Grid, Solved, Source

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class ChpResult:
    """The CHP's gas input, electricity and heat output, kW."""

    gas_kw: "pd.Series[float]"
    electricity_kw: "pd.Series[float]"
    heat_kw: "pd.Series[float]"


@dataclass(frozen=True, eq=False)
class Chp(Component[ChpResult]):
    """A gas-fired CHP unit: one converter, gas in, electricity and heat out; `capacity_kw` bounds the gas input."""

    name: str
    _: KW_ONLY
    gas_bus: Bus
    electricity_bus: Bus
    heat_bus: Bus
    capacity_kw: float
    electrical_efficiency_ratio: float = 0.35
    thermal_efficiency_ratio: float = 0.50

    def build(self, context: BuildContext) -> Built:
        """One solph converter on the three buses."""
        electricity, heat = context.bus(self.electricity_bus), context.bus(self.heat_bus)
        converter = solph.components.Converter(
            label=self.name,
            inputs={context.bus(self.gas_bus): solph.Flow(nominal_capacity=self.capacity_kw)},
            outputs={electricity: solph.Flow(), heat: solph.Flow()},
            conversion_factors={electricity: self.electrical_efficiency_ratio, heat: self.thermal_efficiency_ratio},
        )
        return Built((converter,))

    def result(self, solved: Solved, built: Built) -> ChpResult:
        """The flows on the converter's three edges."""
        converter = built.nodes[0]
        gas = next(iter(converter.inputs))
        outputs = {bus.label: bus for bus in converter.outputs}
        electricity, heat = outputs[self.electricity_bus.name], outputs[self.heat_bus.name]
        return ChpResult(
            gas_kw=solved.flow(gas, converter),
            electricity_kw=solved.flow(converter, electricity),
            heat_kw=solved.flow(converter, heat),
        )


def district() -> tuple[System, Chp, Source, Grid]:
    """The district over two days of hours, its CHP, backup boiler and grid."""
    index = pd.date_range("2026-01-05", periods=48, freq="h", tz="UTC")
    gas, electricity = Bus("gas", carrier="gas"), Bus("electricity", carrier="electricity")
    heat = Bus("heat", carrier="heat")
    price = pd.Series(np.where((index.hour >= 17) & (index.hour < 21), 0.45, 0.12), index=index)
    chp = Chp("chp", gas_bus=gas, electricity_bus=electricity, heat_bus=heat, capacity_kw=12.0)
    boiler = Source("boiler_backup", bus=heat, price_eur_per_kwh=0.20)
    grid = Grid("grid", bus=electricity, import_price_eur_per_kwh=price)
    parts = (
        Source("gas_grid", bus=gas, price_eur_per_kwh=0.08),
        grid,
        boiler,
        Demand("heat_demand", bus=heat, profile_kw=4.0),
        Demand("electricity_demand", bus=electricity, profile_kw=1.5),
        chp,
    )
    return System(index, parts), chp, boiler, grid


def main() -> dict[str, float]:
    """Solve the district and return the energies in kWh."""
    system, chp, boiler, grid = district()
    solution = solve(system)
    return {
        "gas input": solution[chp].gas_kw.sum(),
        "electricity generated": solution[chp].electricity_kw.sum(),
        "heat generated": solution[chp].heat_kw.sum(),
        "backup boiler heat": solution[boiler].supply_kw.sum(),
        "grid import": solution[grid].import_kw.sum(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for quantity, kwh in main().items():
        LOGGER.info("%-22s %8.2f kWh", quantity, kwh)
