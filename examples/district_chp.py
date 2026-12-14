"""A third-party component: a CHP unit registered from outside the library.

Nothing in esmkit knows about combined heat and power. This script defines a `chp` component in user code, registers
it with `@factory("chp", ...)` and uses it in a spec exactly like a built-in type: no fork, no patch, no import of
anything private. That is the extension point: a factory names the parameters it accepts and returns solph nodes,
and the registry is global.

The system is a small district: a gas grid, an electricity grid with a time-varying import price, a backup boiler, a
heat and an electricity demand, and the CHP tying gas, power and heat together. Run it with
`SOLVER=highs uv run python examples/district_chp.py`.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from oemof import solph

from esmkit import CAPACITY_PARAMETERS, ComponentParams, SystemSpec, build_system, factory, node_results, solve

LOGGER = logging.getLogger(__name__)


@factory(
    "chp", ("bus_fuel", "bus_elec", "bus_heat", "electrical_efficiency", "thermal_efficiency", *CAPACITY_PARAMETERS)
)
def _chp(params: ComponentParams) -> list[Any]:
    """A gas-fired CHP unit: one converter, fuel in, power and heat out; the capacity is on the fuel input (kW)."""
    elec, heat = params.bus("bus_elec"), params.bus("bus_heat")
    return [
        solph.components.Converter(
            label=params.name,
            inputs={params.bus("bus_fuel"): solph.Flow(nominal_capacity=params.capacity())},
            outputs={elec: solph.Flow(), heat: solph.Flow()},
            conversion_factors={
                elec: params.get("electrical_efficiency", 0.35),
                heat: params.get("thermal_efficiency", 0.50),
            },
        )
    ]


def district() -> tuple[SystemSpec, dict[str, Any], pd.DatetimeIndex]:
    """The spec, inputs and two days of hours of the district."""
    index = pd.date_range("2026-01-05", periods=48, freq="h", tz="UTC")
    inputs = {
        "elecPrice": np.where((index.hour >= 17) & (index.hour < 21), 0.45, 0.12),
        "heatDemand": np.full(len(index), 4.0),
        "elecDemand": np.full(len(index), 1.5),
    }
    spec = SystemSpec()
    spec.add_bus("gas", carrier="gas")
    spec.add_bus("elec", carrier="electricity")
    spec.add_bus("heat", carrier="heat")
    spec.add_component("gas_grid", "source", bus="gas", price=0.08)
    spec.add_component("grid", "grid", bus="elec", import_price="@elecPrice")
    spec.add_component("boiler_backup", "source", bus="heat", price=0.20)
    spec.add_component("heat_demand", "demand", bus="heat", profile="@heatDemand")
    spec.add_component("elec_demand", "demand", bus="elec", profile="@elecDemand")
    spec.add_component(
        "chp", "chp", bus_fuel="gas", bus_elec="elec", bus_heat="heat", capacity=12.0, electrical_efficiency=0.35
    )
    return spec, inputs, index


def main() -> dict[str, float]:
    """Solve the district and return the energies in kWh."""
    spec, inputs, index = district()
    es, nodes = build_system(spec, inputs, index)
    model, _ = solve(es)
    results = node_results(model, nodes, index=index)
    return {
        "gas input": results["chp"]["in_gas"].sum(),
        "electricity generated": results["chp"]["out_elec"].sum(),
        "heat generated": results["chp"]["out_heat"].sum(),
        "backup boiler heat": results["boiler_backup"]["out_heat"].sum(),
        "grid import": results["grid"]["out_elec"].sum(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for quantity, kwh in main().items():
        LOGGER.info("%-22s %8.2f kWh", quantity, kwh)
