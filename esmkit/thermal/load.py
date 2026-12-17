"""The thermal model on a heat bus, as a component of a system, and the least heat it takes on its own."""

from dataclasses import KW_ONLY, dataclass

import numpy as np
import pandas as pd

from ..components.stock import Source
from ..core.component import BuildContext, Built, Bus, Component
from ..core.solution import solve
from ..core.solved import Solved
from ..core.system import System
from .block import ThermalNode5R1C
from .model import ThermalModel5R1C, ThermalResult

#: EUR/kWh, the price of the heat when the model is solved alone: any positive price makes it take the least heat that
#: holds its band, so its value is no assumption on the heat's cost.
HEAT_PRICE_EUR_PER_KWH = 1.0


@dataclass(frozen=True, eq=False)
class ThermalLoad(Component[ThermalResult]):
    """The thermal model `model` drawing its heat from `heat_bus`."""

    name: str
    _: KW_ONLY
    heat_bus: Bus
    model: ThermalModel5R1C

    def problems(self, index: pd.DatetimeIndex) -> list[str]:
        """Series off the index and the model's problems."""
        return [*super().problems(index), *self.model.problems(index, f"{self.name}.model")]

    def build(self, context: BuildContext) -> Built:
        """The thermal node on its heat bus."""
        series = self.model.resolved(context.index, context.step_size_h)
        node = ThermalNode5R1C(self.name, context.bus(self.heat_bus), self.model.parameters, series, self.model.cooling)
        return Built((node,))

    def result(self, solved: Solved, built: Built) -> ThermalResult:
        """The temperatures, the heat taken and shed, and the violations."""
        node = built.nodes[0]
        block = solved.model.ThermalBlock5R1C
        steps = list(solved.model.TIMESTEPS)
        violation_k = solved.series([solved.value(block.comfort_violation[node, t]) for t in steps])
        step_h = np.array([solved.model.timeincrement[t] for t in steps], dtype=np.float64)
        return ThermalResult(
            air_temperature_c=solved.series([solved.value(block.T_air[node, t]) for t in steps]),
            surface_temperature_c=solved.series([solved.value(block.T_s[node, t]) for t in steps]),
            mass_temperature_c=solved.series([solved.value(block.T_m[node, t]) for t in steps]),
            heating_kw=solved.flow(node.heat_bus, node),
            cooling_kw=solved.series([solved.value(block.Q_cool[node, t]) for t in steps]),
            comfort_violation_k=violation_k,
            max_load_violation_kw=solved.value(block.max_load_violation[node]),
            comfort_violation_kh=float((violation_k.to_numpy() * step_h).sum()),
            design_capacity_kw=self.model.parameters.reported_capacity_kw,
        )


def heat_demand(
    model: ThermalModel5R1C, index: pd.DatetimeIndex, *, solver: str | None = None, time_limit_s: float | None = None
) -> ThermalResult:
    """The thermal model solved alone over `index`: the least heat that holds its comfort band.

    `solver` and `time_limit_s` (s) as for `esmkit.solve`.
    """
    heat = Bus("heat", carrier="heat")
    load = ThermalLoad("thermal_model", heat_bus=heat, model=model)
    supply = Source("heat_supply", bus=heat, price_eur_per_kwh=HEAT_PRICE_EUR_PER_KWH)
    return solve(System(index, (supply, load)), solver, time_limit_s=time_limit_s)[load]
