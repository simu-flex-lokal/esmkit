"""The 5R1C thermal model in solph: a custom node drawing its heat from a heat bus, and the pyomo block of its node
balances, comfort band and load limits.

The node balances follow Schuetz et al. 2017 (Optimal design of energy conversion units and envelopes for
residential building retrofits using a comprehensive MILP model, Applied Energy 185, Eqs. 20-22): the opaque
elements and the door hang off the mass node T_m (Eq. 20), window transmission off the surface node T_s (Eq. 21) and
ventilation off the air node T_air (Eq. 22). The comfort band bounds T_air as in Kotzur 2018 (dissertation,
Sec. 3.2.2, Eqs. 3.1-3.2). The deviations that remain, and the window-mean setpoint as an extension, are recorded in
docs/model-deviations.md.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np
import pyomo.environ as po
from oemof.solph import Flow

from ..core.base import EsmBlock, EsmComponent
from ..core.errors import InputError
from .model import Cooling, NoCooling, ThermalSeries
from .parameters import ThermalParameters


class ThermalNode5R1C(EsmComponent):
    """The thermal model as a solph node: its heat supply is the edge solph creates for the input flow from
    `heat_bus`, so it is wired like any other node. Three temperatures and one capacitance float freely inside one LP.
    """

    def __init__(
        self,
        label: str,
        heat_bus: Any,
        parameters: ThermalParameters,
        series: ThermalSeries,
        cooling: Cooling | NoCooling,
    ) -> None:
        super().__init__(label=label, inputs={heat_bus: Flow()})
        self.heat_bus = heat_bus
        self.parameters = parameters
        self.series = series
        self.cooling = cooling
        self.n_steps = len(series.outdoor_c)

    def constraint_group(self) -> type:
        """The block class that constrains this node."""
        return ThermalBlock5R1C

    @property
    def can_cool(self) -> bool:
        """Whether heat can be removed."""
        return isinstance(self.cooling, Cooling)

    @property
    def penalty_eur_per_kh(self) -> float | None:
        """The price of each Kelvin-hour above the ceiling; None keeps the ceiling hard."""
        return self.cooling.penalty_eur_per_kh if isinstance(self.cooling, NoCooling) else None


class ThermalBlock5R1C(EsmBlock):
    """The variables and energy balances of every thermal model in the model."""

    def _create(self, group: Iterable[ThermalNode5R1C] | None = None) -> None:
        """Add the three node balances, the comfort band and mean, and the load limits."""
        if group is None:
            return
        nodes = list(group)
        model = self.parent_block()
        mismatched = [node.label for node in nodes if node.n_steps != len(model.TIMESTEPS)]
        if mismatched:
            raise InputError(f"The model has {len(model.TIMESTEPS)} steps, the series of {mismatched} do not")
        self.NODES = po.Set(initialize=nodes, ordered=True)
        self._add_variables(model)
        self._add_node_balances(model)
        self._add_comfort(model)
        self._add_load_limits(model)

    def heat_flow(self, node: ThermalNode5R1C, t: int) -> Any:
        """The heat supplied to `node` in step t, kW."""
        return self.parent_block().flow[node.heat_bus, node, t]

    def _add_variables(self, model: Any) -> None:
        self.T_air = po.Var(self.NODES, model.TIMESTEPS, within=po.Reals)
        self.T_s = po.Var(self.NODES, model.TIMESTEPS, within=po.Reals)
        self.T_m = po.Var(self.NODES, model.TIMESTEPS, within=po.Reals)
        # The heat removed; fixed at zero without cooling, so every expression reads the same whether or not the
        # building rejects heat.
        self.Q_cool = po.Var(self.NODES, model.TIMESTEPS, within=po.NonNegativeReals)
        # The part of T_air above the ceiling, priced per Kelvin-hour; fixed at zero without a penalty, which keeps the
        # ceiling hard.
        self.comfort_violation = po.Var(self.NODES, model.TIMESTEPS, within=po.NonNegativeReals)
        for node in self.NODES:
            for t in model.TIMESTEPS:
                if not node.can_cool:
                    self.Q_cool[node, t].fix(0.0)
                if node.penalty_eur_per_kh is None:
                    self.comfort_violation[node, t].fix(0.0)
        # One slack per node, priced in the objective: an undersized supply then gives a feasible model that reports
        # the breach instead of an infeasible one.
        self.max_load_violation = po.Var(self.NODES, within=po.NonNegativeReals)

    def _add_mass_balance(self, model: Any) -> None:
        last = len(model.TIMESTEPS) - 1

        def mass_balance(node: ThermalNode5R1C, t: int, t_next: int) -> Any:
            """Mass node, Schuetz Eq. (20): the losses of the opaque elements and the door against the storage."""
            p, T_e = node.parameters, node.series.outdoor_c[t]
            return (
                p.mass_surface_kw_per_k * (self.T_m[node, t] - self.T_s[node, t])
                + p.mass_loss_kw_per_k * (self.T_m[node, t] - T_e)
                == node.series.gain_mass_kw[t]
                - p.heat_capacity_kwh_per_k * (self.T_m[node, t_next] - self.T_m[node, t]) / model.timeincrement[t]
            )

        def mass_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            # The last step balances against step 0, so T_m closes cyclically; an initial temperature pins step 0.
            if t < last:
                return mass_balance(node, t, t + 1)
            if node.parameters.initial_mass_temperature_c is None:
                return mass_balance(node, last, 0)
            return po.Constraint.Skip

        def initial_rule(_block: Any, node: ThermalNode5R1C) -> Any:
            initial_c = node.parameters.initial_mass_temperature_c
            return po.Constraint.Skip if initial_c is None else self.T_m[node, 0] == initial_c

        self.mass_node_balance = po.Constraint(self.NODES, model.TIMESTEPS, rule=mass_rule)
        self.mass_node_initial = po.Constraint(self.NODES, rule=initial_rule)

    def _add_node_balances(self, model: Any) -> None:
        self._add_mass_balance(model)

        def surface_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            # Surface node, Schuetz Eq. (21): window transmission driven by T_s.
            p = node.parameters
            return (
                p.mass_surface_kw_per_k * (self.T_s[node, t] - self.T_m[node, t])
                + p.surface_air_kw_per_k * (self.T_s[node, t] - self.T_air[node, t])
                + p.window_kw_per_k * (self.T_s[node, t] - node.series.outdoor_c[t])
                == node.series.gain_surface_kw[t]
            )

        def air_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            # Air node, Schuetz Eq. (22), where heating and cooling enter: ventilation driven by T_air.
            p, series = node.parameters, node.series
            gain = series.gain_surface_kw if series.gain_air_kw is None else series.gain_air_kw
            return p.ventilation_kw_per_k * (self.T_air[node, t] - series.outdoor_c[t]) + p.surface_air_kw_per_k * (
                self.T_air[node, t] - self.T_s[node, t]
            ) == gain[t] - self.Q_cool[node, t] + self.heat_flow(node, t)

        self.surface_node_balance = po.Constraint(self.NODES, model.TIMESTEPS, rule=surface_rule)
        self.air_node_balance = po.Constraint(self.NODES, model.TIMESTEPS, rule=air_rule)

    def _add_comfort(self, model: Any) -> None:
        def upper_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            return self.T_air[node, t] <= node.series.upper_c[t] + self.comfort_violation[node, t]

        def lower_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            if not np.isfinite(node.series.lower_c[t]):
                return po.Constraint.Skip
            return self.T_air[node, t] >= node.series.lower_c[t]

        def mean_rule(_block: Any, node: ThermalNode5R1C, window: int) -> Any:
            # The window mean of T_air, weighted by step length so it stays a mean over time. Subtracting the
            # violation caps the credit at the ceiling: heat above the band cannot pay for hours below the setpoint.
            if window >= len(node.series.windows):
                return po.Constraint.Skip
            steps, setpoint = node.series.windows[window], node.series.setpoint_c
            assert setpoint is not None
            return sum(
                model.timeincrement[t] * (self.T_air[node, t] - self.comfort_violation[node, t]) for t in steps
            ) >= sum(model.timeincrement[t] * setpoint[t] for t in steps)

        # The comfort band on the air temperature, Kotzur 2018 Eqs. (3.1)-(3.2).
        self.comfort_ub = po.Constraint(self.NODES, model.TIMESTEPS, rule=upper_rule)
        self.comfort_lb = po.Constraint(self.NODES, model.TIMESTEPS, rule=lower_rule)
        windows = max(len(node.series.windows) for node in self.NODES)
        self.comfort_mean = po.Constraint(self.NODES, range(windows), rule=mean_rule)

    def _add_load_limits(self, model: Any) -> None:
        # Heating and cooling share the one slack, so the reported violation is the largest single breach.
        def heating_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            return self.heat_flow(node, t) - self.max_load_violation[node] <= node.parameters.max_load_kw

        def cooling_rule(_block: Any, node: ThermalNode5R1C, t: int) -> Any:
            return self.Q_cool[node, t] - self.max_load_violation[node] <= node.parameters.max_load_kw

        self.max_heating_load = po.Constraint(self.NODES, model.TIMESTEPS, rule=heating_rule)
        self.max_cooling_load = po.Constraint(self.NODES, model.TIMESTEPS, rule=cooling_rule)

    def _objective_expression(self) -> Any:
        """The price of the max-load slack, of the cooling and of the comfort violation; solph adds it to the
        objective."""
        model = self.parent_block()
        expression = sum(
            self.max_load_violation[node] * node.parameters.max_load_penalty_eur_per_kw for node in self.NODES
        )
        for node in self.NODES:
            # Per kWh and per Kelvin-hour, so neither depends on the step length.
            cooling = node.cooling
            if isinstance(cooling, Cooling) and cooling.price_eur_per_kwh > 0:
                expression += sum(
                    self.Q_cool[node, t] * cooling.price_eur_per_kwh * model.timeincrement[t] for t in model.TIMESTEPS
                )
            penalty = node.penalty_eur_per_kh
            if penalty is not None:
                expression += sum(
                    self.comfort_violation[node, t] * penalty * model.timeincrement[t] for t in model.TIMESTEPS
                )
        return expression
