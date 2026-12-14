"""The 5R1C reduced-order thermal zone: a custom solph node, the pyomo block of its balances, and its comfort band.

The node balances follow Schuetz et al. 2017 (Optimal design of energy conversion units and envelopes for
residential building retrofits using a comprehensive MILP model, Applied Energy 185, Eqs. 20-22): the opaque
elements and the door hang off the mass node T_m (Eq. 20), window transmission off the surface node T_s (Eq. 21)
and ventilation off the air node T_air (Eq. 22). The comfort band bounds T_air as in Kotzur 2018 (dissertation,
Sec. 3.2.2, Eqs. 3.1-3.2). The deviations that remain, and the window-mean setpoint as an extension, are recorded in
docs/model-deviations.md.

The comfort band is set by parameters, as a constant band or a setpoint, with the floor released outside the
heating period (`HeatingLimit`); a caller with a control of its own passes both bounds as series instead.
"""

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyomo.environ as po
from oemof.solph import Flow

from ..core.base import EsmBlock, EsmComponent
from ..core.errors import SpecError
from ..core.profiles import Series
from ..core.registry import ComponentParams, factory

ENVELOPE_ELEMENTS = ("Walls", "Roof", "Floor", "Windows", "Ventilation")
#: The opaque elements, lumped into the mass-to-environment conductance H_tr,em of Schuetz Eqs. (8)-(9). Only these
#: hang off the mass node; windows sit on the surface node and ventilation on the air node.
MASS_ELEMENTS = ("Walls", "Roof", "Floor")
SERIES_PARAMETERS = ("T_e", "gain_mass", "gain_surface", "comfort_lb", "comfort_ub")
OPTIONAL_SERIES = ("gain_air", "comfort_setpoint", "comfort_window")
#: The floor of a step outside the heating period: none.
NO_FLOOR_C = -np.inf
#: How far a setpoint may lie outside the band before it counts as outside, K.
SETPOINT_TOLERANCE_K = 1e-9
#: Max-load slack up to this counts as none, kW.
VIOLATION_TOLERANCE_KW = 1e-9


@dataclass(frozen=True)
class HeatingLimit:
    """The heating limit temperature (Heizgrenztemperatur, degC) and the running-mean window over T_e (h).

    German practice heats while the outdoor temperature runs below about 15 degC in a refurbished and up to 17 degC
    in an unrefurbished dwelling; a daily mean keeps the heating period from flickering on and off within a day.
    """

    limit_c: float = 17.0
    window_h: float = 24.0


def heating_period(T_e: npt.ArrayLike, limit: HeatingLimit, step_size_h: float) -> npt.NDArray[np.bool_]:
    """Steps inside the heating period: the centred running mean of T_e (degC) over the window is below the limit."""
    steps = limit.window_h / step_size_h
    if steps < 1 or not float(steps).is_integer():
        raise SpecError(f"heating_window_h {limit.window_h} is no whole number of steps of {step_size_h} h")
    running = pd.Series(np.asarray(T_e, dtype=float)).rolling(int(steps), min_periods=1, center=True).mean()
    return (running < limit.limit_c).to_numpy()


def released_floor(comfort_lb: npt.ArrayLike, heating: npt.NDArray[np.bool_]) -> Series:
    """The comfort floor (degC) inside the heating period, and no floor outside it.

    Released steps drop the floor only. Nothing then obliges the zone to heat, and heat costs money, so cost
    minimisation switches the heating off, as a real system does outside its heating period.
    """
    return np.where(heating, np.asarray(comfort_lb, dtype=float), NO_FLOOR_C)


@dataclass(frozen=True)
class ZoneParameters:
    """The scalars of a zone.

    H_ms, H_is and H_door (kW/K) and C_m (kWh/K) as in DIN EN ISO 13790; H holds the conductance (kW/K) of each of
    ENVELOPE_ELEMENTS. max_load is the heating and cooling power the supply can deliver (kW). can_cool False fixes
    the cooling at zero, which is what an uncooled dwelling is; pair it with comfort_ub_penalty (EUR/Kh), which
    makes the ceiling soft, or a summer with any solar gain is infeasible. max_load_violation_penalty (EUR/kW)
    prices the slack above max_load. initial_T_m (degC) pins the first mass temperature instead of closing the
    horizon cyclically. design_capacity (kW) is the capacity the results report, max_load where omitted.
    """

    H_ms: float
    H_is: float
    H_door: float
    C_m: float
    H: Mapping[str, float]
    max_load: float
    can_cool: bool = True
    comfort_ub_penalty: float | None = None
    max_load_violation_penalty: float = 100.0
    initial_T_m: float | None = None
    design_capacity: float | None = None

    def __post_init__(self) -> None:
        missing = [element for element in ENVELOPE_ELEMENTS if element not in self.H]
        unknown = sorted(set(self.H) - set(ENVELOPE_ELEMENTS))
        if missing or unknown:
            raise SpecError(f"H must hold exactly {', '.join(ENVELOPE_ELEMENTS)}; missing {missing}, unknown {unknown}")

    @property
    def reported_capacity(self) -> float:
        """The capacity the results report, kW."""
        return self.max_load if self.design_capacity is None else self.design_capacity


@dataclass(frozen=True, eq=False)
class ZoneSeries:
    """The series of a zone, one value per step, coerced to float arrays.

    T_e is the ambient temperature (degC); gain_mass and gain_surface are the solar and internal gains onto the mass
    and the surface node (kW); comfort_lb and comfort_ub bound the air temperature (degC), a non-finite floor is
    none. gain_air (kW) is the convective gain on the air node, phi_ia of Schuetz Eq. (14); without it the air node
    reuses gain_surface (docs/model-deviations.md, item 1). comfort_setpoint (degC) and comfort_window (ids) go
    together: steps that share a window id must meet the setpoint on average, whether or not they are contiguous,
    so the caller decides which hours may compensate each other. NaN in either marks a step that does not count;
    where it counts, the setpoint lies inside the band.
    """

    T_e: Series
    gain_mass: Series
    gain_surface: Series
    comfort_lb: Series
    comfort_ub: Series
    gain_air: Series | None = None
    comfort_setpoint: Series | None = None
    comfort_window: Series | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                object.__setattr__(self, field.name, _as_array(value, field.name))
        problems = [*self._length_problems(), *self._setpoint_problems()]
        if problems:
            raise SpecError("; ".join(problems))

    def given(self) -> dict[str, Series]:
        """The series that were given, by name."""
        return {field.name: value for field in fields(self) if (value := getattr(self, field.name)) is not None}

    def comfort_windows(self) -> list[list[int]]:
        """The counted steps per window id, in ascending order of the id; empty without a setpoint."""
        if self.comfort_setpoint is None or self.comfort_window is None:
            return []
        steps = np.flatnonzero(self._counted())
        ids = self.comfort_window[steps]
        return [steps[ids == window].tolist() for window in np.unique(ids)]

    def _counted(self) -> npt.NDArray[np.bool_]:
        assert self.comfort_setpoint is not None and self.comfort_window is not None
        return np.isfinite(self.comfort_setpoint) & np.isfinite(self.comfort_window)

    def _length_problems(self) -> list[str]:
        lengths = {name: len(values) for name, values in self.given().items()}
        if len(set(lengths.values())) > 1:
            return ["time series of differing lengths: " + ", ".join(f"{k}={v}" for k, v in lengths.items())]
        return []

    def _setpoint_problems(self) -> list[str]:
        if (self.comfort_setpoint is None) != (self.comfort_window is None):
            return [
                "comfort_setpoint and comfort_window go together: the setpoint says what to meet, "
                "the window ids over which steps"
            ]
        if self.comfort_setpoint is None or self._length_problems():
            return []
        outside = self._counted() & (
            (self.comfort_setpoint < self.comfort_lb - SETPOINT_TOLERANCE_K)
            | (self.comfort_setpoint > self.comfort_ub + SETPOINT_TOLERANCE_K)
        )
        if not outside.any():
            return []
        first = int(np.flatnonzero(outside)[0])
        return [
            f"comfort_setpoint outside [comfort_lb, comfort_ub] at {int(outside.sum())} steps, first at step {first} "
            f"({self.comfort_setpoint[first]} not in [{self.comfort_lb[first]}, {self.comfort_ub[first]}])"
        ]


def _as_array(value: npt.ArrayLike, name: str) -> Series:
    values = np.asarray(value.to_numpy() if isinstance(value, pd.Series | pd.DataFrame) else value, dtype=float)
    values = values.ravel()
    if len(values) == 0:
        raise SpecError(f"{name} must be a non-empty sequence")
    return values


class ThermalZone5R1C(EsmComponent):
    """A 5R1C reduced-order thermal zone: three free temperatures and one capacitance, inside one LP.

    T_m (the thermal mass, carrying C_m), T_s (the inner surface) and T_air (the indoor air) are free over the
    horizon. H_ms couples mass and surface, H_is surface and air, H_door and the conductances in H couple the zone
    to the outside. Its heat supply is the edge solph creates for the input flow from `heat_bus`, so the zone is
    wired like any other node. Because the temperatures may float anywhere inside the comfort band, the thermal
    mass is a dispatchable flexibility in the same LP as storage, PV and prices: the zone may pre-heat into cheap
    hours and coast through expensive ones. Without `cool_bus`, cooling is an internal variable that costs nothing
    (docs/model-deviations.md, item 3).
    """

    def __init__(
        self, label: str, heat_bus: Any, parameters: ZoneParameters, series: ZoneSeries, cool_bus: Any = None
    ) -> None:
        if cool_bus is not None and not parameters.can_cool:
            raise SpecError(f"Zone '{label}' has a cool_bus but can_cool=False: a zone either rejects heat or not")
        inputs = {heat_bus: Flow()} if cool_bus is None else {heat_bus: Flow(), cool_bus: Flow()}
        super().__init__(label=label, inputs=inputs)
        self.heat_bus = heat_bus
        self.cool_bus = cool_bus
        self.parameters = parameters
        self.series = series
        self.n_steps = len(series.T_e)
        self.comfort_windows = series.comfort_windows()

    def constraint_group(self) -> type:
        """The block class that constrains this zone."""
        return ThermalZone5R1CBlock

    def results(self, model: Any, index: pd.Index | None = None) -> dict[str, Any]:
        """The solved zone, with a UserWarning where the supply had to exceed max_load.

        Returns "timeseries" (heating and cooling load in kW, the temperatures in degC, the comfort violation in K),
        "static" (the reported capacity and zero cost entries, so the zone lines up with the other components),
        "max_load_violation" (kW above max_load, 0 where it held) and "comfort_violation_Kh" (Kelvin-hours above the
        band, the unit EN 15251 and DIN 4108-2 state summer comfort in).
        """
        block = model.ThermalZone5R1CBlock
        steps = list(model.TIMESTEPS)
        violation = po.value(block.max_load_violation[self])
        if violation is not None and violation > VIOLATION_TOLERANCE_KW:
            warnings.warn(f"Maximal heat load exceeded by {round(violation, 3)} kW", UserWarning, stacklevel=2)
        timeseries = pd.DataFrame(
            {
                "Heating Load": [po.value(block.heat_flow(self, t)) for t in steps],
                "Cooling Load": [po.value(block.cool_flow(self, t)) for t in steps],
                "T_air": [po.value(block.T_air[self, t]) for t in steps],
                "T_s": [po.value(block.T_s[self, t]) for t in steps],
                "T_m": [po.value(block.T_m[self, t]) for t in steps],
                "T_e": self.series.T_e,
                "Comfort Violation": [po.value(block.comfort_violation[self, t]) for t in steps],
            },
            index=index,
        )
        if self.series.comfort_setpoint is not None:
            timeseries["Comfort Setpoint"] = self.series.comfort_setpoint
        static = {"Capacity": self.parameters.reported_capacity, "FixCost": 0, "CAPEX": 0}
        static |= {"OPEX fix": 0.0, "VarCost": 0.0, "OPEX": 0.0, "OPEX var": 0.0}
        return {
            "timeseries": timeseries,
            "static": static,
            "max_load_violation": violation,
            "comfort_violation_Kh": float((timeseries["Comfort Violation"] * model.timeincrement[0]).sum()),
        }


class ThermalZone5R1CBlock(EsmBlock):
    """The variables and energy balances of every zone in the model."""

    def _create(self, group: Iterable[ThermalZone5R1C] | None = None) -> None:
        """Add the three node balances, the comfort band and mean, and the load limits."""
        if group is None:
            return
        zones = list(group)
        model = self.parent_block()
        mismatched = [zone.label for zone in zones if zone.n_steps != len(model.TIMESTEPS)]
        if mismatched:
            raise SpecError(f"The model has {len(model.TIMESTEPS)} steps, the series of zones {mismatched} do not")
        self.ZONES = po.Set(initialize=zones, ordered=True)
        self._add_variables(model)
        self._add_node_balances(model)
        self._add_comfort(model)
        self._add_load_limits(model)

    def heat_flow(self, zone: ThermalZone5R1C, t: int) -> Any:
        """The heat supplied to `zone` in step t, kW."""
        return self.parent_block().flow[zone.heat_bus, zone, t]

    def cool_flow(self, zone: ThermalZone5R1C, t: int) -> Any:
        """The heat removed from `zone` in step t, kW: from its cool bus, else the internal cooling."""
        if zone.cool_bus is None:
            return self.Q_cool_internal[zone, t]
        return self.parent_block().flow[zone.cool_bus, zone, t]

    def _add_variables(self, model: Any) -> None:
        self.T_air = po.Var(self.ZONES, model.TIMESTEPS, within=po.Reals)
        self.T_s = po.Var(self.ZONES, model.TIMESTEPS, within=po.Reals)
        self.T_m = po.Var(self.ZONES, model.TIMESTEPS, within=po.Reals)
        # Cooling with no bus behind it: free and unpriced (docs/model-deviations.md, item 3). Fixed at zero where
        # the zone cannot cool, so every expression reads the same whether or not the zone rejects heat.
        self.Q_cool_internal = po.Var(self.ZONES, model.TIMESTEPS, within=po.NonNegativeReals)
        # The part of T_air above comfort_ub, priced per Kelvin-hour; fixed at zero without a penalty, which keeps
        # the ceiling hard.
        self.comfort_violation = po.Var(self.ZONES, model.TIMESTEPS, within=po.NonNegativeReals)
        for zone in self.ZONES:
            for t in model.TIMESTEPS:
                if not zone.parameters.can_cool:
                    self.Q_cool_internal[zone, t].fix(0.0)
                if zone.parameters.comfort_ub_penalty is None:
                    self.comfort_violation[zone, t].fix(0.0)
        # One slack per zone, priced in the objective: an undersized supply then gives a feasible model that reports
        # the breach instead of an infeasible one.
        self.max_load_violation = po.Var(self.ZONES, within=po.NonNegativeReals)

    def _add_mass_balance(self, model: Any) -> None:
        last = len(model.TIMESTEPS) - 1

        def mass_balance(zone: ThermalZone5R1C, t: int, t_next: int) -> Any:
            """Mass node, Schuetz Eq. (20): the losses of the opaque elements and the door against the storage."""
            p, T_e = zone.parameters, zone.series.T_e[t]
            losses = sum(p.H[element] for element in MASS_ELEMENTS) + p.H_door
            return (
                p.H_ms * (self.T_m[zone, t] - self.T_s[zone, t]) + losses * (self.T_m[zone, t] - T_e)
                == zone.series.gain_mass[t]
                - p.C_m * (self.T_m[zone, t_next] - self.T_m[zone, t]) / model.timeincrement[t]
            )

        def mass_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            # The last step balances against step 0, so T_m closes cyclically; initial_T_m pins step 0 instead.
            if t < last:
                return mass_balance(zone, t, t + 1)
            if zone.parameters.initial_T_m is None:
                return mass_balance(zone, last, 0)
            return po.Constraint.Skip

        def initial_rule(_block: Any, zone: ThermalZone5R1C) -> Any:
            if zone.parameters.initial_T_m is None:
                return po.Constraint.Skip
            return self.T_m[zone, 0] == zone.parameters.initial_T_m

        self.mass_node_balance = po.Constraint(self.ZONES, model.TIMESTEPS, rule=mass_rule)
        self.mass_node_initial = po.Constraint(self.ZONES, rule=initial_rule)

    def _add_node_balances(self, model: Any) -> None:
        self._add_mass_balance(model)

        def surface_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            # Surface node, Schuetz Eq. (21): window transmission driven by T_s.
            p = zone.parameters
            return (
                p.H_ms * (self.T_s[zone, t] - self.T_m[zone, t])
                + p.H_is * (self.T_s[zone, t] - self.T_air[zone, t])
                + p.H["Windows"] * (self.T_s[zone, t] - zone.series.T_e[t])
                == zone.series.gain_surface[t]
            )

        def air_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            # Air node, Schuetz Eq. (22), where heating and cooling enter: ventilation driven by T_air.
            p = zone.parameters
            gain = zone.series.gain_surface if zone.series.gain_air is None else zone.series.gain_air
            return p.H["Ventilation"] * (self.T_air[zone, t] - zone.series.T_e[t]) + p.H_is * (
                self.T_air[zone, t] - self.T_s[zone, t]
            ) == gain[t] - self.cool_flow(zone, t) + self.heat_flow(zone, t)

        self.surface_node_balance = po.Constraint(self.ZONES, model.TIMESTEPS, rule=surface_rule)
        self.air_node_balance = po.Constraint(self.ZONES, model.TIMESTEPS, rule=air_rule)

    def _add_comfort(self, model: Any) -> None:
        def upper_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            return self.T_air[zone, t] <= zone.series.comfort_ub[t] + self.comfort_violation[zone, t]

        def lower_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            if not np.isfinite(zone.series.comfort_lb[t]):
                return po.Constraint.Skip
            return self.T_air[zone, t] >= zone.series.comfort_lb[t]

        def mean_rule(_block: Any, zone: ThermalZone5R1C, window: int) -> Any:
            # The window mean of T_air, weighted by step length so it stays a mean over time. Subtracting the
            # violation caps the credit at comfort_ub: heat above the band cannot pay for hours below the setpoint.
            if window >= len(zone.comfort_windows):
                return po.Constraint.Skip
            steps = zone.comfort_windows[window]
            setpoint = zone.series.comfort_setpoint
            assert setpoint is not None
            return sum(
                model.timeincrement[t] * (self.T_air[zone, t] - self.comfort_violation[zone, t]) for t in steps
            ) >= sum(model.timeincrement[t] * setpoint[t] for t in steps)

        # The comfort band on the air temperature, Kotzur 2018 Eqs. (3.1)-(3.2).
        self.comfort_ub = po.Constraint(self.ZONES, model.TIMESTEPS, rule=upper_rule)
        self.comfort_lb = po.Constraint(self.ZONES, model.TIMESTEPS, rule=lower_rule)
        windows = max(len(zone.comfort_windows) for zone in self.ZONES)
        self.comfort_mean = po.Constraint(self.ZONES, range(windows), rule=mean_rule)

    def _add_load_limits(self, model: Any) -> None:
        # Heating and cooling share the one slack, so the reported violation is the largest single breach.
        def heating_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            return self.heat_flow(zone, t) - self.max_load_violation[zone] <= zone.parameters.max_load

        def cooling_rule(_block: Any, zone: ThermalZone5R1C, t: int) -> Any:
            return self.cool_flow(zone, t) - self.max_load_violation[zone] <= zone.parameters.max_load

        self.max_heating_load = po.Constraint(self.ZONES, model.TIMESTEPS, rule=heating_rule)
        self.max_cooling_load = po.Constraint(self.ZONES, model.TIMESTEPS, rule=cooling_rule)

    def _objective_expression(self) -> Any:
        """The price of the max-load slack and of the comfort violation; solph adds it to the objective."""
        model = self.parent_block()
        expression = sum(
            self.max_load_violation[zone] * zone.parameters.max_load_violation_penalty for zone in self.ZONES
        )
        for zone in self.ZONES:
            penalty = zone.parameters.comfort_ub_penalty
            if penalty is not None:
                # Per Kelvin-hour, so the penalty does not depend on the step length.
                expression += sum(
                    self.comfort_violation[zone, t] * penalty * model.timeincrement[t] for t in model.TIMESTEPS
                )
        return expression


ZONE_SCALARS = tuple(field.name for field in fields(ZoneParameters))
REQUIRED_SCALARS = ("H_ms", "H_is", "H_door", "C_m", "H", "max_load")
ZONE_PARAMETERS = (
    "heat_bus",
    "cool_bus",
    *SERIES_PARAMETERS,
    *OPTIONAL_SERIES,
    "heating_limit_c",
    "heating_window_h",
    *ZONE_SCALARS,
)


def comfort_bounds(params: ComponentParams, T_e: Series) -> tuple[Series, Series]:
    """The zone's floor and ceiling per step (degC), with the floor released outside the heating period.

    `heating_limit_c` (degC) and `heating_window_h` (h, 24 by default) set the heating period. They apply to a band
    set by parameters; a caller's series is used unchanged.
    """
    lower, upper = _required_series(params, "comfort_lb"), _required_series(params, "comfort_ub")
    limit_c = params.get("heating_limit_c")
    if limit_c is None:
        if params.get("heating_window_h") is not None:
            raise SpecError(f"Zone '{params.name}' has a heating_window_h but no heating_limit_c")
        return lower, upper
    if not isinstance(params.profile("comfort_lb"), float):
        raise SpecError(f"Zone '{params.name}' has a heating_limit_c, which applies to a scalar comfort_lb only")
    limit = HeatingLimit(limit_c, params.get("heating_window_h", HeatingLimit.window_h))
    return released_floor(lower, heating_period(T_e, limit, params.context.step_size_h)), upper


def _required_series(params: ComponentParams, key: str) -> Series:
    values = params.series(key)
    if values is None:
        raise SpecError(f"Zone '{params.name}' needs {key}")
    return values


def _missing(params: ComponentParams) -> list[str]:
    return [key for key in ("heat_bus", *SERIES_PARAMETERS, *REQUIRED_SCALARS) if params.get(key) is None]


@factory("zone5r1c", ZONE_PARAMETERS)
def _zone5r1c(params: ComponentParams) -> list[Any]:
    """Thermal zone: the custom ThermalZone5R1C node, with its comfort band from parameters or series."""
    missing = _missing(params)
    if missing:
        raise SpecError(f"Zone '{params.name}' needs {', '.join(missing)}")
    T_e = _required_series(params, "T_e")
    lower, upper = comfort_bounds(params, T_e)
    series = ZoneSeries(
        T_e=T_e,
        gain_mass=_required_series(params, "gain_mass"),
        gain_surface=_required_series(params, "gain_surface"),
        comfort_lb=lower,
        comfort_ub=upper,
        **{key: params.series(key) for key in OPTIONAL_SERIES},
    )
    scalars = {key: params.given[key] for key in ZONE_SCALARS if params.get(key) is not None}
    zone = ThermalZone5R1C(
        params.name, params.bus("heat_bus"), ZoneParameters(**scalars), series, params.optional_bus("cool_bus")
    )
    return [zone]
