"""Stock solph components, the everyday building blocks of a system spec.

Units are kW, kWh and EUR/kWh throughout. Any numeric parameter may be a scalar or a `"@key"` reference resolved
against the inputs mapping.
"""

from typing import Any

import numpy as np
from oemof import solph

from ..core.errors import SpecError
from ..core.registry import CAPACITY_PARAMETERS, ComponentParams, factory

STORAGE_PARAMETERS = (
    "bus_in",
    "bus_out",
    "self_discharge_per_h",
    "fixed_losses_absolute",
    "charge_efficiency",
    "discharge_efficiency",
    "soc_min",
    "soc_max",
    "charge_power_limit",
    "discharge_power_limit",
    "charge_price",
    "balanced",
    "initial_soc",
    *CAPACITY_PARAMETERS,
)
#: Default efficiency of each direction of a storage, so 0.9025 for the round trip.
DEFAULT_STORAGE_EFFICIENCY = 0.95


@factory("demand", ("bus", "profile"))
def _demand(params: ComponentParams) -> list[Any]:
    """Fixed consumption: a Sink whose inflow is pinned to `profile` (kW)."""
    bus = params.bus("bus")
    return [
        solph.components.Sink(
            label=params.name, inputs={bus: solph.Flow(fix=params.profile("profile"), nominal_capacity=1.0)}
        )
    ]


@factory("source", ("bus", "price", "capacity"))
def _source(params: ComponentParams) -> list[Any]:
    """Unconstrained supply: a Source at `price` (EUR/kWh, free by default) up to `capacity` (kW, unlimited)."""
    flow = solph.Flow(variable_costs=params.profile("price", 0.0), nominal_capacity=params.get("capacity"))
    return [solph.components.Source(label=params.name, outputs={params.bus("bus"): flow})]


@factory("grid", ("bus", "import_price", "export_price", "max_import", "max_export"))
def _grid(params: ComponentParams) -> list[Any]:
    """Grid connection: an import Source, plus an export Sink where `export_price` is given.

    Prices in EUR/kWh, `max_import` and `max_export` in kW.
    """
    bus = params.bus("bus")
    import_flow = solph.Flow(
        variable_costs=params.profile("import_price", 0.0), nominal_capacity=params.get("max_import")
    )
    nodes = [solph.components.Source(label=f"{params.name}_import", outputs={bus: import_flow})]
    export_price = params.profile("export_price")
    if export_price is not None:
        # Revenue is a cost with the opposite sign.
        export_flow = solph.Flow(variable_costs=-export_price, nominal_capacity=params.get("max_export"))
        nodes.append(solph.components.Sink(label=f"{params.name}_export", inputs={bus: export_flow}))
    return nodes


@factory("meter", ("bus_up", "bus_down", "price", "efficiency", "max_power"))
def _meter(params: ComponentParams) -> list[Any]:
    """Metered link from `bus_up` to `bus_down`: `price` (EUR/kWh) on the inflow, `max_power` (kW) on the outflow."""
    down = params.bus("bus_down")
    return [
        solph.components.Converter(
            label=params.name,
            inputs={params.bus("bus_up"): solph.Flow(variable_costs=params.profile("price", 0.0))},
            outputs={down: solph.Flow(nominal_capacity=params.get("max_power"))},
            conversion_factors={down: params.get("efficiency", 1.0)},
        )
    ]


@factory("pv", ("bus", "specific_yield", "curtailable", *CAPACITY_PARAMETERS))
def _pv(params: ComponentParams) -> list[Any]:
    """Photovoltaics: a Source driven by `specific_yield` (kW per kW installed).

    `curtailable` makes the yield an upper bound instead of a fixed output. The size is `capacity` (kW) or comes
    from the investment parameters.
    """
    yield_profile = params.profile("specific_yield")
    limit = {"maximum": yield_profile} if params.get("curtailable", True) else {"fix": yield_profile}
    flow = solph.Flow(nominal_capacity=params.capacity(), **limit)
    return [solph.components.Source(label=params.name, outputs={params.bus("bus"): flow})]


@factory("heat_pump", ("bus_in", "bus_out", "cop", *CAPACITY_PARAMETERS))
def _heat_pump(params: ComponentParams) -> list[Any]:
    """Heat pump: a Converter lifting power from `bus_in` onto `bus_out` at `cop` (-).

    The size is `capacity` (kW of heat) or comes from the investment parameters.
    """
    bus_in, bus_out = params.bus("bus_in"), params.bus("bus_out")
    cop = params.series("cop")
    if cop is None:
        raise SpecError(f"Component '{params.name}' needs a 'cop'")
    nominal = params.capacity()
    is_available = cop > 0
    # solph keys a conversion factor on its flow, here the input, so the factor is the electricity per unit of
    # heat, 1/COP. Steps without a positive COP have no inverse; the output's maximum switches them off.
    electricity_per_heat = np.divide(1.0, cop, out=np.zeros_like(cop), where=is_available)
    if nominal is None and not is_available.all():
        raise SpecError(f"Component '{params.name}' has steps without a positive COP, which needs a capacity")
    output = solph.Flow() if nominal is None else solph.Flow(nominal_capacity=nominal, maximum=is_available * 1.0)
    return [
        solph.components.Converter(
            label=params.name,
            inputs={bus_in: solph.Flow()},
            outputs={bus_out: output},
            conversion_factors={bus_in: electricity_per_heat},
        )
    ]


@factory("battery", STORAGE_PARAMETERS)
def _battery(params: ComponentParams) -> list[Any]:
    """Electricity storage: a GenericStorage with the parameters of `storage`."""
    return [storage(params, params.profile("fixed_losses_absolute", 0.0))]


@factory("thermal_storage", (*STORAGE_PARAMETERS, "standby_loss_kW"))
def _thermal_storage(params: ComponentParams) -> list[Any]:
    """Heat storage: as `battery`; `standby_loss_kW` names the constant loss in kW, solph's fixed_losses_absolute."""
    if params.get("standby_loss_kW") is not None and params.get("fixed_losses_absolute") is not None:
        raise SpecError(f"Component '{params.name}' gives both 'standby_loss_kW' and 'fixed_losses_absolute'")
    standby = params.profile("standby_loss_kW")
    return [storage(params, params.profile("fixed_losses_absolute", 0.0) if standby is None else standby)]


def storage(params: ComponentParams, fixed_losses_kw: Any) -> Any:
    """The GenericStorage behind `battery` and `thermal_storage`, losing `fixed_losses_kw` per step.

    Reads `bus_in`, `bus_out`, `self_discharge_per_h` (1/h), `charge_efficiency` and `discharge_efficiency`,
    `soc_min` and `soc_max` (shares of the capacity), `charge_power_limit` and `discharge_power_limit` (kW),
    `charge_price` (EUR/kWh charged, free by default), `balanced`, `initial_soc`, and `capacity` (kWh) or the
    investment parameters. A `charge_price` above what shifting can earn keeps the storage out of any arbitrage:
    it is then used only where the system is infeasible without it. A given `initial_soc` means an open horizon,
    so it replaces solph's periodic balance (end equals start).
    """
    initial = params.get("initial_soc")
    charge = solph.Flow(
        nominal_capacity=params.get("charge_power_limit"), variable_costs=params.profile("charge_price", 0.0)
    )
    return solph.components.GenericStorage(
        label=params.name,
        loss_rate=params.get("self_discharge_per_h", 0.0),
        fixed_losses_absolute=fixed_losses_kw,
        inflow_conversion_factor=params.get("charge_efficiency", DEFAULT_STORAGE_EFFICIENCY),
        outflow_conversion_factor=params.get("discharge_efficiency", DEFAULT_STORAGE_EFFICIENCY),
        min_storage_level=params.get("soc_min", 0.0),
        max_storage_level=params.get("soc_max", 1.0),
        balanced=params.get("balanced", True) if initial is None else False,
        initial_storage_level=initial,
        inputs={params.bus("bus_in"): charge},
        outputs={params.bus("bus_out"): solph.Flow(nominal_capacity=params.get("discharge_power_limit"))},
        nominal_capacity=params.capacity(),
    )
