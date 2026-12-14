"""Series derived from a results dict: the flows on a bus, and the exchange at the grid connection.

Both are plain pandas and useful without drawing anything; the net grid exchange is the one series per building a
load flow computation consumes.
"""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .errors import ResultsError
from .spec import SystemSpec

#: The buses the thermal zone is assumed to draw from when no spec says otherwise.
DEFAULT_ZONE_BUSES = {"heat_bus": "heat", "cool_bus": "cool"}


def bus_flows(results: Mapping[str, Any], bus: str, spec: SystemSpec | Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Every flow on one bus in kW, one column per component: into the bus positive, out of it negative.

    Generation, import and discharge are positive; demand, export and charging negative. A component doing both nets
    to one column, so a battery reads positive while discharging. Components are found from the `in_<bus>` and
    `out_<bus>` keys `node_results` produces. The thermal zone reports a "timeseries" frame instead of flows, so its
    heating and cooling loads are added from there; `spec` tells which buses it is attached to, without it the
    DEFAULT_ZONE_BUSES are assumed.
    """
    columns: dict[str, Any] = {}
    for name, res in results.items():
        if not isinstance(res, dict):
            continue
        if "timeseries" in res:
            columns.update(_zone_flows(name, res, bus, spec))
            continue
        into, out_of = res.get(f"out_{bus}"), res.get(f"in_{bus}")
        if into is None and out_of is None:
            continue
        columns[name] = (0.0 if into is None else into) - (0.0 if out_of is None else out_of)
    return pd.DataFrame(columns) if columns else pd.DataFrame()


def _zone_buses(name: str, spec: SystemSpec | Mapping[str, Any] | None) -> dict[str, str]:
    components = spec.components if isinstance(spec, SystemSpec) else (spec or {}).get("components", {})
    params = components.get(name, {})
    return {key: params.get(key, default) for key, default in DEFAULT_ZONE_BUSES.items()}


def _zone_flows(
    name: str, res: Mapping[str, Any], bus: str, spec: SystemSpec | Mapping[str, Any] | None
) -> dict[str, pd.Series]:
    """The thermal zone's withdrawals, which it reports as loads, not as flows."""
    buses = _zone_buses(name, spec)
    frame = res["timeseries"]
    if bus == buses["heat_bus"] and "Heating Load" in frame:
        return {name: -frame["Heating Load"]}
    if bus == buses["cool_bus"] and "Cooling Load" in frame:
        return {name: -frame["Cooling Load"]}
    return {}


def net_grid_exchange(results: Mapping[str, Any], name: str = "grid", bus: str = "elec") -> pd.Series:
    """Net exchange at the grid connection in kW, positive while drawing from the grid.

    The grid component is an import Source and an export Sink under one name: `out_<bus>` is the import, `in_<bus>`
    the export.
    """
    if name not in results:
        raise ResultsError(f"No component '{name}' in the results - available: {sorted(results)}")
    imported, exported = results[name].get(f"out_{bus}"), results[name].get(f"in_{bus}")
    if imported is None and exported is None:
        raise ResultsError(f"Component '{name}' has no flows on bus '{bus}'")
    if imported is None:
        return -exported
    if exported is None:
        return imported
    return imported - exported
