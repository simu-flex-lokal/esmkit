"""Solving a built system, and reading flows, storage contents and invested capacities out of the solved model."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pyomo.environ as po
from oemof import solph

from .solverutils import SolveReport, solve_model

type NodeResults = dict[str, Any]


def solve(
    model_or_system: Any,
    solver: str | None = None,
    *,
    tee: bool = False,
    options: Mapping[str, Any] | None = None,
    time_limit_s: float | None = None,
) -> tuple[Any, SolveReport]:
    """Solve an energy system, or a model already built and modified; SolveError unless the solve ends optimal.

    A `solph.EnergySystem` is wrapped in a `solph.Model` here. `solver` is detected when omitted, and `options`
    replace the solver's defaults. `time_limit_s` bounds the solve, every run of the HiGHS ladder together (s; None: no
    limit); reaching it raises TimeLimitError, a SolveError. Returns the solved model and the report of the solve.
    """
    model = model_or_system
    if isinstance(model_or_system, solph.EnergySystem):
        model = solph.Model(model_or_system)
    return model, solve_model(model, solver=solver, tee=tee, options=options, time_limit_s=time_limit_s)


def objective_value(model: Any) -> float:
    """The objective value of the solved model, EUR."""
    return float(po.value(model.objective))


def flow_series(model: Any, source: Any, target: Any, index: pd.Index | None = None) -> pd.Series:
    """The flow from `source` to `target` per step, kW."""
    values = np.array([po.value(model.flow[source, target, t]) for t in model.TIMESTEPS])
    return pd.Series(values, index=index)


def node_results(model: Any, nodes: Mapping[str, Any], index: pd.Index | None = None) -> dict[str, NodeResults]:
    """The result series of every component of a solved model, as `{component name: {series name: values}}`.

    A node with its own `results(model, index)` method reports through it, the hook custom components such as the
    thermal zone use to expose their states; every other node reports its in- and outflows. `index` reaches the flow
    series only: `storage_content` is a state at the interval bounds, one value longer, and comes back unindexed.
    """
    return {name: _component_results(model, node, index) for name, node in nodes.items()}


def _component_results(model: Any, node: Any, index: pd.Index | None) -> NodeResults:
    collected: NodeResults = {}
    for item in node if isinstance(node, list) else [node]:
        own = getattr(item, "results", None)
        if callable(own):
            return dict(own(model, index))
        single = _generic_node_results(model, item, index)
        labels = collected.pop("labels", []) + single.pop("labels")
        collected.update(single)
        collected["labels"] = labels
    return collected


def _generic_node_results(model: Any, node: Any, index: pd.Index | None) -> NodeResults:
    out: NodeResults = {}
    for bus in getattr(node, "inputs", {}):
        out[f"in_{bus.label}"] = flow_series(model, bus, node, index)
    for bus in getattr(node, "outputs", {}):
        out[f"out_{bus.label}"] = flow_series(model, node, bus, index)
    if isinstance(node, solph.components.GenericStorage):
        block = _storage_block(model, node)
        if block is not None:
            # Over TIMEPOINTS: the content is a state at the interval bounds, one value more than the flows.
            out["storage_content"] = pd.Series([po.value(block.storage_content[node, t]) for t in model.TIMEPOINTS])
    capacity = _invested_capacity(model, node)
    if capacity is not None:
        out["capacity"] = capacity
    out["labels"] = [str(node.label)]
    return out


def _storage_block(model: Any, node: Any) -> Any:
    """The storage block a node lives in.

    solph offers no lookup from node to block, and the dispatch and the investment variant are separate blocks, so
    the block is found by membership where possible and by trial indexing otherwise.
    """
    for attr in ("GenericStorageBlock", "GenericInvestmentStorageBlock"):
        block = getattr(model, attr, None)
        if block is None:
            continue
        if node in getattr(block, "STORAGES", []) or _has_index(block, "storage_content", (node, 0)):
            return block
    return None


def _has_index(block: Any, component: str, key: tuple[Any, ...]) -> bool:
    if not hasattr(block, component):
        return False
    try:
        getattr(block, component)[key]
    except (KeyError, ValueError):
        return False
    return True


def _invested_capacity(model: Any, node: Any) -> float | None:
    """A node's invested capacity, or None where it has no investment.

    The investment variable is indexed by the flow or by the storage, with no lookup for which index belongs to a
    node, so each candidate index is tried.
    """
    flows = model.InvestmentFlowBlock if hasattr(model, "InvestmentFlowBlock") else None
    candidates: list[tuple[Any, tuple[Any, ...]]] = [(flows, (node, bus, 0)) for bus in getattr(node, "outputs", {})]
    candidates += [(flows, (bus, node, 0)) for bus in getattr(node, "inputs", {})]
    candidates.append((getattr(model, "GenericInvestmentStorageBlock", None), (node, 0)))
    for block, key in candidates:
        if block is not None and _has_index(block, "invest", key):
            return float(po.value(block.invest[key]))
    return None
