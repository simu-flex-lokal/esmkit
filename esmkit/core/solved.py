"""A solved solph model read on the system's index: flows, storage contents and invested capacities."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyomo.environ as po


@dataclass(frozen=True, eq=False)
class Solved:
    """A solved solph model and the system's index."""

    model: Any
    index: pd.DatetimeIndex

    def value(self, expression: Any) -> float:
        """The value of a pyomo variable or expression."""
        return float(po.value(expression))

    def flow(self, source: Any, target: Any) -> "pd.Series[float]":
        """The flow from node `source` to node `target` per step, kW."""
        values = [po.value(self.model.flow[source, target, t]) for t in self.model.TIMESTEPS]
        return pd.Series(np.asarray(values, dtype=np.float64), index=self.index)

    def series(self, values: Any) -> "pd.Series[float]":
        """`values`, one per step, as a series on the index."""
        return pd.Series(np.asarray(values, dtype=np.float64), index=self.index)

    @property
    def bounds(self) -> pd.DatetimeIndex:
        """The bounds of the steps: the index and the end of its last step."""
        end = self.index[-1] + (self.index[-1] - self.index[-2])
        return pd.DatetimeIndex(self.index.append(pd.DatetimeIndex([end])))

    def storage_content(self, storage: Any) -> "pd.Series[float]":
        """The content of a storage at the bounds of the steps (kWh), one value more than there are steps."""
        block = _storage_block(self.model, storage)
        values = [po.value(block.storage_content[storage, t]) for t in self.model.TIMEPOINTS]
        return pd.Series(np.asarray(values, dtype=np.float64), index=self.bounds)

    def invested(self, node: Any) -> float:
        """The capacity the optimisation invested in for `node`, in the unit of its capacity.

        The investment variable is indexed by the flow or by the storage, with no lookup for which index belongs to
        a node, so each candidate index is tried.
        """
        flows = getattr(self.model, "InvestmentFlowBlock", None)
        candidates: list[tuple[Any, tuple[Any, ...]]] = [
            (flows, (node, bus, 0)) for bus in getattr(node, "outputs", {})
        ]
        candidates += [(flows, (bus, node, 0)) for bus in getattr(node, "inputs", {})]
        candidates.append((getattr(self.model, "GenericInvestmentStorageBlock", None), (node, 0)))
        for block, key in candidates:
            if block is not None and _has_index(block, "invest", key):
                return float(po.value(block.invest[key]))
        raise LookupError(f"Node '{node.label}' has no investment")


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
    raise LookupError(f"Node '{node.label}' is no storage of the model")


def _has_index(block: Any, component: str, key: tuple[Any, ...]) -> bool:
    if not hasattr(block, component):
        return False
    try:
        getattr(block, component)[key]
    except (KeyError, ValueError):
        return False
    return True
