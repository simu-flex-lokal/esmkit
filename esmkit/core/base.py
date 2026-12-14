"""Base classes of a custom component, and the guard against blocks solph would silently skip."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

from oemof import solph
from oemof.network.network import Node
from pyomo.core.base.block import ScalarBlock

from .errors import ComponentError


class EsmComponent(Node, ABC):
    """Base class for a custom solph node that carries its own pyomo block."""

    @abstractmethod
    def constraint_group(self) -> type:
        """The block class holding this component's constraints."""


class EsmBlock(ScalarBlock, ABC):
    """Base class for a component's pyomo block, pre-set as a constraint group."""

    CONSTRAINT_GROUP = True

    @abstractmethod
    def _create(self, group: Iterable[Any] | None = None) -> None:
        """Build the variables and constraints for the nodes in `group`."""


def assert_constraint_groups(nodes: Mapping[str, Any] | Iterable[Any]) -> None:
    """Raise ComponentError if solph's constraint discovery would skip the block of a node.

    solph collects constraints from the blocks flagged `CONSTRAINT_GROUP = True`. A block without the flag is
    dropped without a warning: the model still solves, but the component constrains nothing.

    `nodes` is the node mapping `build_system` returns, or an iterable of nodes; a value may be a list of nodes.
    """
    values = nodes.values() if isinstance(nodes, Mapping) else nodes
    for value in values:
        for node in value if isinstance(value, list | tuple) else [value]:
            _check_constraint_group(node)


def _check_constraint_group(node: Any) -> None:
    constraint_group = getattr(node, "constraint_group", None)
    if constraint_group is None:
        return
    block = constraint_group()
    # Blocks already registered with solph are wired up by definition.
    if block is None or block in solph.Model.CONSTRAINT_GROUPS:
        return
    if not hasattr(block, "CONSTRAINT_GROUP"):
        name = getattr(block, "__name__", block)
        raise ComponentError(
            f"{name} of component '{node.label}' has no CONSTRAINT_GROUP attribute, so solph would silently ignore "
            "its constraints and the component would impose nothing on the solution. Derive it from esmkit.EsmBlock."
        )
