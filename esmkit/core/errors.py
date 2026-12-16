"""The exceptions esmkit raises: one base type, and one type per kind of failure."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class EsmkitError(Exception):
    """Base of every error esmkit raises."""


class SpecError(EsmkitError, ValueError):
    """A spec, a component parameter or an input series that cannot be built into a model."""


class ComponentError(EsmkitError):
    """A component type that is defined wrongly: registered twice, or with a block solph would ignore."""


@dataclass(frozen=True)
class SolveAttempt:
    """One solver run that ended without an optimal solution: its options and its termination condition."""

    options: Mapping[str, Any]
    termination_condition: str


class SolveError(EsmkitError, RuntimeError):
    """A solve that ended without an optimal solution, with every solver run it made, in order."""

    def __init__(self, message: str, attempts: Sequence[SolveAttempt] = ()) -> None:
        super().__init__(message)
        self.attempts: tuple[SolveAttempt, ...] = tuple(attempts)


class TimeLimitError(SolveError):
    """A solve that reached its time limit before a run ended optimal or proved that there is no optimum."""


class ResultsError(EsmkitError, LookupError):
    """A series asked of a results dict that the results do not hold."""
