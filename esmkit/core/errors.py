"""The exceptions esmkit raises: one base type, and one type per kind of failure."""


class EsmkitError(Exception):
    """Base of every error esmkit raises."""


class SpecError(EsmkitError, ValueError):
    """A spec, a component parameter or an input series that cannot be built into a model."""


class ComponentError(EsmkitError):
    """A component type that is defined wrongly: registered twice, or with a block solph would ignore."""


class SolveError(EsmkitError, RuntimeError):
    """A solver run that ended without an optimal solution."""


class ResultsError(EsmkitError, LookupError):
    """A series asked of a results dict that the results do not hold."""
