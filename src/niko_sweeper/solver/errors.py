"""Exceptions raised by the solver."""


class SolverError(Exception):
    """Base class for solver failures."""


class UnsatisfiableBoardError(SolverError):
    """The board's numbers and mine total admit no consistent assignment."""


class SolveBudgetExceededError(SolverError):
    """Exact enumeration exceeded its node budget and no fallback is configured."""
