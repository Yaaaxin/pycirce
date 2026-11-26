"""Exception and warning types raised by pycirce."""

from __future__ import annotations

__all__ = [
    "CirceDataError",
    "CirceError",
    "ConvergenceWarning",
    "IdentifiabilityError",
    "IdentifiabilityWarning",
    "NumericalWarning",
]


class CirceError(Exception):
    """Base class for all pycirce errors."""


class CirceDataError(CirceError, ValueError):
    """Input data or parameters violate a documented requirement."""


class IdentifiabilityError(CirceError):
    """A quantity is requested that the data cannot identify (singular information)."""


class ConvergenceWarning(UserWarning):
    """An iterative fit stopped before meeting its convergence criteria."""


class NumericalWarning(RuntimeWarning):
    """A numerical safeguard was triggered (for example a non-monotone EM step)."""


class IdentifiabilityWarning(UserWarning):
    """Some parameters are not identifiable from the data; their estimates are arbitrary."""
