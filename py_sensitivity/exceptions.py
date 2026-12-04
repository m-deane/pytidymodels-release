"""
Exceptions for py_sensitivity.

Defines the exception hierarchy used by sensitivity analysis methods to
report problems with input data, recipe resolution, or method requirements.
"""


class SensitivityError(Exception):
    """Base exception for all py_sensitivity errors."""


class MissingHistoryBufferError(SensitivityError):
    """
    Raised when a sensitivity method requires a history buffer for raw-input
    perturbation on a workflow that contains lag/rolling/expanding/ewm steps,
    and no buffer was supplied (and no fallback is available).
    """


class UnresolvedVariableError(SensitivityError):
    """
    Raised when a user-facing variable name cannot be resolved to a baked
    column or to any column in the fitted blueprint.
    """


class IncompatibleMethodError(SensitivityError):
    """
    Raised when a requested sensitivity method is incompatible with the model
    type, perturbation strategy, or workflow configuration (e.g. PDP on a
    raw-path time series model without a history buffer).
    """
