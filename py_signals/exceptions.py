"""
Custom exceptions for py-tidysignals.

All exceptions inherit from TidySignalsError for easy catching.
"""


class TidySignalsError(Exception):
    """Base exception for py-tidysignals."""

    pass


class VintageIntegrityError(TidySignalsError):
    """
    Raised when vintage discipline is violated (look-ahead detected).

    This occurs when data_vintage > observation_date for any row,
    indicating that data was used before it was actually available.

    Attributes
    ----------
    message : str
        Description of the violation
    violations : list[dict], optional
        Details of rows with violations
    """

    def __init__(self, message: str, violations: list[dict] | None = None):
        super().__init__(message)
        self.message = message
        self.violations = violations or []

    def __str__(self) -> str:
        if self.violations:
            n = len(self.violations)
            return f"{self.message} ({n} violation{'s' if n > 1 else ''} detected)"
        return self.message


class AlignmentError(TidySignalsError):
    """
    Raised when alignment fails.

    This can occur when:
    - No matching rows found between fundamentals and forwards
    - Mismatched date ranges
    - Missing required columns

    Attributes
    ----------
    message : str
        Description of the alignment failure
    details : dict, optional
        Additional context about the failure
    """

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InsufficientDataError(TidySignalsError):
    """
    Raised when insufficient data for analysis.

    This occurs when:
    - Too few observations for statistical tests
    - Missing required horizons
    - Incomplete cohorts when complete ones are required

    Attributes
    ----------
    message : str
        Description of the data insufficiency
    required : int, optional
        Minimum required observations
    actual : int, optional
        Actual observations available
    """

    def __init__(
        self,
        message: str,
        required: int | None = None,
        actual: int | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.required = required
        self.actual = actual

    def __str__(self) -> str:
        if self.required is not None and self.actual is not None:
            return f"{self.message} (required: {self.required}, got: {self.actual})"
        return self.message


class ConfigurationError(TidySignalsError, ValueError):
    """
    Raised for invalid configuration.

    This occurs when:
    - Invalid parameter combinations
    - Mutually exclusive options both specified
    - Missing required parameters

    Also subclasses the built-in ``ValueError`` so that code (and tests)
    catching ``ValueError`` for bad arguments continues to work while callers
    can catch the more specific ``ConfigurationError``.

    Attributes
    ----------
    message : str
        Description of the configuration error
    parameter : str, optional
        Name of the problematic parameter
    """

    def __init__(self, message: str, parameter: str | None = None):
        super().__init__(message)
        self.message = message
        self.parameter = parameter

    def __str__(self) -> str:
        if self.parameter:
            return f"{self.message} (parameter: {self.parameter})"
        return self.message
