"""
Unit tests for custom exceptions.

Tests cover all custom exception types, their attributes, and string representations.
"""

import pytest

from py_signals.exceptions import (
    AlignmentError,
    ConfigurationError,
    InsufficientDataError,
    TidySignalsError,
    VintageIntegrityError,
)


class TestTidySignalsError:
    """Test base exception class."""

    def test_base_exception_inheritance(self):
        """Test that TidySignalsError inherits from Exception."""
        error = TidySignalsError("test message")
        assert isinstance(error, Exception)
        assert str(error) == "test message"

    def test_can_be_raised_and_caught(self):
        """Test that TidySignalsError can be raised and caught."""
        with pytest.raises(TidySignalsError, match="test error"):
            raise TidySignalsError("test error")


class TestVintageIntegrityError:
    """Test VintageIntegrityError exception."""

    def test_initialization_without_violations(self):
        """Test VintageIntegrityError initialization without violations."""
        error = VintageIntegrityError("Look-ahead bias detected")
        assert error.message == "Look-ahead bias detected"
        assert error.violations == []
        assert isinstance(error, TidySignalsError)

    def test_initialization_with_violations(self):
        """Test VintageIntegrityError initialization with violations list."""
        violations = [
            {
                "index": 0,
                "observation_date": "2025-01-15",
                "vintage": "2025-01-20",
                "lag_days": 5,
            },
            {
                "index": 1,
                "observation_date": "2025-01-16",
                "vintage": "2025-01-25",
                "lag_days": 9,
            },
        ]
        error = VintageIntegrityError("Look-ahead bias detected", violations=violations)
        assert error.message == "Look-ahead bias detected"
        assert error.violations == violations
        assert len(error.violations) == 2

    def test_str_without_violations(self):
        """Test string representation without violations."""
        error = VintageIntegrityError("Look-ahead bias detected")
        assert str(error) == "Look-ahead bias detected"

    def test_str_with_single_violation(self):
        """Test string representation with single violation."""
        violations = [
            {
                "index": 0,
                "observation_date": "2025-01-15",
                "vintage": "2025-01-20",
                "lag_days": 5,
            }
        ]
        error = VintageIntegrityError("Look-ahead bias detected", violations=violations)
        assert str(error) == "Look-ahead bias detected (1 violation detected)"

    def test_str_with_multiple_violations(self):
        """Test string representation with multiple violations."""
        violations = [
            {"index": 0, "observation_date": "2025-01-15", "vintage": "2025-01-20"},
            {"index": 1, "observation_date": "2025-01-16", "vintage": "2025-01-25"},
            {"index": 2, "observation_date": "2025-01-17", "vintage": "2025-01-22"},
        ]
        error = VintageIntegrityError("Look-ahead bias detected", violations=violations)
        assert str(error) == "Look-ahead bias detected (3 violations detected)"

    def test_can_be_raised_and_caught(self):
        """Test that VintageIntegrityError can be raised and caught."""
        violations = [{"index": 0, "observation_date": "2025-01-15"}]
        with pytest.raises(VintageIntegrityError) as exc_info:
            raise VintageIntegrityError("test error", violations=violations)

        assert exc_info.value.violations == violations
        assert "test error" in str(exc_info.value)

    def test_catches_as_base_exception(self):
        """Test that VintageIntegrityError can be caught as TidySignalsError."""
        with pytest.raises(TidySignalsError):
            raise VintageIntegrityError("test error")


class TestAlignmentError:
    """Test AlignmentError exception."""

    def test_initialization_without_details(self):
        """Test AlignmentError initialization without details."""
        error = AlignmentError("No matching rows found")
        assert error.message == "No matching rows found"
        assert error.details == {}
        assert isinstance(error, TidySignalsError)

    def test_initialization_with_details(self):
        """Test AlignmentError initialization with details dict."""
        details = {
            "fundamentals_rows": 100,
            "forwards_rows": 50,
            "matched_rows": 0,
            "date_range": "2024-01-01 to 2024-12-31",
        }
        error = AlignmentError("Alignment failed", details=details)
        assert error.message == "Alignment failed"
        assert error.details == details
        assert error.details["fundamentals_rows"] == 100
        assert error.details["matched_rows"] == 0

    def test_str_representation(self):
        """Test string representation."""
        error = AlignmentError("No matching rows found")
        assert str(error) == "No matching rows found"

    def test_can_be_raised_and_caught(self):
        """Test that AlignmentError can be raised and caught."""
        details = {"reason": "date mismatch"}
        with pytest.raises(AlignmentError) as exc_info:
            raise AlignmentError("test error", details=details)

        assert exc_info.value.details == details
        assert "test error" in str(exc_info.value)

    def test_catches_as_base_exception(self):
        """Test that AlignmentError can be caught as TidySignalsError."""
        with pytest.raises(TidySignalsError):
            raise AlignmentError("test error")


class TestInsufficientDataError:
    """Test InsufficientDataError exception."""

    def test_initialization_without_counts(self):
        """Test InsufficientDataError initialization without required/actual counts."""
        error = InsufficientDataError("Not enough observations")
        assert error.message == "Not enough observations"
        assert error.required is None
        assert error.actual is None
        assert isinstance(error, TidySignalsError)

    def test_initialization_with_counts(self):
        """Test InsufficientDataError initialization with required and actual counts."""
        error = InsufficientDataError("Not enough observations", required=30, actual=15)
        assert error.message == "Not enough observations"
        assert error.required == 30
        assert error.actual == 15

    def test_str_without_counts(self):
        """Test string representation without counts."""
        error = InsufficientDataError("Not enough observations")
        assert str(error) == "Not enough observations"

    def test_str_with_counts(self):
        """Test string representation with counts."""
        error = InsufficientDataError("Not enough observations", required=30, actual=15)
        assert str(error) == "Not enough observations (required: 30, got: 15)"

    def test_str_with_partial_counts(self):
        """Test string representation with only required count."""
        error = InsufficientDataError("Not enough observations", required=30)
        # Should fall back to base message when both are not provided
        assert str(error) == "Not enough observations"

    def test_can_be_raised_and_caught(self):
        """Test that InsufficientDataError can be raised and caught."""
        with pytest.raises(InsufficientDataError) as exc_info:
            raise InsufficientDataError("test error", required=100, actual=50)

        assert exc_info.value.required == 100
        assert exc_info.value.actual == 50
        assert "required: 100, got: 50" in str(exc_info.value)

    def test_catches_as_base_exception(self):
        """Test that InsufficientDataError can be caught as TidySignalsError."""
        with pytest.raises(TidySignalsError):
            raise InsufficientDataError("test error")


class TestConfigurationError:
    """Test ConfigurationError exception."""

    def test_initialization_without_parameter(self):
        """Test ConfigurationError initialization without parameter name."""
        error = ConfigurationError("Invalid configuration")
        assert error.message == "Invalid configuration"
        assert error.parameter is None
        assert isinstance(error, TidySignalsError)

    def test_initialization_with_parameter(self):
        """Test ConfigurationError initialization with parameter name."""
        error = ConfigurationError("Invalid value", parameter="window_size")
        assert error.message == "Invalid value"
        assert error.parameter == "window_size"

    def test_str_without_parameter(self):
        """Test string representation without parameter."""
        error = ConfigurationError("Invalid configuration")
        assert str(error) == "Invalid configuration"

    def test_str_with_parameter(self):
        """Test string representation with parameter."""
        error = ConfigurationError("Invalid value", parameter="window_size")
        assert str(error) == "Invalid value (parameter: window_size)"

    def test_can_be_raised_and_caught(self):
        """Test that ConfigurationError can be raised and caught."""
        with pytest.raises(ConfigurationError) as exc_info:
            raise ConfigurationError("test error", parameter="test_param")

        assert exc_info.value.parameter == "test_param"
        assert "parameter: test_param" in str(exc_info.value)

    def test_catches_as_base_exception(self):
        """Test that ConfigurationError can be caught as TidySignalsError."""
        with pytest.raises(TidySignalsError):
            raise ConfigurationError("test error")


class TestExceptionHierarchy:
    """Test exception hierarchy and polymorphism."""

    def test_all_inherit_from_base(self):
        """Test that all custom exceptions inherit from TidySignalsError."""
        exceptions = [
            VintageIntegrityError("test"),
            AlignmentError("test"),
            InsufficientDataError("test"),
            ConfigurationError("test"),
        ]

        for exc in exceptions:
            assert isinstance(exc, TidySignalsError)
            assert isinstance(exc, Exception)

    def test_catch_all_with_base_exception(self):
        """Test that all exceptions can be caught with TidySignalsError."""
        exception_types = [
            VintageIntegrityError,
            AlignmentError,
            InsufficientDataError,
            ConfigurationError,
        ]

        for exc_type in exception_types:
            with pytest.raises(TidySignalsError):
                raise exc_type("test error")

    def test_specific_exception_matching(self):
        """Test that specific exceptions can still be caught specifically."""
        with pytest.raises(VintageIntegrityError):
            raise VintageIntegrityError("test")

        with pytest.raises(AlignmentError):
            raise AlignmentError("test")

        with pytest.raises(InsufficientDataError):
            raise InsufficientDataError("test")

        with pytest.raises(ConfigurationError):
            raise ConfigurationError("test")
