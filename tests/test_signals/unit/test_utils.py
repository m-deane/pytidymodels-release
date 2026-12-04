"""
Unit tests for utility functions.

Tests cover validation utilities and horizon calculation functions.
"""

from datetime import datetime

import pandas as pd
import pytest

from py_signals.exceptions import ConfigurationError, VintageIntegrityError
from py_signals.utils.horizon import (
    add_months,
    _compute_relative_horizon,
    date_to_period,
    horizon_to_label,
    parse_period,
    _period_to_date,
)
from py_signals.utils.validation import (
    _validate_date_column,
    validate_positive_integer,
    _validate_required_columns,
    _validate_vintage_integrity,
)


class TestValidateRequiredColumns:
    """Test _validate_required_columns function."""

    def test_all_columns_present(self):
        """Test validation passes when all required columns are present."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        required = ["observation_date", "data_vintage", "target_period", "value"]

        # Should not raise
        _validate_required_columns(df, required)

    def test_missing_single_column(self):
        """Test error when a single required column is missing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "value": [45.2],
            }
        )
        required = ["observation_date", "data_vintage", "target_period", "value"]

        with pytest.raises(ConfigurationError, match="missing required columns"):
            _validate_required_columns(df, required)

    def test_missing_multiple_columns(self):
        """Test error when multiple required columns are missing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "value": [45.2],
            }
        )
        required = ["observation_date", "data_vintage", "target_period", "value"]

        with pytest.raises(ConfigurationError) as exc_info:
            _validate_required_columns(df, required)

        error_msg = str(exc_info.value)
        assert "data_vintage" in error_msg
        assert "target_period" in error_msg

    def test_custom_context_message(self):
        """Test that custom context appears in error message."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        required = ["a", "b", "c"]

        with pytest.raises(ConfigurationError, match="CustomContext") as exc_info:
            _validate_required_columns(df, required, context="CustomContext")

        assert "CustomContext" in str(exc_info.value)

    def test_empty_required_list(self):
        """Test validation passes with empty required list."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        required = []

        # Should not raise
        _validate_required_columns(df, required)

    def test_extra_columns_allowed(self):
        """Test that extra columns in DataFrame are allowed."""
        df = pd.DataFrame(
            {
                "required_col": [1, 2, 3],
                "extra_col1": [4, 5, 6],
                "extra_col2": [7, 8, 9],
            }
        )
        required = ["required_col"]

        # Should not raise
        _validate_required_columns(df, required)


class TestValidateDateColumn:
    """Test _validate_date_column function."""

    def test_valid_iso_format_dates(self):
        """Test conversion of valid ISO format date strings."""
        df = pd.DataFrame(
            {
                "date_col": ["2025-01-15", "2025-01-16", "2025-01-17"],
            }
        )

        result = _validate_date_column(df, "date_col")

        assert isinstance(result, pd.Series)
        assert len(result) == 3
        assert result.iloc[0] == pd.Timestamp("2025-01-15")
        assert all(isinstance(d, pd.Timestamp) for d in result)

    def test_valid_mixed_date_formats(self):
        """Test conversion of various valid date formats."""
        df = pd.DataFrame(
            {
                "date_col": ["2025-01-15", "01/16/2025", "2025-01-17"],
            }
        )

        result = _validate_date_column(df, "date_col")

        assert isinstance(result, pd.Series)
        assert len(result) == 3
        assert all(isinstance(d, pd.Timestamp) for d in result)

    def test_already_datetime_column(self):
        """Test with column that is already datetime."""
        df = pd.DataFrame(
            {
                "date_col": pd.to_datetime(["2025-01-15", "2025-01-16"]),
            }
        )

        result = _validate_date_column(df, "date_col")

        assert isinstance(result, pd.Series)
        assert all(isinstance(d, pd.Timestamp) for d in result)

    def test_invalid_date_strings(self):
        """Test error with invalid date strings."""
        df = pd.DataFrame(
            {
                "date_col": ["not-a-date", "2025-01-16"],
            }
        )

        with pytest.raises(ConfigurationError, match="cannot be converted to datetime"):
            _validate_date_column(df, "date_col")

    def test_custom_context_message(self):
        """Test that custom context appears in error message."""
        df = pd.DataFrame(
            {
                "date_col": ["invalid", "date"],
            }
        )

        with pytest.raises(ConfigurationError, match="CustomContext") as exc_info:
            _validate_date_column(df, "date_col", context="CustomContext")

        assert "CustomContext" in str(exc_info.value)

    def test_numeric_dates(self):
        """Test conversion of numeric timestamps."""
        df = pd.DataFrame(
            {
                "date_col": [
                    1704067200000,  # 2024-01-01 00:00:00 in milliseconds
                    1704153600000,  # 2024-01-02 00:00:00 in milliseconds
                ],
            }
        )

        result = _validate_date_column(df, "date_col")

        assert isinstance(result, pd.Series)
        assert all(isinstance(d, pd.Timestamp) for d in result)


class TestValidateVintageIntegrity:
    """Test _validate_vintage_integrity function."""

    def test_valid_vintage_discipline(self):
        """Test validation passes when all vintages are valid."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16", "2025-01-17"]),
                "data_vintage": pd.to_datetime(["2025-01-10", "2025-01-15", "2025-01-16"]),
            }
        )

        is_valid, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert is_valid is True
        assert violations == []

    def test_vintage_equal_to_observation_date(self):
        """Test validation passes when vintage equals observation date."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16"]),
                "data_vintage": pd.to_datetime(["2025-01-15", "2025-01-16"]),
            }
        )

        is_valid, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert is_valid is True
        assert violations == []

    def test_single_violation(self):
        """Test detection of single vintage violation."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16"]),
                "data_vintage": pd.to_datetime(["2025-01-20", "2025-01-15"]),  # First row violates
            }
        )

        is_valid, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert is_valid is False
        assert len(violations) == 1
        assert violations[0]["index"] == 0
        assert violations[0]["lag_days"] == 5

    def test_multiple_violations(self):
        """Test detection of multiple vintage violations."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15", "2025-01-16", "2025-01-17"]),
                "data_vintage": pd.to_datetime(
                    ["2025-01-20", "2025-01-25", "2025-01-16"]  # First two violate
                ),
            }
        )

        is_valid, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert is_valid is False
        assert len(violations) == 2
        assert violations[0]["index"] == 0
        assert violations[0]["lag_days"] == 5
        assert violations[1]["index"] == 1
        assert violations[1]["lag_days"] == 9

    def test_raise_on_violation_true(self):
        """Test that exception is raised when raise_on_violation=True."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "data_vintage": pd.to_datetime(["2025-01-20"]),
            }
        )

        with pytest.raises(VintageIntegrityError, match="Look-ahead bias detected"):
            _validate_vintage_integrity(
                df, "observation_date", "data_vintage", raise_on_violation=True
            )

    def test_raise_on_violation_false(self):
        """Test that no exception is raised when raise_on_violation=False."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "data_vintage": pd.to_datetime(["2025-01-20"]),
            }
        )

        # Should not raise
        is_valid, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert is_valid is False
        assert len(violations) == 1

    def test_violation_details(self):
        """Test that violation details contain all expected fields."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "data_vintage": pd.to_datetime(["2025-01-20"]),
            }
        )

        _, violations = _validate_vintage_integrity(
            df, "observation_date", "data_vintage", raise_on_violation=False
        )

        assert len(violations) == 1
        violation = violations[0]
        assert "index" in violation
        assert "observation_date" in violation
        assert "vintage" in violation
        assert "lag_days" in violation
        assert violation["lag_days"] == 5

    def test_custom_context_in_exception(self):
        """Test that custom context appears in exception message."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "data_vintage": pd.to_datetime(["2025-01-20"]),
            }
        )

        with pytest.raises(VintageIntegrityError, match="CustomContext") as exc_info:
            _validate_vintage_integrity(
                df,
                "observation_date",
                "data_vintage",
                raise_on_violation=True,
                context="CustomContext",
            )

        assert "CustomContext" in str(exc_info.value)

    def test_nat_vintage_rejected(self):
        """NaT vintage metadata must not pass integrity checks."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]),
                "data_vintage": pd.to_datetime([pd.NaT]),
            }
        )

        with pytest.raises(VintageIntegrityError, match="Missing vintage metadata"):
            _validate_vintage_integrity(
                df, "observation_date", "data_vintage", raise_on_violation=True
            )

    def test_mixed_timezone_raises_configuration_error(self):
        """Mixed tz-aware/naive columns raise ConfigurationError before compare."""
        df = pd.DataFrame(
            {
                "observation_date": pd.to_datetime(["2025-01-15"]).tz_localize("UTC"),
                "data_vintage": pd.to_datetime(["2025-01-10"]),
            }
        )

        with pytest.raises(ConfigurationError, match="timezone-aware and timezone-naive"):
            _validate_vintage_integrity(
                df, "observation_date", "data_vintage", raise_on_violation=True
            )


class TestValidatePositiveInteger:
    """Test validate_positive_integer function."""

    def test_valid_positive_integer(self):
        """Test validation passes for valid positive integers."""
        # Should not raise
        validate_positive_integer(1, "test_param")
        validate_positive_integer(10, "test_param")
        validate_positive_integer(1000, "test_param")

    def test_zero_with_default_min(self):
        """Test that zero is invalid with default min_value=1."""
        with pytest.raises(ConfigurationError, match="must be an integer >= 1"):
            validate_positive_integer(0, "test_param")

    def test_negative_integer(self):
        """Test that negative integers are invalid."""
        with pytest.raises(ConfigurationError, match="must be an integer >= 1"):
            validate_positive_integer(-1, "test_param")
        with pytest.raises(ConfigurationError, match="must be an integer >= 1"):
            validate_positive_integer(-100, "test_param")

    def test_custom_min_value(self):
        """Test validation with custom min_value."""
        # Should not raise
        validate_positive_integer(5, "test_param", min_value=5)
        validate_positive_integer(10, "test_param", min_value=5)

        # Should raise
        with pytest.raises(ConfigurationError, match="must be an integer >= 5"):
            validate_positive_integer(4, "test_param", min_value=5)

    def test_zero_with_custom_min(self):
        """Test that zero is valid when min_value=0."""
        # Should not raise
        validate_positive_integer(0, "test_param", min_value=0)

    def test_float_type(self):
        """Test that float type is invalid even if value is whole number."""
        with pytest.raises(ConfigurationError):
            validate_positive_integer(5.0, "test_param")

    def test_string_type(self):
        """Test that string type is invalid."""
        with pytest.raises(ConfigurationError):
            validate_positive_integer("5", "test_param")

    def test_parameter_name_in_error(self):
        """Test that parameter name appears in error message."""
        with pytest.raises(ConfigurationError, match="window_size") as exc_info:
            validate_positive_integer(-1, "window_size")

        assert "window_size" in str(exc_info.value)


class TestParsePeriod:
    """Test parse_period function."""

    def test_iso_format_yyyy_mm(self):
        """Test parsing ISO format YYYY-MM."""
        year, month = parse_period("2025-03")
        assert year == 2025
        assert month == 3

    def test_iso_format_single_digit_month(self):
        """Test parsing ISO format with single-digit month."""
        year, month = parse_period("2025-3")
        assert year == 2025
        assert month == 3

    def test_iso_format_december(self):
        """Test parsing ISO format for December."""
        year, month = parse_period("2025-12")
        assert year == 2025
        assert month == 12

    def test_abbrev_format_mmm_yy(self):
        """Test parsing MMM-YY format."""
        year, month = parse_period("Mar-25")
        assert year == 2025
        assert month == 3

    def test_abbrev_format_mmm_yyyy(self):
        """Test parsing MMM-YYYY format."""
        year, month = parse_period("Mar-2025")
        assert year == 2025
        assert month == 3

    def test_abbrev_format_all_months(self):
        """Test parsing all month abbreviations."""
        expected = [
            ("Jan-25", 2025, 1),
            ("Feb-25", 2025, 2),
            ("Mar-25", 2025, 3),
            ("Apr-25", 2025, 4),
            ("May-25", 2025, 5),
            ("Jun-25", 2025, 6),
            ("Jul-25", 2025, 7),
            ("Aug-25", 2025, 8),
            ("Sep-25", 2025, 9),
            ("Oct-25", 2025, 10),
            ("Nov-25", 2025, 11),
            ("Dec-25", 2025, 12),
        ]

        for period_str, exp_year, exp_month in expected:
            year, month = parse_period(period_str)
            assert year == exp_year
            assert month == exp_month

    def test_abbrev_format_case_insensitive(self):
        """Test that month abbreviations are case-insensitive."""
        test_cases = ["MAR-25", "mar-25", "Mar-25", "mAr-25"]

        for period_str in test_cases:
            year, month = parse_period(period_str)
            assert year == 2025
            assert month == 3

    def test_compact_format_yyyymm(self):
        """Test parsing YYYYMM format."""
        year, month = parse_period("2025M03")
        assert year == 2025
        assert month == 3

    def test_compact_format_without_m(self):
        """Test parsing YYYYMM format without M separator."""
        year, month = parse_period("202503")
        assert year == 2025
        assert month == 3

    def test_invalid_format(self):
        """Test error with invalid format."""
        with pytest.raises(ValueError, match="Cannot parse period"):
            parse_period("invalid")

    def test_invalid_month_name(self):
        """Test error with invalid month abbreviation."""
        with pytest.raises(ValueError, match="Cannot parse period"):
            parse_period("Xyz-25")

    def test_whitespace_handling(self):
        """Test that leading/trailing whitespace is handled."""
        year, month = parse_period("  2025-03  ")
        assert year == 2025
        assert month == 3

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("2025Q1", (2025, 1)),
            ("2025-Q2", (2025, 4)),
            ("2025q3", (2025, 7)),
            ("2025Q4", (2025, 10)),
        ],
    )
    def test_quarterly_returns_first_month_of_quarter(self, text, expected):
        assert parse_period(text) == expected

    @pytest.mark.parametrize("text", ["2025Q0", "2025Q5", "2025Q", "Q1-2025"])
    def test_bad_quarter_is_rejected_and_message_lists_the_form(self, text):
        with pytest.raises(ValueError, match="YYYYQn"):
            parse_period(text)

    def test_cadence_and_ordinals(self):
        from py_signals.utils.horizon import (
            date_ordinal,
            period_cadence,
            period_ordinal,
        )

        assert period_cadence("2025Q1") == "Q" and period_cadence("2025-03") == "M"
        assert period_ordinal("2025Q2") == ("Q", 2025 * 4 + 2)
        assert period_ordinal("Mar-25") == ("M", 2025 * 12 + 3)
        # the quarter containing 2025-05-10 is Q2
        assert date_ordinal(2025, 5, "Q") == period_ordinal("2025Q2")[1]
        assert date_ordinal(2025, 5, "M") == period_ordinal("2025-05")[1]

    def test_relative_horizon_counts_quarters_for_quarterly_periods(self):
        assert _compute_relative_horizon("2025-02-14", "2025Q2") == 1
        assert _compute_relative_horizon("2025-02-14", "2025Q1") == 0
        assert _compute_relative_horizon("2025-11-14", "2025Q1") == -3
        assert _compute_relative_horizon("2025-01-15", "2025-03") == 2  # monthly unchanged


class TestPeriodToDate:
    """Test _period_to_date function."""

    def test_default_day(self):
        """Test conversion with default day=1."""
        result = _period_to_date("2025-03")
        assert result == pd.Timestamp("2025-03-01")

    def test_custom_day(self):
        """Test conversion with custom day."""
        result = _period_to_date("2025-03", day=15)
        assert result == pd.Timestamp("2025-03-15")

    def test_last_day_of_month(self):
        """Test conversion with last day of month."""
        result = _period_to_date("2025-02", day=28)
        assert result == pd.Timestamp("2025-02-28")

    def test_various_period_formats(self):
        """Test conversion from various period formats."""
        formats = ["2025-03", "Mar-25", "2025M03"]

        for period_str in formats:
            result = _period_to_date(period_str)
            assert result.year == 2025
            assert result.month == 3
            assert result.day == 1


class TestDateToPeriod:
    """Test date_to_period function."""

    def test_timestamp_input(self):
        """Test conversion from pandas Timestamp."""
        dt = pd.Timestamp("2025-03-15")
        result = date_to_period(dt)
        assert result == "2025-03"

    def test_string_input(self):
        """Test conversion from date string."""
        result = date_to_period("2025-03-15")
        assert result == "2025-03"

    def test_datetime_input(self):
        """Test conversion from datetime object."""
        dt = datetime(2025, 3, 15)
        result = date_to_period(dt)
        assert result == "2025-03"

    def test_single_digit_month(self):
        """Test that single-digit months are zero-padded."""
        result = date_to_period("2025-01-15")
        assert result == "2025-01"

    def test_december(self):
        """Test conversion for December."""
        result = date_to_period("2025-12-31")
        assert result == "2025-12"


class TestComputeRelativeHorizon:
    """Test _compute_relative_horizon function."""

    def test_positive_horizon_m_plus_1(self):
        """Test M+1 horizon (1 month ahead)."""
        horizon = _compute_relative_horizon("2025-01-15", "2025-02")
        assert horizon == 1

    def test_positive_horizon_m_plus_2(self):
        """Test M+2 horizon (2 months ahead)."""
        horizon = _compute_relative_horizon("2025-01-15", "2025-03")
        assert horizon == 2

    def test_positive_horizon_m_plus_6(self):
        """Test M+6 horizon (6 months ahead)."""
        horizon = _compute_relative_horizon("2025-01-15", "2025-07")
        assert horizon == 6

    def test_same_month_horizon(self):
        """Test horizon when observation is in same month as target."""
        horizon = _compute_relative_horizon("2025-01-15", "2025-01")
        assert horizon == 0

    def test_negative_horizon_past_month(self):
        """Test negative horizon (observation after target)."""
        horizon = _compute_relative_horizon("2025-03-15", "2025-01")
        assert horizon == -2

    def test_cross_year_boundary(self):
        """Test horizon calculation across year boundary."""
        horizon = _compute_relative_horizon("2024-12-15", "2025-03")
        assert horizon == 3

    def test_early_vs_late_in_month(self):
        """Test that day of month doesn't affect horizon calculation."""
        horizon1 = _compute_relative_horizon("2025-01-01", "2025-03")
        horizon2 = _compute_relative_horizon("2025-01-31", "2025-03")
        assert horizon1 == horizon2 == 2

    def test_timestamp_input(self):
        """Test with pandas Timestamp input."""
        horizon = _compute_relative_horizon(pd.Timestamp("2025-01-15"), "2025-03")
        assert horizon == 2

    def test_datetime_input(self):
        """Test with datetime input."""
        horizon = _compute_relative_horizon(datetime(2025, 1, 15), "2025-03")
        assert horizon == 2


class TestHorizonToLabel:
    """Test horizon_to_label function."""

    def test_zero_horizon(self):
        """Test label for zero horizon."""
        assert horizon_to_label(0) == "M+0"

    def test_positive_single_digit(self):
        """Test label for single-digit positive horizon."""
        assert horizon_to_label(1) == "M+1"
        assert horizon_to_label(5) == "M+5"
        assert horizon_to_label(9) == "M+9"

    def test_positive_double_digit(self):
        """Test label for double-digit positive horizon."""
        assert horizon_to_label(10) == "M+10"
        assert horizon_to_label(24) == "M+24"

    def test_negative_single_digit(self):
        """Test label for single-digit negative horizon."""
        assert horizon_to_label(-1) == "M-1"
        assert horizon_to_label(-5) == "M-5"
        assert horizon_to_label(-9) == "M-9"

    def test_negative_double_digit(self):
        """Test label for double-digit negative horizon."""
        assert horizon_to_label(-10) == "M-10"
        assert horizon_to_label(-24) == "M-24"


class TestAddMonths:
    """Test add_months function."""

    def test_add_positive_months(self):
        """Test adding positive months."""
        result = add_months("2025-01-15", 2)
        assert result == pd.Timestamp("2025-03-15")

    def test_add_negative_months(self):
        """Test adding negative months (subtraction)."""
        result = add_months("2025-03-15", -2)
        assert result == pd.Timestamp("2025-01-15")

    def test_add_zero_months(self):
        """Test adding zero months."""
        result = add_months("2025-01-15", 0)
        assert result == pd.Timestamp("2025-01-15")

    def test_cross_year_boundary_forward(self):
        """Test adding months across year boundary."""
        result = add_months("2024-11-15", 3)
        assert result == pd.Timestamp("2025-02-15")

    def test_cross_year_boundary_backward(self):
        """Test subtracting months across year boundary."""
        result = add_months("2025-02-15", -3)
        assert result == pd.Timestamp("2024-11-15")

    def test_end_of_month_handling(self):
        """Test month-end date handling."""
        # Jan 31 + 1 month should give Feb 28/29
        result = add_months("2025-01-31", 1)
        assert result.month == 2
        # Should be last day of February (non-leap year)
        assert result.day == 28

    def test_timestamp_input(self):
        """Test with pandas Timestamp input."""
        result = add_months(pd.Timestamp("2025-01-15"), 2)
        assert result == pd.Timestamp("2025-03-15")

    def test_datetime_input(self):
        """Test with datetime input."""
        result = add_months(datetime(2025, 1, 15), 2)
        assert result == pd.Timestamp("2025-03-15")
