"""
Unit tests for VintagedForecast class.

Tests cover initialization, validation, filtering, and export functionality.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import ConfigurationError, VintageIntegrityError


class TestVintagedForecastInitialization:
    """Test VintagedForecast initialization and validation."""

    def test_from_dataframe_valid(self):
        """Test creation from valid DataFrame."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16", "2025-01-17"],
                "data_vintage": ["2025-01-10", "2025-01-15", "2025-01-16"],
                "target_period": ["2025-03", "2025-03", "2025-04"],
                "value": [45.2, 45.5, 46.8],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)

        assert forecast.n_rows == 3
        assert isinstance(forecast._data["observation_date"].iloc[0], pd.Timestamp)
        assert isinstance(forecast._data["data_vintage"].iloc[0], pd.Timestamp)

    def test_from_dataframe_with_optional_columns(self):
        """Test creation with optional vintage columns."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
                "model_vintage": ["2025-01-01"],
                "forecast_timestamp": ["2025-01-15 08:00:00"],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)

        assert forecast.n_rows == 1
        assert "model_vintage" in forecast._data.columns
        assert "forecast_timestamp" in forecast._data.columns
        assert isinstance(forecast._data["model_vintage"].iloc[0], pd.Timestamp)
        assert isinstance(forecast._data["forecast_timestamp"].iloc[0], pd.Timestamp)

    def test_from_dataframe_missing_required_column(self):
        """Test error when required columns are missing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "value": [45.2],
                # Missing target_period
            }
        )

        with pytest.raises(ConfigurationError, match="missing required columns"):
            VintagedForecast.from_dataframe(df)

    def test_from_dataframe_invalid_date_column(self):
        """Test error when date column cannot be parsed."""
        df = pd.DataFrame(
            {
                "observation_date": ["invalid-date", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )

        with pytest.raises(ConfigurationError, match="cannot be converted to datetime"):
            VintagedForecast.from_dataframe(df)

    def test_from_dataframe_invalid_value_column(self):
        """Test error when value column is not numeric."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": ["not-a-number", "45.5"],
            }
        )

        with pytest.raises(ConfigurationError, match="cannot be converted to numeric"):
            VintagedForecast.from_dataframe(df)

    def test_from_dataframe_vintage_violation(self):
        """Test error when vintage discipline is violated."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-20", "2025-01-15"],  # First row violates
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )

        with pytest.raises(VintageIntegrityError, match="Look-ahead bias detected"):
            VintagedForecast.from_dataframe(df)

    def test_from_dataframe_skip_validation(self):
        """Test creation with validation disabled."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-20"],  # Violation
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )

        # Should not raise when validate=False
        forecast = VintagedForecast.from_dataframe(df, validate=False)
        assert forecast.n_rows == 1

    def test_nat_data_vintage_rejected_at_construction(self):
        """NaT data_vintage must fail vintage integrity at construction."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": [pd.NaT],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )

        with pytest.raises(VintageIntegrityError, match="Missing vintage metadata"):
            VintagedForecast.from_dataframe(df)

    def test_values_array_mutation_does_not_affect_internal_state(self):
        """Property accessors must not expose writable views into _data."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)
        original = float(forecast.values.iloc[0])
        forecast.values.array[0] = original - 999.0
        assert float(forecast.values.iloc[0]) == original
        assert float(forecast.to_dataframe().iloc[0]["value"]) == original


class TestVintagedForecastFromCSV:
    """Test CSV loading functionality."""

    def test_from_csv_valid(self):
        """Test loading from valid CSV file."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False)
            temp_path = f.name

        try:
            forecast = VintagedForecast.from_csv(temp_path)
            assert forecast.n_rows == 2
        finally:
            Path(temp_path).unlink()

    def test_from_csv_with_kwargs(self):
        """Test loading CSV with additional pandas kwargs."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False, sep=";")
            temp_path = f.name

        try:
            forecast = VintagedForecast.from_csv(temp_path, sep=";")
            assert forecast.n_rows == 2
        finally:
            Path(temp_path).unlink()

    def test_from_csv_file_not_found(self):
        """Test error when CSV file does not exist."""
        with pytest.raises(ConfigurationError, match="Failed to read CSV file"):
            VintagedForecast.from_csv("/nonexistent/path/data.csv")


class TestVintagedForecastProperties:
    """Test VintagedForecast properties."""

    @pytest.fixture
    def forecast(self):
        """Create a sample forecast for testing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16", "2025-01-17"],
                "data_vintage": ["2025-01-10", "2025-01-15", "2025-01-16"],
                "target_period": ["2025-03", "2025-03", "2025-04"],
                "value": [45.2, 45.5, 46.8],
            }
        )
        return VintagedForecast.from_dataframe(df)

    def test_observation_dates_property(self, forecast):
        """Test observation_dates property."""
        dates = forecast.observation_dates
        assert isinstance(dates, pd.Series)
        assert len(dates) == 3
        assert dates.iloc[0] == pd.Timestamp("2025-01-15")

    def test_target_periods_property(self, forecast):
        """Test target_periods property."""
        periods = forecast.target_periods
        assert isinstance(periods, pd.Series)
        assert len(periods) == 3
        assert periods.iloc[0] == "2025-03"

    def test_values_property(self, forecast):
        """Test values property."""
        values = forecast.values
        assert isinstance(values, pd.Series)
        assert len(values) == 3
        assert values.iloc[0] == 45.2

    def test_n_rows_property(self, forecast):
        """Test n_rows property."""
        assert forecast.n_rows == 3

    def test_date_range_property(self, forecast):
        """Test date_range property."""
        min_date, max_date = forecast.date_range
        assert min_date == pd.Timestamp("2025-01-15")
        assert max_date == pd.Timestamp("2025-01-17")


class TestVintagedForecastFiltering:
    """Test filtering methods."""

    @pytest.fixture
    def forecast(self):
        """Create a sample forecast for testing."""
        df = pd.DataFrame(
            {
                "observation_date": [
                    "2025-01-15",
                    "2025-01-16",
                    "2025-01-17",
                    "2025-01-18",
                ],
                "data_vintage": [
                    "2025-01-10",
                    "2025-01-15",
                    "2025-01-16",
                    "2025-01-17",
                ],
                "target_period": ["2025-03", "2025-03", "2025-04", "2025-04"],
                "value": [45.2, 45.5, 46.8, 47.1],
            }
        )
        return VintagedForecast.from_dataframe(df)

    def test_as_of_filter(self, forecast):
        """Test as_of point-in-time filtering."""
        filtered = forecast.as_of("2025-01-16")

        assert filtered.n_rows == 2
        assert filtered.observation_dates.max() == pd.Timestamp("2025-01-16")

    def test_as_of_filter_returns_new_instance(self, forecast):
        """Test that as_of returns a new instance."""
        filtered = forecast.as_of("2025-01-16")

        assert isinstance(filtered, VintagedForecast)
        assert filtered is not forecast
        assert forecast.n_rows == 4  # Original unchanged

    def test_as_of_filter_all_dates(self, forecast):
        """Test as_of with date that includes all rows."""
        filtered = forecast.as_of("2025-12-31")

        assert filtered.n_rows == forecast.n_rows

    def test_as_of_filter_no_dates(self, forecast):
        """Test as_of with date before all rows."""
        filtered = forecast.as_of("2024-12-31")

        assert filtered.n_rows == 0

    def test_as_of_invalid_date(self, forecast):
        """Test as_of with invalid date string."""
        with pytest.raises(ConfigurationError, match="Cannot parse date"):
            forecast.as_of("invalid-date")

    def test_at_target_filter(self, forecast):
        """Test at_target period filtering."""
        filtered = forecast.at_target("2025-03")

        assert filtered.n_rows == 2
        assert all(filtered.target_periods == "2025-03")

    def test_at_target_filter_returns_new_instance(self, forecast):
        """Test that at_target returns a new instance."""
        filtered = forecast.at_target("2025-03")

        assert isinstance(filtered, VintagedForecast)
        assert filtered is not forecast
        assert forecast.n_rows == 4  # Original unchanged

    def test_at_target_no_matches(self, forecast):
        """Test at_target with period that has no matches."""
        filtered = forecast.at_target("2025-12")

        assert filtered.n_rows == 0

    def test_chained_filters(self, forecast):
        """Test chaining as_of and at_target filters."""
        filtered = forecast.as_of("2025-01-17").at_target("2025-03")

        assert filtered.n_rows == 2
        assert all(filtered.target_periods == "2025-03")
        assert filtered.observation_dates.max() == pd.Timestamp("2025-01-16")


class TestVintagedForecastExport:
    """Test export functionality."""

    @pytest.fixture
    def forecast(self):
        """Create a sample forecast for testing."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )
        return VintagedForecast.from_dataframe(df)

    def test_to_dataframe(self, forecast):
        """Test export to DataFrame."""
        df = forecast.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert all(col in df.columns for col in VintagedForecast.REQUIRED_COLUMNS)

    def test_to_dataframe_returns_copy(self, forecast):
        """Test that to_dataframe returns a copy."""
        df = forecast.to_dataframe()

        # Modify the exported DataFrame
        df.loc[0, "value"] = 999.99

        # Original should be unchanged
        assert forecast.values.iloc[0] == 45.2


class TestVintagedForecastSummary:
    """Test summary functionality."""

    def test_summary_basic(self):
        """Test summary with basic data."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16", "2025-01-17"],
                "data_vintage": ["2025-01-10", "2025-01-15", "2025-01-16"],
                "target_period": ["2025-03", "2025-03", "2025-04"],
                "value": [45.2, 45.5, 46.8],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)
        summary = forecast.summary()

        assert "VintagedForecast Summary" in summary
        assert "Rows: 3" in summary
        assert "2025-01-15" in summary
        assert "2025-01-17" in summary
        assert "Vintage Integrity: PASS" in summary

    def test_summary_with_optional_columns(self):
        """Test summary with optional vintage columns."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
                "model_vintage": ["2025-01-01"],
                "forecast_timestamp": ["2025-01-15 08:00:00"],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)
        summary = forecast.summary()

        assert "Model Vintages:" in summary
        assert "Forecast Timestamps:" in summary

    def test_summary_with_violations(self):
        """Test summary when validation is skipped and violations exist."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-20"],  # Violation
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        forecast = VintagedForecast.from_dataframe(df, validate=False)
        summary = forecast.summary()

        assert "Vintage Integrity: FAIL" in summary
        assert "Violations:" in summary


class TestVintagedForecastDunderMethods:
    """Test special methods (__repr__, __len__, __eq__)."""

    def test_repr(self):
        """Test string representation."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)
        repr_str = repr(forecast)

        assert "VintagedForecast" in repr_str
        assert "n_rows=2" in repr_str
        assert "2025-01-15" in repr_str
        assert "2025-01-16" in repr_str

    def test_len(self):
        """Test __len__ method."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)

        assert len(forecast) == 2

    def test_equality(self):
        """Test __eq__ method."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )
        forecast1 = VintagedForecast.from_dataframe(df)
        forecast2 = VintagedForecast.from_dataframe(df)

        assert forecast1 == forecast2

    def test_inequality_different_data(self):
        """Test inequality with different data."""
        df1 = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        df2 = pd.DataFrame(
            {
                "observation_date": ["2025-01-16"],
                "data_vintage": ["2025-01-15"],
                "target_period": ["2025-03"],
                "value": [45.5],
            }
        )
        forecast1 = VintagedForecast.from_dataframe(df1)
        forecast2 = VintagedForecast.from_dataframe(df2)

        assert forecast1 != forecast2

    def test_inequality_different_type(self):
        """Test inequality with different object type."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)

        assert forecast != "not a forecast"
        assert forecast != 42
        assert forecast != None  # noqa: E711 — exercises __ne__ against None


class TestVintagedForecastImmutability:
    """Test that transformations return new instances."""

    def test_as_of_immutability(self):
        """Test that as_of does not modify original."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16", "2025-01-17"],
                "data_vintage": ["2025-01-10", "2025-01-15", "2025-01-16"],
                "target_period": ["2025-03", "2025-03", "2025-04"],
                "value": [45.2, 45.5, 46.8],
            }
        )
        original = VintagedForecast.from_dataframe(df)
        filtered = original.as_of("2025-01-16")

        assert original.n_rows == 3
        assert filtered.n_rows == 2

    def test_at_target_immutability(self):
        """Test that at_target does not modify original."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-16", "2025-01-17"],
                "data_vintage": ["2025-01-10", "2025-01-15", "2025-01-16"],
                "target_period": ["2025-03", "2025-03", "2025-04"],
                "value": [45.2, 45.5, 46.8],
            }
        )
        original = VintagedForecast.from_dataframe(df)
        filtered = original.at_target("2025-03")

        assert original.n_rows == 3
        assert filtered.n_rows == 2

    def test_to_dataframe_immutability(self):
        """Test that modifying exported DataFrame does not affect original."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        forecast = VintagedForecast.from_dataframe(df)
        exported = forecast.to_dataframe()

        # Modify exported DataFrame
        exported.loc[0, "value"] = 999.99

        # Original should be unchanged
        assert forecast.values.iloc[0] == 45.2


class TestVintagedForecastEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_dataframe(self):
        """Test creation from empty DataFrame with correct schema."""
        df = pd.DataFrame(columns=["observation_date", "data_vintage", "target_period", "value"])

        forecast = VintagedForecast.from_dataframe(df)
        assert forecast.n_rows == 0

    def test_single_row(self):
        """Test creation from single-row DataFrame."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )

        forecast = VintagedForecast.from_dataframe(df)
        assert forecast.n_rows == 1
        assert forecast.values.iloc[0] == 45.2

    def test_same_observation_and_vintage_date(self):
        """Test when observation_date equals data_vintage."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-15"],  # Same as observation_date
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )

        # Should not raise - vintage <= observation_date is valid
        forecast = VintagedForecast.from_dataframe(df)
        assert forecast.n_rows == 1

    def test_numeric_value_conversion(self):
        """Test automatic conversion of numeric strings to float."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": ["45.2"],  # String that can be converted
            }
        )

        forecast = VintagedForecast.from_dataframe(df)
        assert forecast.values.iloc[0] == 45.2
        assert pd.api.types.is_numeric_dtype(forecast._data["value"])

    def test_mixed_date_formats(self):
        """Test handling of mixed date formats."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "01/16/2025"],
                "data_vintage": ["2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-03"],
                "value": [45.2, 45.5],
            }
        )

        forecast = VintagedForecast.from_dataframe(df)
        assert forecast.n_rows == 2
        assert all(isinstance(d, pd.Timestamp) for d in forecast.observation_dates)
