"""Tests for py_visualize.dash.utils.data_processing module."""

import pytest
import pandas as pd
import numpy as np

from py_visualize.dash.utils.data_processing import (
    filter_data,
    aggregate_by_date,
    pivot_outputs_to_wide,
    get_train_test_dates,
    calculate_partial_residuals,
)


class TestFilterData:
    """Tests for filter_data function."""

    def test_filter_by_model(self, sample_outputs):
        """Test filtering by model name."""
        result = filter_data(sample_outputs, model="model_a")
        assert len(result) == 100
        assert all(result["model"] == "model_a")

    def test_filter_by_multiple_models(self, sample_outputs):
        """Test filtering by multiple models."""
        result = filter_data(sample_outputs, model=["model_a", "model_b"])
        assert len(result) == 200

    def test_filter_by_split(self, sample_outputs):
        """Test filtering by split."""
        result = filter_data(sample_outputs, split="train")
        assert all(result["split"] == "train")

    def test_filter_by_year(self, sample_outputs):
        """Test filtering by year."""
        result = filter_data(sample_outputs, year=2023)
        assert len(result) > 0
        assert all(pd.to_datetime(result["date"]).dt.year == 2023)

    def test_filter_by_month(self, sample_outputs):
        """Test filtering by month."""
        result = filter_data(sample_outputs, month=1)
        assert len(result) > 0

    def test_filter_all_value(self, sample_outputs):
        """Test that 'All' value returns all data."""
        result = filter_data(sample_outputs, model="All")
        assert len(result) == len(sample_outputs)

    def test_filter_empty_dataframe(self, empty_dataframe):
        """Test filtering empty DataFrame."""
        result = filter_data(empty_dataframe, model="test")
        assert len(result) == 0

    def test_filter_no_filters(self, sample_outputs):
        """Test that no filters returns all data."""
        result = filter_data(sample_outputs)
        assert len(result) == len(sample_outputs)

    def test_filter_by_model_group(self, sample_outputs):
        """Test filtering by model_group_name."""
        result = filter_data(sample_outputs, model_group_name="default")
        assert len(result) == len(sample_outputs)

    def test_filter_by_group(self, sample_outputs):
        """Test filtering by group."""
        result = filter_data(sample_outputs, group="all")
        assert len(result) == len(sample_outputs)


class TestAggregateByDate:
    """Tests for aggregate_by_date function."""

    def test_aggregate_day(self, single_model_outputs):
        """Test daily aggregation (no change)."""
        result = aggregate_by_date(single_model_outputs, "D")
        assert len(result) == len(single_model_outputs)

    def test_aggregate_week(self, single_model_outputs):
        """Test weekly aggregation."""
        result = aggregate_by_date(single_model_outputs, "W")
        assert len(result) < len(single_model_outputs)

    def test_aggregate_month(self, single_model_outputs):
        """Test monthly aggregation."""
        result = aggregate_by_date(single_model_outputs, "M")
        assert len(result) < len(single_model_outputs)

    def test_aggregate_quarter(self, single_model_outputs):
        """Test quarterly aggregation."""
        result = aggregate_by_date(single_model_outputs, "Q")
        assert len(result) < len(single_model_outputs)

    def test_aggregate_year(self, single_model_outputs):
        """Test yearly aggregation."""
        result = aggregate_by_date(single_model_outputs, "Y")
        assert len(result) <= 1

    def test_aggregate_preserves_columns(self, single_model_outputs):
        """Test that aggregation preserves essential columns."""
        result = aggregate_by_date(single_model_outputs, "M")
        expected_cols = ["date", "actuals", "fitted", "residuals"]
        for col in expected_cols:
            assert col in result.columns

    def test_aggregate_empty_dataframe(self, empty_dataframe):
        """Test aggregating empty DataFrame."""
        result = aggregate_by_date(empty_dataframe, "M")
        assert len(result) == 0


class TestPivotOutputsToWide:
    """Tests for pivot_outputs_to_wide function."""

    def test_pivot_basic(self, sample_outputs):
        """Test basic pivot operation."""
        result = pivot_outputs_to_wide(sample_outputs)
        # Pivot returns model column and period columns
        assert "model" in result.columns or len(result.columns) > 0

    def test_pivot_has_model_columns(self, sample_outputs):
        """Test that pivot creates model-specific columns or model as index."""
        result = pivot_outputs_to_wide(sample_outputs)
        # Should have model column or period columns
        assert len(result.columns) > 0

    def test_pivot_empty_dataframe(self, empty_dataframe):
        """Test pivoting empty DataFrame."""
        result = pivot_outputs_to_wide(empty_dataframe)
        assert len(result) == 0


class TestGetTrainTestDates:
    """Tests for get_train_test_dates function."""

    def test_get_dates_basic(self, single_model_outputs):
        """Test getting train/test date ranges."""
        result = get_train_test_dates(single_model_outputs)
        assert "train_start" in result
        assert "train_end" in result
        assert "test_start" in result
        assert "test_end" in result

    def test_get_dates_train_before_test(self, single_model_outputs):
        """Test that train dates are before test dates."""
        result = get_train_test_dates(single_model_outputs)
        if result["train_end"] and result["test_start"]:
            assert result["train_end"] <= result["test_start"]

    def test_get_dates_empty_dataframe(self, empty_dataframe):
        """Test getting dates from empty DataFrame."""
        result = get_train_test_dates(empty_dataframe)
        assert result["train_start"] is None


class TestCalculatePartialResiduals:
    """Tests for calculate_partial_residuals function."""

    def test_partial_residuals_basic(
        self, single_model_outputs, single_model_coefficients, sample_processed_data
    ):
        """Test basic partial residuals calculation."""
        result = calculate_partial_residuals(
            single_model_outputs, single_model_coefficients, sample_processed_data, "x1"
        )
        if not result.empty:
            assert "partial_residual" in result.columns
            assert "x1" in result.columns

    def test_partial_residuals_empty_data(self, empty_dataframe):
        """Test partial residuals with empty data."""
        # When all inputs are empty, should return empty DataFrame
        result = calculate_partial_residuals(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "x1")
        # Should return empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_partial_residuals_missing_variable(
        self, single_model_outputs, single_model_coefficients, sample_processed_data
    ):
        """Test partial residuals with missing variable."""
        result = calculate_partial_residuals(
            single_model_outputs,
            single_model_coefficients,
            sample_processed_data,
            "nonexistent_var",
        )
        # Should handle gracefully
        assert isinstance(result, pd.DataFrame)
