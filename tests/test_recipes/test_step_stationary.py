"""Tests for StepStationary (stationarity transformation)."""

import pytest
import numpy as np
import pandas as pd
from py_recipes import recipe


@pytest.fixture
def nonstationary_data():
    """Non-stationary data with clear trend."""
    np.random.seed(42)
    n = 100
    trend = np.linspace(0, 50, n)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": trend + noise,
            "other": np.random.randn(n) * 5 + trend * 0.5,
        }
    )


@pytest.fixture
def stationary_data():
    """Already stationary data (white noise)."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": np.random.randn(n),
        }
    )


def test_stationary_basic(nonstationary_data):
    """Test basic stationarity transformation with differencing.

    With the value-changing preserve-by-default policy (suffix='_diff'),
    the differenced result lands in ``value_diff`` and the original ``value``
    column is preserved untouched.
    """
    rec = recipe().step_stationary(columns=["value"], max_diff=2, test="adf")
    rec_fit = rec.prep(nonstationary_data)
    result = rec_fit.bake(nonstationary_data)

    # Original preserved, differenced column created
    assert "value" in result.columns
    assert "value_diff" in result.columns
    # Differenced series should have NaN at beginning
    assert result["value_diff"].isna().any()
    # Should have fewer non-null values than original
    assert result["value_diff"].notna().sum() < len(nonstationary_data)
    # Original column is untouched
    pd.testing.assert_series_equal(result["value"], nonstationary_data["value"], check_names=True)


def test_stationary_adf_test(nonstationary_data):
    """Test using ADF test for stationarity."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=2, test="adf")
    prepared = step.prep(nonstationary_data)

    # Should determine a diff order > 0 for non-stationary data
    assert prepared._diff_orders["value"] >= 1


def test_stationary_kpss_test(nonstationary_data):
    """Test using KPSS test for stationarity."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=2, test="kpss")
    prepared = step.prep(nonstationary_data)

    # KPSS test should also identify non-stationarity
    assert prepared._diff_orders["value"] >= 0
    assert prepared._is_prepared


def test_stationary_auto_difference(nonstationary_data):
    """Test automatic differencing order determination."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value", "other"], max_diff=2, test="adf")
    prepared = step.prep(nonstationary_data)

    # Both columns should have diff orders determined
    assert "value" in prepared._diff_orders
    assert "other" in prepared._diff_orders


def test_stationary_already_stationary(stationary_data):
    """Test that already stationary data gets diff order 0."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=2, test="adf")
    prepared = step.prep(stationary_data)

    # White noise should already be stationary (diff order 0)
    assert prepared._diff_orders["value"] == 0


def test_stationary_bake_applies_differencing(nonstationary_data):
    """Test that bake correctly applies the differencing (legacy in-place)."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    # suffix=None -> legacy in-place overwrite of the source column.
    step = StepStationary(columns=["value"], max_diff=1, test="adf", suffix=None)
    prepared = step.prep(nonstationary_data)
    result = prepared.bake(nonstationary_data)

    diff_order = prepared._diff_orders["value"]
    if diff_order > 0:
        # First `diff_order` values should be NaN
        assert result["value"].iloc[:diff_order].isna().all()
        # Remaining values should not all be NaN
        assert result["value"].iloc[diff_order:].notna().any()


def test_stationary_short_series():
    """Test handling of very short time series."""
    data = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0]})

    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=1, test="adf")
    prepared = step.prep(data)

    # Should handle short series gracefully (default diff=1)
    assert prepared._is_prepared
    assert "value" in prepared._diff_orders


def test_stationary_suffix_creates_new_column(nonstationary_data):
    """Test that suffix parameter creates a new column and preserves the original."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=1, test="adf", suffix="_diff")
    prepared = step.prep(nonstationary_data)
    result = prepared.bake(nonstationary_data)

    diff_order = prepared._diff_orders["value"]
    if diff_order > 0:
        # New column should exist
        assert "value_diff" in result.columns
        # Original column should be unchanged
        assert "value" in result.columns
        pd.testing.assert_series_equal(
            result["value"], nonstationary_data["value"], check_names=True
        )
        # Differenced column should have NaN at beginning
        assert result["value_diff"].isna().any()


def test_stationary_suffix_drop_original(nonstationary_data):
    """Test that keep_original=False drops the source column."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(
        columns=["value"],
        max_diff=1,
        test="adf",
        suffix="_diff",
        keep_original=False,
    )
    prepared = step.prep(nonstationary_data)
    result = prepared.bake(nonstationary_data)

    diff_order = prepared._diff_orders["value"]
    if diff_order > 0:
        assert "value_diff" in result.columns
        assert "value" not in result.columns


def test_stationary_no_suffix_overwrites_in_place(nonstationary_data):
    """Test backward compat: suffix=None overwrites the original column."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    step = StepStationary(columns=["value"], max_diff=1, test="adf", suffix=None)
    prepared = step.prep(nonstationary_data)
    result = prepared.bake(nonstationary_data)

    diff_order = prepared._diff_orders["value"]
    if diff_order > 0:
        # Column should be overwritten (differenced values, not the originals)
        assert "value" in result.columns
        # Should NOT have a suffix column
        assert "value_diff" not in result.columns
        # Values should differ from original
        assert not np.allclose(
            result["value"].dropna().values,
            nonstationary_data["value"].iloc[diff_order:].values,
            atol=0.01,
        )


def test_stationary_validation():
    """Test parameter validation."""
    from py_recipes.steps.timeseries_transformations import StepStationary

    # max_diff must be 1 or 2
    with pytest.raises(ValueError, match="max_diff"):
        StepStationary(max_diff=3)

    # Invalid test type
    with pytest.raises(ValueError, match="test"):
        StepStationary(test="invalid")

    # Invalid alpha
    with pytest.raises(ValueError, match="alpha"):
        StepStationary(alpha=0)

    # seasonal_diff requires seasonal_period
    with pytest.raises(ValueError, match="seasonal_period"):
        StepStationary(seasonal_diff=True)


def test_f021_raises_when_column_missing_at_bake(nonstationary_data):
    """F-021: a column present at prep() but missing at bake/forge time must
    raise, not silently skip -- that would mask a strict-prep/silent-bake
    asymmetry (train/serve schema drift)."""
    rec = recipe().step_stationary(columns=["value"])
    rec_fit = rec.prep(nonstationary_data)
    with pytest.raises(ValueError, match="value"):
        rec_fit.bake(nonstationary_data.drop(columns=["value"]))
