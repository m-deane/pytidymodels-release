"""Tests for StepExpanding (expanding window features)."""

import pytest
import numpy as np
import pandas as pd
from py_recipes import recipe


@pytest.fixture
def ts_data():
    """Simple time series data for testing."""
    np.random.seed(42)
    n = 50
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": np.arange(1, n + 1, dtype=float),
            "price": np.random.randn(n).cumsum() + 100,
        }
    )


def test_expanding_basic(ts_data):
    """Test basic expanding window mean."""
    rec = recipe().step_expanding(columns=["value"], statistics=["mean"])
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    assert "expanding_value_mean" in result.columns
    # With exclude_current=True (default), first value should be NaN (shifted)
    assert pd.isna(result["expanding_value_mean"].iloc[0])
    # Second value should be the first value (expanding mean of [1] shifted by 1)
    assert result["expanding_value_mean"].iloc[1] == 1.0


def test_expanding_multiple_columns(ts_data):
    """Test expanding on multiple columns."""
    rec = recipe().step_expanding(columns=["value", "price"], statistics=["mean"])
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    assert "expanding_value_mean" in result.columns
    assert "expanding_price_mean" in result.columns


def test_expanding_exclude_current(ts_data):
    """Test that exclude_current=True prevents data leakage (default)."""
    rec = recipe().step_expanding(columns=["value"], statistics=["mean"], exclude_current=True)
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    # First row should be NaN due to shift
    assert pd.isna(result["expanding_value_mean"].iloc[0])
    # Row at index 2: expanding mean of [1,2] = 1.5 (shifted from index 2 to see at index 2)
    # After shift: value at index 2 is the expanding mean at index 1 = mean(1) = 1.0
    # Wait - shift(1) means index i gets the value from index i-1
    # So index 2 gets the expanding mean computed at index 1 = mean([1, 2]) = 1.5
    assert result["expanding_value_mean"].iloc[2] == pytest.approx(1.5)


def test_expanding_include_current(ts_data):
    """Test that exclude_current=False includes current observation."""
    rec = recipe().step_expanding(columns=["value"], statistics=["mean"], exclude_current=False)
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    # First value should NOT be NaN (no shift)
    assert not pd.isna(result["expanding_value_mean"].iloc[0])
    # First value is mean([1]) = 1.0
    assert result["expanding_value_mean"].iloc[0] == 1.0
    # Second value is mean([1, 2]) = 1.5
    assert result["expanding_value_mean"].iloc[1] == 1.5


def test_expanding_bake_on_new_data(ts_data):
    """Test that bake works on new data."""
    train = ts_data.iloc[:30]
    test = ts_data.iloc[30:]

    rec = recipe().step_expanding(columns=["value"], statistics=["mean"])
    rec_fit = rec.prep(train)

    # Bake on test data (new data)
    result = rec_fit.bake(test)
    assert "expanding_value_mean" in result.columns
    assert len(result) == len(test)


def test_expanding_with_nan():
    """Test expanding with NaN values in data."""
    data = pd.DataFrame({"value": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})

    rec = recipe().step_expanding(columns=["value"], statistics=["mean"])
    rec_fit = rec.prep(data)
    result = rec_fit.bake(data)

    assert "expanding_value_mean" in result.columns
    # Should handle NaN gracefully
    assert len(result) == 10


def test_expanding_min_periods():
    """Test min_periods parameter."""
    data = pd.DataFrame({"value": np.arange(1, 21, dtype=float)})

    rec = recipe().step_expanding(
        columns=["value"], statistics=["std"], min_periods=3, exclude_current=False
    )
    rec_fit = rec.prep(data)
    result = rec_fit.bake(data)

    # With min_periods=3, first 2 values should be NaN (not enough data for std)
    assert pd.isna(result["expanding_value_std"].iloc[0])
    assert pd.isna(result["expanding_value_std"].iloc[1])
    # Third value should have std of [1, 2, 3]
    assert not pd.isna(result["expanding_value_std"].iloc[2])


def test_expanding_multiple_statistics(ts_data):
    """Test multiple statistics (mean, std, min, max, sum)."""
    rec = recipe().step_expanding(
        columns=["value"], statistics=["mean", "std", "min", "max", "sum"], exclude_current=False
    )
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    assert "expanding_value_mean" in result.columns
    assert "expanding_value_std" in result.columns
    assert "expanding_value_min" in result.columns
    assert "expanding_value_max" in result.columns
    assert "expanding_value_sum" in result.columns

    # Check values at index 4 (5th element): expanding over [1,2,3,4,5]
    idx = 4
    assert result["expanding_value_mean"].iloc[idx] == pytest.approx(3.0)
    assert result["expanding_value_min"].iloc[idx] == 1.0
    assert result["expanding_value_max"].iloc[idx] == 5.0
    assert result["expanding_value_sum"].iloc[idx] == 15.0


def test_expanding_unsupported_statistic_raises_at_prep(ts_data):
    """F-020: an unknown/typo'd statistic must fail loudly at prep(), not
    silently compute the mean under the requested (wrong) column name."""
    from py_recipes.steps.timeseries_extended import StepExpanding

    with pytest.raises(ValueError, match="Unsupported expanding stat"):
        StepExpanding(columns=["value"], statistics=["median"]).prep(ts_data)


def test_expanding_unsupported_statistic_raises_via_recipe_method(ts_data):
    with pytest.raises(ValueError, match="Unsupported expanding stat"):
        recipe().step_expanding(columns=["value"], statistics=["median"]).prep(ts_data)


def test_f021_raises_when_column_missing_at_bake(ts_data):
    """F-021: a column present at prep() but missing at bake/forge time must
    raise, not silently skip -- that would mask a strict-prep/silent-bake
    asymmetry (train/serve schema drift)."""
    from py_recipes.steps.timeseries_extended import StepExpanding

    step = StepExpanding(columns=["value"], statistics=["mean"])
    prepared = step.prep(ts_data)
    with pytest.raises(ValueError, match="value"):
        prepared.bake(ts_data.drop(columns=["value"]))
