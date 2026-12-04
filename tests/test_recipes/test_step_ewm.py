"""Tests for StepEwm (exponentially weighted moving features)."""

import pytest
import numpy as np
import pandas as pd
from py_recipes import recipe
from py_recipes.steps.timeseries_extended import StepEwm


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


def test_ewm_basic(ts_data):
    """Test basic EWM mean computation."""
    rec = recipe().step_ewm(columns=["value"], span=10, statistics=["mean"])
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    assert "ewm_value_mean_10" in result.columns
    # With exclude_current=True (default), first value should be NaN (shifted)
    assert pd.isna(result["ewm_value_mean_10"].iloc[0])


def test_ewm_span_parameter(ts_data):
    """Test different span values produce different results."""
    rec5 = recipe().step_ewm(columns=["value"], span=5, statistics=["mean"])
    rec20 = recipe().step_ewm(columns=["value"], span=20, statistics=["mean"])

    result5 = rec5.prep(ts_data).bake(ts_data)
    result20 = rec20.prep(ts_data).bake(ts_data)

    # Column names should reflect the span
    assert "ewm_value_mean_5" in result5.columns
    assert "ewm_value_mean_20" in result20.columns

    # Different spans should give different values (skip NaN rows)
    vals5 = result5["ewm_value_mean_5"].dropna().values
    vals20 = result20["ewm_value_mean_20"].dropna().values
    min_len = min(len(vals5), len(vals20))
    assert not np.allclose(vals5[:min_len], vals20[:min_len])


def test_ewm_alpha_parameter():
    """Test that span affects weighting (smaller span = more reactive)."""
    data = pd.DataFrame({"value": [10.0] * 20 + [100.0] * 5})

    # Use StepEwm directly to access exclude_current
    step_fast = StepEwm(columns=["value"], span=3, statistics=["mean"], exclude_current=False)
    step_slow = StepEwm(columns=["value"], span=20, statistics=["mean"], exclude_current=False)

    prepared_fast = step_fast.prep(data)
    prepared_slow = step_slow.prep(data)

    result_fast = prepared_fast.bake(data)
    result_slow = prepared_slow.bake(data)

    # After the jump, faster EWM should be closer to 100
    last_fast = result_fast["ewm_value_mean_3"].iloc[-1]
    last_slow = result_slow["ewm_value_mean_20"].iloc[-1]
    assert last_fast > last_slow  # Faster reacts more to the jump


def test_ewm_multiple_columns(ts_data):
    """Test EWM on multiple columns."""
    rec = recipe().step_ewm(columns=["value", "price"], span=10, statistics=["mean"])
    rec_fit = rec.prep(ts_data)
    result = rec_fit.bake(ts_data)

    assert "ewm_value_mean_10" in result.columns
    assert "ewm_price_mean_10" in result.columns


def test_ewm_exclude_current(ts_data):
    """Test exclude_current=True prevents data leakage (default)."""
    step = StepEwm(columns=["value"], span=10, statistics=["mean"], exclude_current=True)
    prepared = step.prep(ts_data)
    result = prepared.bake(ts_data)

    # First value should be NaN (shifted by 1)
    assert pd.isna(result["ewm_value_mean_10"].iloc[0])
    # Second value should equal the EWM of just the first observation
    assert result["ewm_value_mean_10"].iloc[1] == pytest.approx(1.0)


def test_ewm_include_current(ts_data):
    """Test exclude_current=False includes current observation."""
    step = StepEwm(columns=["value"], span=10, statistics=["mean"], exclude_current=False)
    prepared = step.prep(ts_data)
    result = prepared.bake(ts_data)

    # First value should NOT be NaN
    assert not pd.isna(result["ewm_value_mean_10"].iloc[0])
    # First value is EWM of [1] = 1.0
    assert result["ewm_value_mean_10"].iloc[0] == pytest.approx(1.0)


def test_ewm_bake_on_new_data(ts_data):
    """Test that bake works on new data."""
    train = ts_data.iloc[:30]
    test = ts_data.iloc[30:]

    rec = recipe().step_ewm(columns=["value"], span=10, statistics=["mean"])
    rec_fit = rec.prep(train)

    result = rec_fit.bake(test)
    assert "ewm_value_mean_10" in result.columns
    assert len(result) == len(test)


def test_ewm_with_nan():
    """Test EWM with NaN values in data."""
    data = pd.DataFrame({"value": [1.0, np.nan, 3.0, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0]})

    step = StepEwm(columns=["value"], span=5, statistics=["mean"], exclude_current=False)
    prepared = step.prep(data)
    result = prepared.bake(data)

    assert "ewm_value_mean_5" in result.columns
    # Should handle NaN gracefully (EWM ignores NaN by default)
    assert len(result) == 10


def test_ewm_multiple_statistics(ts_data):
    """Test multiple EWM statistics."""
    step = StepEwm(
        columns=["value"], span=10, statistics=["mean", "std", "var"], exclude_current=False
    )
    prepared = step.prep(ts_data)
    result = prepared.bake(ts_data)

    assert "ewm_value_mean_10" in result.columns
    assert "ewm_value_std_10" in result.columns
    assert "ewm_value_var_10" in result.columns


def test_f021_raises_when_column_missing_at_bake(ts_data):
    """F-021: a column present at prep() but missing at bake/forge time must
    raise, not silently skip -- that would mask a strict-prep/silent-bake
    asymmetry (train/serve schema drift)."""
    step = StepEwm(columns=["value"], span=10, statistics=["mean"])
    prepared = step.prep(ts_data)
    with pytest.raises(ValueError, match="value"):
        prepared.bake(ts_data.drop(columns=["value"]))
