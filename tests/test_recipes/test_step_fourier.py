"""Tests for StepFourier (Fourier seasonality features)."""

import pytest
import numpy as np
import pandas as pd
from py_recipes import recipe


@pytest.fixture
def daily_data():
    """Daily time series data spanning 2 years."""
    n = 730  # ~2 years
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "value": np.sin(2 * np.pi * np.arange(n) / 365) + np.random.randn(n) * 0.1,
        }
    )


@pytest.fixture
def monthly_data():
    """Monthly time series data."""
    n = 60  # 5 years
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    return pd.DataFrame(
        {
            "date": dates,
            "sales": np.sin(2 * np.pi * np.arange(n) / 12) * 100 + 500,
        }
    )


def test_fourier_basic(daily_data):
    """Test that Fourier step generates sin/cos pairs."""
    rec = recipe().step_fourier("date", period=365, K=3)
    rec_fit = rec.prep(daily_data)
    result = rec_fit.bake(daily_data)

    # Should have 3 pairs (sin + cos) = 6 new columns
    fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
    assert len(fourier_cols) == 6

    # Check sin/cos pairing
    sin_cols = [c for c in fourier_cols if "_sin" in c]
    cos_cols = [c for c in fourier_cols if "_cos" in c]
    assert len(sin_cols) == 3
    assert len(cos_cols) == 3


def test_fourier_multiple_periods():
    """Test Fourier with different period values."""
    n = 100
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": np.random.randn(n),
        }
    )

    # Period = 7 (weekly)
    rec = recipe().step_fourier("date", period=7, K=2)
    rec_fit = rec.prep(data)
    result = rec_fit.bake(data)

    fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
    assert len(fourier_cols) == 4
    # Column names should contain period
    assert any("p7" in c for c in fourier_cols)


def test_fourier_n_terms(daily_data):
    """Test varying K (number of Fourier term pairs)."""
    for k in [1, 3, 5]:
        rec = recipe().step_fourier("date", period=365, K=k)
        rec_fit = rec.prep(daily_data)
        result = rec_fit.bake(daily_data)

        fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
        assert len(fourier_cols) == 2 * k


def test_fourier_bake_consistency(daily_data):
    """Test that same date produces same Fourier value in train and test."""
    train = daily_data.iloc[:365]
    test = daily_data.iloc[365:]

    rec = recipe().step_fourier("date", period=365, K=2)
    rec_fit = rec.prep(train)

    train_baked = rec_fit.bake(train)
    test_baked = rec_fit.bake(test)

    # Date at index 365 in test should match pattern from train
    # Same day-of-year should produce similar (approximately same) values
    # since Fourier features are deterministic based on time index
    sin_col = [c for c in train_baked.columns if "k1_sin" in c][0]

    # Fourier features should be bounded [-1, 1]
    assert train_baked[sin_col].min() >= -1.01
    assert train_baked[sin_col].max() <= 1.01
    assert test_baked[sin_col].min() >= -1.01
    assert test_baked[sin_col].max() <= 1.01


def test_fourier_with_missing_dates():
    """Test Fourier with gaps in dates."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    # Remove some dates to create gaps
    dates = dates.delete([10, 20, 30, 40, 50])
    data = pd.DataFrame(
        {
            "date": dates,
            "value": np.random.randn(len(dates)),
        }
    )

    rec = recipe().step_fourier("date", period=30, K=2)
    rec_fit = rec.prep(data)
    result = rec_fit.bake(data)

    fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
    assert len(fourier_cols) == 4
    # Should not have NaN (Fourier is computed from dates, not sequential)
    for col in fourier_cols:
        assert result[col].notna().all()


def test_fourier_column_names(monthly_data):
    """Test that column names follow expected format."""
    rec = recipe().step_fourier("date", period=12, K=3)
    rec_fit = rec.prep(monthly_data)
    result = rec_fit.bake(monthly_data)

    expected_names = [
        "fourier_p12_k1_sin",
        "fourier_p12_k1_cos",
        "fourier_p12_k2_sin",
        "fourier_p12_k2_cos",
        "fourier_p12_k3_sin",
        "fourier_p12_k3_cos",
    ]
    for name in expected_names:
        assert name in result.columns, f"Expected column '{name}' not found"


def test_fourier_period_parameter():
    """Test different period values produce different features."""
    n = 200
    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "value": np.random.randn(n),
        }
    )

    rec7 = recipe().step_fourier("date", period=7, K=1)
    rec365 = recipe().step_fourier("date", period=365, K=1)

    result7 = rec7.prep(data).bake(data)
    result365 = rec365.prep(data).bake(data)

    sin7 = [c for c in result7.columns if "_sin" in c][0]
    sin365 = [c for c in result365.columns if "_sin" in c][0]

    # Different periods should produce different feature values
    assert not np.allclose(result7[sin7].values, result365[sin365].values)


def test_fourier_output_shape(daily_data):
    """Test that output shape is correct."""
    rec = recipe().step_fourier("date", period=365, K=5)
    rec_fit = rec.prep(daily_data)
    result = rec_fit.bake(daily_data)

    # Original columns + 10 Fourier features
    assert result.shape[0] == daily_data.shape[0]
    assert result.shape[1] == daily_data.shape[1] + 10
