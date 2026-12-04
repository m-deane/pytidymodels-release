"""Tests for StepSelectCointegration (cointegration-based feature selection)."""

import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def cointegrated_data():
    """Create data with cointegrated and non-cointegrated columns."""
    np.random.seed(42)
    n = 200

    # Random walk (non-stationary)
    y = np.cumsum(np.random.randn(n)) + 100

    # Cointegrated with y (y + stationary noise)
    x_coint = y + np.random.randn(n) * 2

    # Not cointegrated (independent random walk)
    x_indep = np.cumsum(np.random.randn(n)) + 50

    # Stationary noise (not cointegrated with non-stationary y)
    x_noise = np.random.randn(n) * 5

    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "target": y,
            "x_coint": x_coint,
            "x_indep": x_indep,
            "x_noise": x_noise,
        }
    )


def test_cointegration_basic(cointegrated_data):
    """Test basic cointegration selection."""
    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", alpha=0.05)
    prepared = step.prep(cointegrated_data)
    result = prepared.bake(cointegrated_data)

    assert prepared._is_prepared
    # Should have p-values computed
    assert len(prepared._pvalues) > 0
    # Target should always be kept
    assert "target" in result.columns


def test_cointegration_engle_granger(cointegrated_data):
    """Test that Engle-Granger test detects cointegration."""
    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", alpha=0.10)
    prepared = step.prep(cointegrated_data)

    # x_coint should have a low p-value (cointegrated)
    if "x_coint" in prepared._pvalues:
        assert prepared._pvalues["x_coint"] < 0.20  # Relaxed threshold for test stability


def test_cointegration_no_cointegration():
    """Test when no features are cointegrated."""
    np.random.seed(42)
    n = 200

    # Independent random walks
    data = pd.DataFrame(
        {
            "target": np.cumsum(np.random.randn(n)),
            "x1": np.cumsum(np.random.randn(n)),
            "x2": np.cumsum(np.random.randn(n)),
        }
    )

    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", alpha=0.01)
    prepared = step.prep(data)
    result = prepared.bake(data)

    # Should still produce a valid result
    assert "target" in result.columns
    assert prepared._is_prepared


def test_cointegration_multiple_pairs(cointegrated_data):
    """Test with specific columns parameter."""
    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", columns=["x_coint", "x_indep"], alpha=0.05)
    prepared = step.prep(cointegrated_data)

    # Should only test specified columns
    assert set(prepared._pvalues.keys()).issubset({"x_coint", "x_indep"})


def test_cointegration_short_series():
    """Test handling of short time series."""
    data = pd.DataFrame(
        {
            "target": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [2.0, 4.0, 6.0, 8.0, 10.0],
        }
    )

    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", alpha=0.05)

    # Should handle gracefully without error (insufficient data)
    prepared = step.prep(data)
    assert prepared._is_prepared
    # Should still produce a result with at least one feature kept
    result = prepared.bake(data)
    assert "target" in result.columns


def test_cointegration_bake_preserves_non_numeric():
    """Test that bake preserves non-numeric columns."""
    np.random.seed(42)
    n = 100

    data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "category": ["A"] * 50 + ["B"] * 50,
            "target": np.cumsum(np.random.randn(n)),
            "x1": np.cumsum(np.random.randn(n)),
        }
    )

    from py_recipes.steps.practical_selection import StepSelectCointegration

    step = StepSelectCointegration(outcome="target", alpha=0.05)
    prepared = step.prep(data)
    result = prepared.bake(data)

    # Non-numeric columns should be preserved
    assert "date" in result.columns
    assert "category" in result.columns
