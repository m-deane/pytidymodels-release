"""Tests for StepDetectRegime (regime/change point detection)."""

import pytest
import numpy as np
import pandas as pd

# Every test in this file exercises step_detect_regime(), which requires
# ruptures (an intentionally optional [regime] extra, not installed by CI's
# pip install -e ".[dev]").
pytest.importorskip("ruptures")

from py_recipes import recipe


@pytest.fixture
def regime_data():
    """Create data with clear regime changes."""
    np.random.seed(42)
    # Regime 1: low mean (0-40)
    r1 = np.random.randn(40) * 2 + 10
    # Regime 2: high mean (40-80)
    r2 = np.random.randn(40) * 2 + 50
    # Regime 3: medium mean (80-120)
    r3 = np.random.randn(40) * 2 + 25
    values = np.concatenate([r1, r2, r3])

    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=120, freq="D"),
            "value": values,
            "other": np.random.randn(120) * 5,
        }
    )


@pytest.fixture
def simple_data():
    """Simple data with one obvious change point."""
    np.random.seed(42)
    values = np.concatenate(
        [
            np.random.randn(50) * 1 + 0,
            np.random.randn(50) * 1 + 20,
        ]
    )
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=100, freq="D"),
            "value": values,
        }
    )


def test_regime_basic(regime_data):
    """Test basic regime detection."""
    rec = recipe().step_detect_regime(columns=["value"], model="l2", n_bkps=2)
    rec_fit = rec.prep(regime_data)
    result = rec_fit.bake(regime_data)

    assert "regime_value" in result.columns
    # Should have regime labels
    unique_regimes = result["regime_value"].unique()
    assert len(unique_regimes) >= 2


def test_regime_penalty_based(regime_data):
    """Test penalty-based (automatic) regime detection."""
    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], penalty=5.0)
    prepared = step.prep(regime_data)
    result = prepared.bake(regime_data)

    assert "regime_value" in result.columns
    assert prepared._is_prepared


def test_regime_n_bkps_parameter(simple_data):
    """Test specifying exact number of breakpoints."""
    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], n_bkps=1, min_size=5)
    prepared = step.prep(simple_data)
    result = prepared.bake(simple_data)

    # Should find exactly 1 breakpoint = 2 regimes
    bkps = prepared._breakpoints.get("value", [])
    assert len(bkps) == 1

    unique_regimes = result["regime_value"].unique()
    assert len(unique_regimes) == 2


def test_regime_with_date_column(regime_data):
    """Test regime detection with date-based breakpoint storage."""
    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], n_bkps=2, date_column="date")
    prepared = step.prep(regime_data)

    # Breakpoint dates should be stored
    assert "value" in prepared._breakpoint_dates
    if prepared._breakpoints["value"]:
        assert len(prepared._breakpoint_dates["value"]) > 0

    result = prepared.bake(regime_data)
    assert "regime_value" in result.columns


def test_regime_bake_on_new_data(regime_data):
    """Test that bake works on new data (extending beyond training)."""
    train = regime_data.iloc[:80]

    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], n_bkps=1, min_size=5)
    prepared = step.prep(train)

    # Bake on full data (includes data beyond training)
    result = prepared.bake(regime_data)
    assert "regime_value" in result.columns
    assert len(result) == len(regime_data)


def test_regime_no_breakpoints():
    """Test when no breakpoints are found (constant data)."""
    data = pd.DataFrame(
        {
            "value": np.ones(50) + np.random.randn(50) * 0.001,
        }
    )

    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], penalty=100.0, min_size=10)
    prepared = step.prep(data)
    result = prepared.bake(data)

    assert "regime_value" in result.columns
    # With very high penalty, should find no breakpoints = single regime
    unique_regimes = result["regime_value"].unique()
    assert len(unique_regimes) == 1
    assert "regime_1" in unique_regimes


def test_regime_multiple_columns(regime_data):
    """Test regime detection on multiple columns."""
    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value", "other"], n_bkps=1, min_size=5)
    prepared = step.prep(regime_data)
    result = prepared.bake(regime_data)

    assert "regime_value" in result.columns
    assert "regime_other" in result.columns


def test_regime_models():
    """Test different ruptures models."""
    np.random.seed(42)
    data = pd.DataFrame(
        {"value": np.concatenate([np.random.randn(50) * 1 + 0, np.random.randn(50) * 3 + 10])}
    )

    for model in ["l2", "l1", "rbf"]:
        from py_recipes.steps.step_regime import StepDetectRegime

        step = StepDetectRegime(columns=["value"], model=model, n_bkps=1, min_size=5)
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "regime_value" in result.columns


def test_regime_short_series():
    """Test handling of very short series."""
    data = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0, 5.0]})

    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], min_size=10)

    # Should handle gracefully without error (insufficient data)
    prepared = step.prep(data)
    assert prepared._is_prepared
    # No breakpoints should be found
    assert prepared._breakpoints.get("value", []) == []

    result = prepared.bake(data)
    assert "regime_value" in result.columns
    # Single regime since no breakpoints
    assert result["regime_value"].nunique() == 1


def test_regime_prefix():
    """Test custom prefix parameter."""
    data = pd.DataFrame(
        {"value": np.concatenate([np.random.randn(50) + 0, np.random.randn(50) + 20])}
    )

    from py_recipes.steps.step_regime import StepDetectRegime

    step = StepDetectRegime(columns=["value"], prefix="rg_", n_bkps=1, min_size=5)
    prepared = step.prep(data)
    result = prepared.bake(data)

    assert "rg_value" in result.columns
    assert "regime_value" not in result.columns
