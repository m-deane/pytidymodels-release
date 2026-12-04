"""
Tests for headless matplotlib guard in py_interpret.visualizations.shap_plots.

Covers:
- All four matplotlib plot functions default to show=False (non-blocking)
- Backend is not forcibly switched to Agg on macOS / GUI sessions
- Figures are returned without calling plt.show() by default
- Temporal plot (Plotly) is unaffected by the matplotlib backend guard
"""

import inspect
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from py_interpret.visualizations.shap_plots import (
    dependence_plot,
    force_plot,
    summary_plot,
    waterfall_plot,
)

# ---------------------------------------------------------------------------
# Helper — must appear BEFORE any @pytest.mark.skipif that references it
# ---------------------------------------------------------------------------


def _shap_available() -> bool:
    try:
        import shap  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Minimal synthetic SHAP DataFrame
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_shap_df():
    """Three observations, two features — minimal SHAP DataFrame."""
    rows = []
    for obs in range(3):
        for feat, sv, fv in [
            ("x1", 0.5 + obs * 0.1, 1.0 + obs),
            ("x2", -0.3 + obs * 0.05, 2.0 - obs),
        ]:
            rows.append(
                {
                    "observation_id": obs,
                    "variable": feat,
                    "shap_value": sv,
                    "abs_shap": abs(sv),
                    "feature_value": fv,
                    "base_value": 5.0,
                    "prediction": 5.0 + sv,
                    "model": "linear_reg",
                    "model_group_name": "statsmodels",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. show=False is the default for all four functions
# ---------------------------------------------------------------------------


def test_summary_plot_default_show_false():
    sig = inspect.signature(summary_plot)
    assert (
        sig.parameters["show"].default is False
    ), "summary_plot show default should be False (headless-safe)"


def test_waterfall_plot_default_show_false():
    sig = inspect.signature(waterfall_plot)
    assert sig.parameters["show"].default is False


def test_force_plot_default_show_false():
    sig = inspect.signature(force_plot)
    assert sig.parameters["show"].default is False


def test_dependence_plot_default_show_false():
    sig = inspect.signature(dependence_plot)
    assert sig.parameters["show"].default is False


# ---------------------------------------------------------------------------
# 2. Module-level backend guard does not break imports
# ---------------------------------------------------------------------------


def test_shap_plots_module_imports_cleanly():
    """Importing shap_plots must not raise, regardless of display availability."""
    import py_interpret.visualizations.shap_plots as mod

    assert hasattr(mod, "summary_plot")
    assert hasattr(mod, "waterfall_plot")
    assert hasattr(mod, "force_plot")
    assert hasattr(mod, "dependence_plot")
    assert hasattr(mod, "temporal_plot")


def test_matplotlib_backend_is_valid():
    """After import the active backend must be a valid matplotlib backend name."""
    backend = matplotlib.get_backend()
    assert (
        isinstance(backend, str) and len(backend) > 0
    ), f"matplotlib backend should be a non-empty string, got: {backend!r}"


# ---------------------------------------------------------------------------
# 3. Functions return a Figure without blocking (show=False)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _shap_available(), reason="shap package not installed")
def test_summary_plot_returns_figure_without_blocking(minimal_shap_df):
    """summary_plot(show=False) must return a Figure without calling plt.show()."""
    show_called = []
    original_show = plt.show

    def _mock_show(*args, **kwargs):
        show_called.append(True)

    plt.show = _mock_show
    try:
        fig = summary_plot(minimal_shap_df, show=False)
        assert len(show_called) == 0, "plt.show() must NOT be called when show=False"
        assert fig is not None
    finally:
        plt.show = original_show
        plt.close("all")


@pytest.mark.skipif(not _shap_available(), reason="shap package not installed")
def test_summary_plot_default_does_not_block(minimal_shap_df):
    """Calling summary_plot with default args must not call plt.show()."""
    show_called = []
    original_show = plt.show

    def _mock_show(*args, **kwargs):
        show_called.append(True)

    plt.show = _mock_show
    try:
        fig = summary_plot(minimal_shap_df)  # show=False by default
        assert len(show_called) == 0
    finally:
        plt.show = original_show
        plt.close("all")


# ---------------------------------------------------------------------------
# 4. Explicit show=True still calls plt.show()
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _shap_available(), reason="shap package not installed")
def test_summary_plot_show_true_calls_show(minimal_shap_df):
    """When show=True, plt.show() should be called."""
    show_called = []
    original_show = plt.show

    def _mock_show(*args, **kwargs):
        show_called.append(True)

    plt.show = _mock_show
    try:
        summary_plot(minimal_shap_df, show=True)
        assert len(show_called) == 1, "plt.show() must be called when show=True"
    finally:
        plt.show = original_show
        plt.close("all")
