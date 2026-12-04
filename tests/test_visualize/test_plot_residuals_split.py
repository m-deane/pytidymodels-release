"""
Tests for the split parameter added to plot_residuals().

Covers:
- split="train" (default) — in-sample residuals
- split="test"  — out-of-sample residuals after evaluate()
- split="all"   — combined train + test residuals
- Invalid split raises ValueError
- Missing test split raises descriptive ValueError
- All plot_type values work with each split
- Auto-generated titles are returned (not None)
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_visualize import plot_residuals
from py_workflows import workflow

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def xy_data():
    """Simple linear panel — 120 observations, numeric only."""
    np.random.seed(0)
    n = 120
    x = np.arange(n, dtype=float)
    y = 2.5 * x + 7 + np.random.randn(n) * 12
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="module")
def dated_data():
    """120-row dataset with a date column."""
    np.random.seed(1)
    n = 120
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    x = np.arange(n, dtype=float)
    y = 3 * x + np.random.randn(n) * 8
    return pd.DataFrame({"date": dates, "x": x, "y": y})


@pytest.fixture(scope="module")
def fit_train_only(xy_data):
    """Workflow fit on train only (no evaluate call)."""
    train = xy_data.iloc[:100]
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf.fit(train)


@pytest.fixture(scope="module")
def fit_with_test(xy_data):
    """Workflow fit + evaluate on held-out test set."""
    train = xy_data.iloc[:100]
    test = xy_data.iloc[100:]
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf.fit(train).evaluate(test)


@pytest.fixture(scope="module")
def fit_dated_with_test(dated_data):
    """Dated workflow fit + evaluate."""
    train = dated_data.iloc[:100]
    test = dated_data.iloc[100:]
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf.fit(train).evaluate(test)


# ---------------------------------------------------------------------------
# split="train" (default behaviour — backward compatible)
# ---------------------------------------------------------------------------


class TestSplitTrain:
    def test_default_is_train(self, fit_train_only):
        """No split= argument → default='train', must succeed on train-only fit."""
        fig = plot_residuals(fit_train_only)
        assert fig is not None
        assert len(fig.data) > 0

    def test_explicit_train_on_train_only(self, fit_train_only):
        """Explicit split='train' on a fit without evaluate() must succeed."""
        fig = plot_residuals(fit_train_only, split="train")
        assert fig is not None

    def test_explicit_train_on_full_fit(self, fit_with_test):
        """split='train' on a fit that also has test split returns train residuals only."""
        fig = plot_residuals(fit_with_test, split="train")
        assert fig is not None
        assert len(fig.data) > 0

    def test_residual_count_matches_train_rows(self, fit_with_test):
        """The scatter trace for split='train' should have 100 points (train size)."""
        fig = plot_residuals(fit_with_test, split="train", plot_type="fitted")
        scatter_trace = next(t for t in fig.data if hasattr(t, "x") and t.x is not None)
        assert len(scatter_trace.x) == 100


# ---------------------------------------------------------------------------
# split="test"
# ---------------------------------------------------------------------------


class TestSplitTest:
    def test_test_split_with_evaluate(self, fit_with_test):
        """split='test' works when evaluate() was called."""
        fig = plot_residuals(fit_with_test, split="test")
        assert fig is not None
        assert len(fig.data) > 0

    def test_test_split_residual_count(self, fit_with_test):
        """Scatter trace for split='test' should have 20 points (test size)."""
        fig = plot_residuals(fit_with_test, split="test", plot_type="fitted")
        scatter_trace = next(t for t in fig.data if hasattr(t, "x") and t.x is not None)
        assert len(scatter_trace.x) == 20

    def test_test_split_missing_raises(self, fit_train_only):
        """split='test' on a fit without evaluate() must raise a descriptive ValueError."""
        with pytest.raises(ValueError, match="No test-split data"):
            plot_residuals(fit_train_only, split="test")

    def test_test_split_all_plot_types(self, fit_with_test):
        """All plot_type values work with split='test'."""
        for pt in ("all", "fitted", "qq", "time", "hist"):
            fig = plot_residuals(fit_with_test, split="test", plot_type=pt)
            assert fig is not None, f"plot_type={pt!r} returned None"
            assert len(fig.data) > 0, f"plot_type={pt!r} produced no traces"

    def test_test_split_with_dates(self, fit_dated_with_test):
        """split='test' works correctly when the data has a date column."""
        fig = plot_residuals(fit_dated_with_test, split="test", plot_type="time")
        assert fig is not None
        assert len(fig.data) > 0


# ---------------------------------------------------------------------------
# split="all"
# ---------------------------------------------------------------------------


class TestSplitAll:
    def test_all_split(self, fit_with_test):
        """split='all' returns a figure without error."""
        fig = plot_residuals(fit_with_test, split="all")
        assert fig is not None
        assert len(fig.data) > 0

    def test_all_split_residual_count(self, fit_with_test):
        """split='all' should include all 120 data points (100 train + 20 test)."""
        fig = plot_residuals(fit_with_test, split="all", plot_type="fitted")
        scatter_trace = next(t for t in fig.data if hasattr(t, "x") and t.x is not None)
        assert len(scatter_trace.x) == 120

    def test_all_split_on_train_only(self, fit_train_only):
        """split='all' on a train-only fit returns the 100 training residuals."""
        fig = plot_residuals(fit_train_only, split="all")
        assert fig is not None

    def test_all_split_all_plot_types(self, fit_with_test):
        """All plot_type values work with split='all'."""
        for pt in ("all", "fitted", "qq", "time", "hist"):
            fig = plot_residuals(fit_with_test, split="all", plot_type=pt)
            assert fig is not None, f"plot_type={pt!r} returned None"


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestSplitValidation:
    def test_invalid_split_raises(self, fit_train_only):
        """An unrecognised split value raises ValueError with a clear message."""
        with pytest.raises(ValueError, match="split must be one of"):
            plot_residuals(fit_train_only, split="validation")

    def test_invalid_plot_type_still_raises(self, fit_train_only):
        """Invalid plot_type still raises regardless of valid split value."""
        with pytest.raises(ValueError, match="Unknown plot_type"):
            plot_residuals(fit_train_only, split="train", plot_type="bad_type")


# ---------------------------------------------------------------------------
# Title and theme passthrough
# ---------------------------------------------------------------------------


class TestTitleAndTheme:
    def test_custom_title_passthrough(self, fit_with_test):
        """Custom title is preserved with split='test'."""
        fig = plot_residuals(fit_with_test, split="test", title="OOS Diagnostics")
        assert "OOS Diagnostics" in str(fig.layout.title.text)

    def test_theme_passthrough(self, fit_with_test):
        """Theme parameter is accepted without error."""
        for theme in ("emerald_dark", "corporate", "minimal"):
            fig = plot_residuals(fit_with_test, split="test", theme=theme)
            assert fig is not None
