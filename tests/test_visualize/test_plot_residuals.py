"""
Tests for plot_residuals() function

Tests cover:
- All diagnostic plots mode
- Individual plot modes (fitted, qq, time, hist)
- Different data types (date-indexed, integer-indexed)
- Edge cases and error handling
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from py_workflows import workflow
from py_parsnip import linear_reg
from py_visualize import plot_residuals


class TestPlotResidualsAll:
    """Test plot_residuals() with plot_type='all'"""

    def test_all_diagnostics_plot(self):
        """Test creating all diagnostic plots in 2x2 grid"""
        np.random.seed(42)

        # Create data with some pattern
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        x = np.arange(100)
        y = 2 * x + 5 + np.random.randn(100) * 10

        data = pd.DataFrame({"date": dates, "x": x, "y": y})

        # Fit model
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create all diagnostics plot
        fig = plot_residuals(fit, plot_type="all")

        # Check figure was created
        assert fig is not None
        assert len(fig.data) > 0

        # Should have multiple traces (one for each subplot)
        # At least 4 traces for the 4 diagnostic plots
        assert len(fig.data) >= 4

    def test_all_diagnostics_with_train_test(self):
        """Test diagnostics use only training data even when test exists"""
        np.random.seed(42)

        dates = pd.date_range("2023-01-01", periods=120, freq="D")
        x = np.arange(120)
        y = 2 * x + 5 + np.random.randn(120) * 10

        data = pd.DataFrame({"date": dates, "x": x, "y": y})

        train = data.iloc[:100]
        test = data.iloc[100:]

        # Fit and evaluate
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(train).evaluate(test)

        # Create diagnostics - should only use training data
        fig = plot_residuals(fit, plot_type="all")

        assert fig is not None
        # Diagnostics should be based on 100 training observations, not 120 total


class TestPlotResidualsIndividual:
    """Test individual plot modes"""

    def test_residuals_vs_fitted(self):
        """Test residuals vs fitted plot"""
        np.random.seed(42)

        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create residuals vs fitted plot
        fig = plot_residuals(fit, plot_type="fitted")

        assert fig is not None
        assert len(fig.data) > 0

        # Should have scatter plot trace
        assert any(trace.mode == "markers" for trace in fig.data)

    def test_qq_plot(self):
        """Test Q-Q plot for normality"""
        np.random.seed(42)

        # Create data with normally distributed errors
        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create Q-Q plot
        fig = plot_residuals(fit, plot_type="qq")

        assert fig is not None
        assert len(fig.data) > 0

        # Should have scatter and line traces
        assert len(fig.data) >= 2

    def test_residuals_vs_time(self):
        """Test residuals vs time plot"""
        np.random.seed(42)

        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        data = pd.DataFrame(
            {"date": dates, "x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create residuals vs time plot
        fig = plot_residuals(fit, plot_type="time")

        assert fig is not None
        assert len(fig.data) > 0

    def test_histogram(self):
        """Test histogram of residuals"""
        np.random.seed(42)

        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create histogram
        fig = plot_residuals(fit, plot_type="hist")

        assert fig is not None
        assert len(fig.data) > 0

        # Should have histogram and normal curve overlay
        assert len(fig.data) >= 2


class TestPlotResidualsCustomization:
    """Test customization options"""

    def test_custom_title_and_dimensions(self):
        """Test custom title, height, and width"""
        np.random.seed(42)

        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Create plot with custom options
        fig = plot_residuals(
            fit, plot_type="fitted", title="Custom Diagnostics", height=700, width=900
        )

        assert fig is not None
        assert fig.layout.title.text == "Custom Diagnostics"
        assert fig.layout.height == 700
        assert fig.layout.width == 900


class TestPlotResidualsEdgeCases:
    """Test edge cases and error handling"""

    def test_invalid_plot_type(self):
        """Test error on invalid plot type"""
        np.random.seed(42)

        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Should raise error for invalid plot type
        with pytest.raises(ValueError, match="Unknown plot_type"):
            plot_residuals(fit, plot_type="invalid")

    def test_no_training_data(self):
        """Test error when no training data available"""
        # This is an edge case - normally all fits should have training data
        # The function should raise an error if outputs has no training split
        pass  # Placeholder - actual test depends on how we want to handle this

    def test_with_non_date_indexed_data(self):
        """Test residuals plot without date column"""
        np.random.seed(42)

        # Data without date column
        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2 + np.random.randn(100) * 5}
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Should still create plot, using observation index
        fig = plot_residuals(fit, plot_type="all")

        assert fig is not None
        assert len(fig.data) > 0

    def test_perfect_fit_zero_residuals(self):
        """A model that fits a split perfectly gives near-zero residuals; on
        this platform's BLAS/LAPACK backend they typically come out bit-identical
        (std=0 exactly), but that is not guaranteed across environments/thread
        counts. Q-Q standardization and the histogram's normal-curve overlay both
        divide by the residual std, so a degenerate (zero or NaN) std must raise a
        clear ValueError instead of silently emitting an all-NaN trace with an
        uncaught RuntimeWarning -- whenever it actually occurs. plot_type='fitted'/
        'time' don't need residual variance, so those always succeed.
        """
        np.random.seed(42)

        # Create perfectly linear data
        data = pd.DataFrame(
            {"x": np.arange(100), "y": np.arange(100) * 2.0}  # Perfect linear relationship
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        outputs, _, _ = fit.extract_outputs()
        train_residuals = outputs[outputs["split"] == "train"]["residuals"].to_numpy()
        assert np.abs(train_residuals).max() < 1e-10

        residual_std = np.std(train_residuals, ddof=1)
        is_degenerate = (not np.isfinite(residual_std)) or residual_std == 0

        for pt in ("all", "qq", "hist"):
            if is_degenerate:
                with pytest.raises(ValueError, match="zero or undefined variance"):
                    plot_residuals(fit, plot_type=pt)
            else:
                fig = plot_residuals(fit, plot_type=pt)
                assert fig is not None

        # Plot types that don't standardize by std always succeed
        for pt in ("fitted", "time"):
            fig = plot_residuals(fit, plot_type=pt)
            assert fig is not None

    def test_large_residuals(self):
        """Test with large residuals (poor fit)"""
        np.random.seed(42)

        # Create data with large noise
        data = pd.DataFrame(
            {
                "x": np.arange(100),
                "y": np.arange(100) * 2 + np.random.randn(100) * 100,  # Large noise
            }
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        fit = wf.fit(data)

        # Should handle large residuals gracefully
        fig = plot_residuals(fit, plot_type="all")

        assert fig is not None
        assert len(fig.data) > 0


class TestPlotResidualsZeroVarianceGuard:
    """Regression tests: zero (or undefined) residual variance must raise a
    clear ValueError instead of silently emitting all-NaN traces with an
    uncaught RuntimeWarning (Q-Q standardization and the histogram's
    normal-curve overlay both divide by the residual std).
    """

    class _ConstantResidualFit:
        """Mock fit with 8 rows of literally constant (zero-variance) residuals."""

        def extract_outputs(self):
            outputs = pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=8),
                    "actuals": [10.0] * 8,
                    "fitted": [10.0] * 8,
                    "residuals": [0.0] * 8,
                    "split": ["train"] * 8,
                }
            )
            return outputs, pd.DataFrame(), pd.DataFrame()

    class _SingleRowFit:
        """Mock fit with exactly 1 row -- std under ddof=1 is NaN, not 0."""

        def extract_outputs(self):
            outputs = pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=1),
                    "actuals": [5.0],
                    "fitted": [4.5],
                    "residuals": [0.5],
                    "split": ["train"],
                }
            )
            return outputs, pd.DataFrame(), pd.DataFrame()

    @pytest.mark.parametrize("plot_type", ["qq", "hist", "all"])
    def test_constant_residuals_raise_clear_error(self, plot_type):
        """Constant residuals (std=0) must raise, not produce NaN traces."""
        with pytest.raises(ValueError, match="zero or undefined variance"):
            plot_residuals(self._ConstantResidualFit(), plot_type=plot_type)

    @pytest.mark.parametrize("plot_type", ["fitted", "time"])
    def test_constant_residuals_unaffected_plot_types_still_work(self, plot_type):
        """fitted/time don't standardize by std, so they remain unaffected."""
        fig = plot_residuals(self._ConstantResidualFit(), plot_type=plot_type)
        assert fig is not None
        assert len(fig.data) > 0

    @pytest.mark.parametrize("plot_type", ["qq", "hist", "all"])
    def test_single_row_split_raises_clear_error(self, plot_type):
        """A single-row split gives std=NaN under ddof=1; must raise, not NaN-out."""
        with pytest.raises(ValueError, match="zero or undefined variance"):
            plot_residuals(self._SingleRowFit(), plot_type=plot_type)

    def test_no_uncaught_runtime_warning_on_degenerate_residuals(self):
        """The fix must raise before scipy/numpy ever divide by the zero std,
        so no RuntimeWarning should escape (the original bug's symptom)."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match="zero or undefined variance"):
                plot_residuals(self._ConstantResidualFit(), plot_type="hist")
            with pytest.raises(ValueError, match="zero or undefined variance"):
                plot_residuals(self._ConstantResidualFit(), plot_type="qq")
