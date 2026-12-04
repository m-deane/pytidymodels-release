"""
Tests for plot_acf() and plot_pacf() functions.

Covers:
- Return type (plotly.graph_objects.Figure)
- Correct number of traces (bar + hlines)
- max_lags parameter
- Series and numpy array inputs
- Confidence bands presence
- Custom title, height, width
- Theme parameter
- AR(1) synthetic data
- Edge cases: very short series, NaN-containing Series
"""

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from py_visualize import plot_acf, plot_pacf
from py_visualize.residuals import _coerce_to_array

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def white_noise() -> np.ndarray:
    """200 i.i.d. standard-normal residuals."""
    rng = np.random.default_rng(0)
    return rng.standard_normal(200)


@pytest.fixture()
def ar1_residuals() -> np.ndarray:
    """AR(1) process with phi=0.7 — should show non-trivial ACF/PACF."""
    rng = np.random.default_rng(1)
    n = 300
    x = np.zeros(n)
    eps = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + eps[t]
    return x


@pytest.fixture()
def white_noise_series(white_noise) -> pd.Series:
    """Same data as white_noise but wrapped in a pandas Series."""
    return pd.Series(white_noise, name="residuals")


# ---------------------------------------------------------------------------
# plot_acf — return type
# ---------------------------------------------------------------------------


class TestPlotAcfReturnType:
    """plot_acf() must return a go.Figure."""

    def test_returns_figure_from_ndarray(self, white_noise):
        fig = plot_acf(white_noise)
        assert isinstance(fig, go.Figure)

    def test_returns_figure_from_series(self, white_noise_series):
        fig = plot_acf(white_noise_series)
        assert isinstance(fig, go.Figure)

    def test_returns_figure_from_ar1(self, ar1_residuals):
        fig = plot_acf(ar1_residuals)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# plot_pacf — return type
# ---------------------------------------------------------------------------


class TestPlotPacfReturnType:
    """plot_pacf() must return a go.Figure."""

    def test_returns_figure_from_ndarray(self, white_noise):
        fig = plot_pacf(white_noise)
        assert isinstance(fig, go.Figure)

    def test_returns_figure_from_series(self, white_noise_series):
        fig = plot_pacf(white_noise_series)
        assert isinstance(fig, go.Figure)

    def test_returns_figure_from_ar1(self, ar1_residuals):
        fig = plot_pacf(ar1_residuals)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# max_lags parameter
# ---------------------------------------------------------------------------


class TestMaxLags:
    """Changing max_lags must change the number of bars plotted."""

    def _bar_x_count(self, fig: go.Figure) -> int:
        """Return the number of x-values in the first Bar trace."""
        for trace in fig.data:
            if isinstance(trace, go.Bar):
                return len(trace.x)
        pytest.fail("No Bar trace found in figure.")

    def test_acf_default_lags(self, white_noise):
        fig = plot_acf(white_noise, max_lags=20)
        # lags 0..20 = 21 bars
        assert self._bar_x_count(fig) == 21

    def test_acf_custom_lags_10(self, white_noise):
        fig = plot_acf(white_noise, max_lags=10)
        assert self._bar_x_count(fig) == 11

    def test_acf_custom_lags_30(self, white_noise):
        fig = plot_acf(white_noise, max_lags=30)
        assert self._bar_x_count(fig) == 31

    def test_pacf_default_lags(self, white_noise):
        fig = plot_pacf(white_noise, max_lags=20)
        assert self._bar_x_count(fig) == 21

    def test_pacf_custom_lags_5(self, white_noise):
        fig = plot_pacf(white_noise, max_lags=5)
        assert self._bar_x_count(fig) == 6

    def test_pacf_custom_lags_15(self, white_noise):
        fig = plot_pacf(white_noise, max_lags=15)
        assert self._bar_x_count(fig) == 16


# ---------------------------------------------------------------------------
# Confidence bands presence
# ---------------------------------------------------------------------------


class TestConfidenceBands:
    """Confidence bands must be present as hlines in layout.shapes."""

    def _hline_y_values(self, fig: go.Figure) -> list:
        """Extract y0 values from all horizontal shapes (hlines)."""
        return [s.y0 for s in fig.layout.shapes if s.type == "line" and s.x0 == 0]

    def test_acf_has_positive_confidence_band(self, white_noise):
        fig = plot_acf(white_noise, alpha=0.05)
        y_vals = [s.y0 for s in fig.layout.shapes]
        assert any(y > 0 for y in y_vals), "No positive confidence band found."

    def test_acf_has_negative_confidence_band(self, white_noise):
        fig = plot_acf(white_noise, alpha=0.05)
        y_vals = [s.y0 for s in fig.layout.shapes]
        assert any(y < 0 for y in y_vals), "No negative confidence band found."

    def test_pacf_has_positive_confidence_band(self, white_noise):
        fig = plot_pacf(white_noise, alpha=0.05)
        y_vals = [s.y0 for s in fig.layout.shapes]
        assert any(y > 0 for y in y_vals), "No positive confidence band found."

    def test_pacf_has_negative_confidence_band(self, white_noise):
        fig = plot_pacf(white_noise, alpha=0.05)
        y_vals = [s.y0 for s in fig.layout.shapes]
        assert any(y < 0 for y in y_vals), "No negative confidence band found."

    def test_acf_confidence_band_magnitude(self, white_noise):
        """Confidence band should be approximately ±1.96/√n."""
        n = len(white_noise)
        expected = 1.96 / np.sqrt(n)
        fig = plot_acf(white_noise, alpha=0.05)
        y_vals = [s.y0 for s in fig.layout.shapes]
        positive_bands = [y for y in y_vals if y > 0]
        assert positive_bands, "No positive shapes found."
        # The dashed red lines should be close to ±1.96/√n
        closest = min(positive_bands, key=lambda y: abs(y - expected))
        assert (
            abs(closest - expected) < 0.01
        ), f"Expected band near {expected:.4f}, got {closest:.4f}"

    def test_acf_alpha_changes_band_width(self, white_noise):
        """A tighter alpha (0.01) should give a wider confidence band."""
        fig_05 = plot_acf(white_noise, alpha=0.05)
        fig_01 = plot_acf(white_noise, alpha=0.01)

        def max_positive_band(fig):
            return max(
                (s.y0 for s in fig.layout.shapes if s.y0 is not None and s.y0 > 0),
                default=0.0,
            )

        band_05 = max_positive_band(fig_05)
        band_01 = max_positive_band(fig_01)
        assert (
            band_01 > band_05
        ), "alpha=0.01 should produce a wider confidence band than alpha=0.05."


# ---------------------------------------------------------------------------
# Bar trace content
# ---------------------------------------------------------------------------


class TestBarTrace:
    """Verify structure of the bar traces."""

    def _get_bar(self, fig: go.Figure) -> go.Bar:
        for trace in fig.data:
            if isinstance(trace, go.Bar):
                return trace
        pytest.fail("No Bar trace found.")

    def test_acf_lag0_is_one(self, white_noise):
        """ACF at lag 0 must be 1.0."""
        fig = plot_acf(white_noise)
        bar = self._get_bar(fig)
        assert bar.x[0] == 0
        assert abs(bar.y[0] - 1.0) < 1e-6, f"ACF lag 0 = {bar.y[0]}, expected 1.0"

    def test_acf_bar_has_error_y(self, white_noise):
        """Bar trace must carry error_y (individual CI from statsmodels)."""
        fig = plot_acf(white_noise)
        bar = self._get_bar(fig)
        assert bar.error_y is not None
        assert bar.error_y.type == "data"

    def test_pacf_bar_has_error_y(self, white_noise):
        fig = plot_pacf(white_noise)
        bar = self._get_bar(fig)
        assert bar.error_y is not None
        assert bar.error_y.type == "data"

    def test_acf_y_values_in_range(self, white_noise):
        """ACF values must be in [-1, 1]."""
        fig = plot_acf(white_noise)
        bar = self._get_bar(fig)
        assert np.all(np.array(bar.y) >= -1 - 1e-9)
        assert np.all(np.array(bar.y) <= 1 + 1e-9)

    def test_pacf_y_values_in_range(self, white_noise):
        """PACF values must be in [-1, 1]."""
        fig = plot_pacf(white_noise)
        bar = self._get_bar(fig)
        assert np.all(np.array(bar.y) >= -1 - 1e-9)
        assert np.all(np.array(bar.y) <= 1 + 1e-9)


# ---------------------------------------------------------------------------
# Layout properties
# ---------------------------------------------------------------------------


class TestLayoutProperties:
    """Title, height, and width must be honoured."""

    def test_acf_default_title(self, white_noise):
        fig = plot_acf(white_noise)
        assert "ACF" in fig.layout.title.text

    def test_pacf_default_title(self, white_noise):
        fig = plot_pacf(white_noise)
        assert "PACF" in fig.layout.title.text

    def test_acf_custom_title(self, white_noise):
        fig = plot_acf(white_noise, title="My ACF Plot")
        assert fig.layout.title.text == "My ACF Plot"

    def test_pacf_custom_title(self, white_noise):
        fig = plot_pacf(white_noise, title="My PACF Plot")
        assert fig.layout.title.text == "My PACF Plot"

    def test_acf_height(self, white_noise):
        fig = plot_acf(white_noise, height=700)
        assert fig.layout.height == 700

    def test_acf_width(self, white_noise):
        fig = plot_acf(white_noise, width=900)
        assert fig.layout.width == 900

    def test_acf_width_none_not_set(self, white_noise):
        """When width is None, layout.width should be None (Plotly default)."""
        fig = plot_acf(white_noise, width=None)
        assert fig.layout.width is None

    def test_pacf_height(self, white_noise):
        fig = plot_pacf(white_noise, height=600)
        assert fig.layout.height == 600

    def test_pacf_width(self, white_noise):
        fig = plot_pacf(white_noise, width=800)
        assert fig.layout.width == 800


# ---------------------------------------------------------------------------
# Theme parameter
# ---------------------------------------------------------------------------


class TestTheme:
    """All supported themes must be accepted without error."""

    THEMES = ["emerald_dark", "dark", "corporate", "academic", "minimal"]

    @pytest.mark.parametrize("theme", THEMES)
    def test_acf_theme(self, white_noise, theme):
        fig = plot_acf(white_noise, theme=theme)
        assert isinstance(fig, go.Figure)

    @pytest.mark.parametrize("theme", THEMES)
    def test_pacf_theme(self, white_noise, theme):
        fig = plot_pacf(white_noise, theme=theme)
        assert isinstance(fig, go.Figure)

    def test_acf_unknown_theme_falls_back(self, white_noise):
        """An unknown theme should trigger a warning but not raise."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fig = plot_acf(white_noise, theme="nonexistent_theme")
        assert isinstance(fig, go.Figure)
        assert any("nonexistent_theme" in str(warning.message) for warning in w)


# ---------------------------------------------------------------------------
# Input type handling
# ---------------------------------------------------------------------------


class TestInputTypes:
    """Both ndarray and pd.Series inputs must work identically."""

    def test_acf_numpy_vs_series_same_bar_values(self, white_noise):
        """ACF values from ndarray and Series must match."""
        series = pd.Series(white_noise)
        fig_arr = plot_acf(white_noise)
        fig_ser = plot_acf(series)

        def get_bar_y(fig):
            for t in fig.data:
                if isinstance(t, go.Bar):
                    return np.array(t.y)
            pytest.fail("No Bar trace.")

        np.testing.assert_allclose(get_bar_y(fig_arr), get_bar_y(fig_ser), atol=1e-10)

    def test_pacf_numpy_vs_series_same_bar_values(self, white_noise):
        series = pd.Series(white_noise)
        fig_arr = plot_pacf(white_noise)
        fig_ser = plot_pacf(series)

        def get_bar_y(fig):
            for t in fig.data:
                if isinstance(t, go.Bar):
                    return np.array(t.y)
            pytest.fail("No Bar trace.")

        np.testing.assert_allclose(get_bar_y(fig_arr), get_bar_y(fig_ser), atol=1e-10)

    def test_acf_series_with_nans_drops_them(self, white_noise):
        """NaN values in a Series should be dropped before computation."""
        series_with_nan = pd.Series(white_noise)
        series_with_nan.iloc[0] = np.nan
        series_with_nan.iloc[50] = np.nan
        # Should not raise
        fig = plot_acf(series_with_nan)
        assert isinstance(fig, go.Figure)

    def test_acf_list_input(self, white_noise):
        """Python list should be accepted as array-like."""
        fig = plot_acf(white_noise.tolist())
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# _coerce_to_array helper
# ---------------------------------------------------------------------------


class TestCoerceToArray:
    """Unit tests for the internal helper function."""

    def test_ndarray_passthrough(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        result = _coerce_to_array(arr)
        np.testing.assert_array_equal(result, arr)

    def test_series_to_array(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        result = _coerce_to_array(s)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, s.values)

    def test_nans_dropped_from_series(self):
        s = pd.Series([1.0, np.nan, 2.0, 3.0, np.nan, 4.0])
        result = _coerce_to_array(s)
        np.testing.assert_array_equal(result, np.array([1.0, 2.0, 3.0, 4.0]))

    def test_nans_dropped_from_ndarray(self):
        arr = np.array([1.0, np.nan, 2.0, 3.0, np.nan, 4.0])
        result = _coerce_to_array(arr)
        np.testing.assert_array_equal(result, np.array([1.0, 2.0, 3.0, 4.0]))

    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="4 observations"):
            _coerce_to_array(np.array([1.0, 2.0, 3.0]))

    def test_dtype_is_float64(self):
        arr = np.array([1, 2, 3, 4, 5], dtype=int)
        result = _coerce_to_array(arr)
        assert result.dtype == np.float64


# ---------------------------------------------------------------------------
# AR(1) process: sanity check
# ---------------------------------------------------------------------------


class TestAR1SanityCheck:
    """For an AR(1) process with phi=0.7 the PACF should show a spike only
    at lag 1 while the ACF decays geometrically."""

    def _get_bar_y(self, fig: go.Figure) -> np.ndarray:
        for trace in fig.data:
            if isinstance(trace, go.Bar):
                return np.array(trace.y)
        pytest.fail("No Bar trace found.")

    def test_acf_decays_for_ar1(self, ar1_residuals):
        """Absolute ACF at lag 10 should be noticeably less than at lag 1."""
        fig = plot_acf(ar1_residuals, max_lags=15)
        y = self._get_bar_y(fig)
        # y[0]=lag0=1, y[1]=lag1, y[10]=lag10
        assert abs(y[10]) < abs(
            y[1]
        ), f"Expected |ACF[10]|={abs(y[10]):.3f} < |ACF[1]|={abs(y[1]):.3f}"

    def test_pacf_spike_at_lag1_for_ar1(self, ar1_residuals):
        """PACF at lag 1 should be the dominant term (close to 0.7)."""
        fig = plot_pacf(ar1_residuals, max_lags=10)
        y = self._get_bar_y(fig)
        # y[1] = PACF at lag 1; y[0] = lag 0 = 1.0 (trivially)
        assert y[1] > 0.5, f"Expected PACF[1] > 0.5 for AR(1) phi=0.7, got {y[1]:.3f}"
        # Lags 2..10 should all be smaller than lag 1
        assert all(
            abs(y[k]) < abs(y[1]) for k in range(2, 11)
        ), "Expected PACF[1] to dominate lags 2-10 for an AR(1) process."


def test_pacf_default_lags_fit_a_short_series():
    """36 observations cannot support the default 20 lags (statsmodels wants < n/2)."""
    with pytest.warns(UserWarning, match="Showing 17"):
        fig = plot_pacf(np.arange(36, dtype=float))
    bar = next(trace.y for trace in fig.data if isinstance(trace, go.Bar))
    assert len(bar) == 18  # lag 0 plus 17 partial correlations
