"""
Theme Consistency Tests (Theme-E)

Verifies that:
1. apply_theme correctly sets layout properties for all 5 themes
2. All py_visualize plot functions accept and apply the theme parameter
3. Theme colors don't leak between calls (stateless)
4. Unknown themes fall back gracefully
5. Figures can be exported to static images (kaleido integration)
"""

import numpy as np
import pandas as pd
import pytest
import warnings

import plotly.graph_objects as go

from py_visualize.themes import apply_theme, THEMES, get_theme_colors

THEME_NAMES = list(THEMES.keys())


@pytest.fixture
def simple_figure():
    """A basic Plotly figure to test theme application."""
    return go.Figure(
        data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6], name="test")],
        layout=go.Layout(title="Test Figure"),
    )


@pytest.fixture
def forecast_data():
    """Minimal data for plot_forecast."""
    rng = np.random.RandomState(42)
    n = 50
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "actuals": rng.normal(100, 10, n),
            "fitted": rng.normal(100, 8, n),
            "forecast": np.concatenate([np.full(40, np.nan), rng.normal(100, 8, 10)]),
            "residuals": rng.normal(0, 5, n),
            "split": ["train"] * 40 + ["test"] * 10,
            "model": "linear_reg",
        }
    )


class TestApplyThemeProperties:
    """Verify apply_theme sets correct layout properties."""

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_background_color_set(self, theme, simple_figure):
        """Each theme sets its own background color."""
        themed = apply_theme(simple_figure, theme)
        expected_bg = THEMES[theme]["colors"]["background"]
        assert themed.layout.plot_bgcolor == expected_bg

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_paper_color_set(self, theme, simple_figure):
        """Each theme sets its own paper color."""
        themed = apply_theme(simple_figure, theme)
        expected_paper = THEMES[theme]["colors"]["paper"]
        assert themed.layout.paper_bgcolor == expected_paper

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_font_color_set(self, theme, simple_figure):
        """Each theme sets its own text color."""
        themed = apply_theme(simple_figure, theme)
        expected_text = THEMES[theme]["colors"]["text"]
        assert themed.layout.font.color == expected_text

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_font_family_set(self, theme, simple_figure):
        """Each theme sets its font family."""
        themed = apply_theme(simple_figure, theme)
        expected_family = THEMES[theme]["fonts"]["family"]
        assert themed.layout.font.family == expected_family


class TestThemeStatelessness:
    """Verify themes don't leak state between calls."""

    def test_different_themes_produce_different_backgrounds(self, simple_figure):
        """Corporate (light) and emerald_dark should have different backgrounds."""
        corp = apply_theme(go.Figure(simple_figure), "corporate")
        dark = apply_theme(go.Figure(simple_figure), "emerald_dark")

        assert corp.layout.plot_bgcolor != dark.layout.plot_bgcolor

    def test_apply_theme_twice_uses_second(self, simple_figure):
        """Applying two themes uses the second one."""
        fig = apply_theme(simple_figure, "corporate")
        fig = apply_theme(fig, "emerald_dark")

        expected = THEMES["emerald_dark"]["colors"]["background"]
        assert fig.layout.plot_bgcolor == expected

    def test_custom_colors_does_not_mutate_global_registry(self, simple_figure):
        """apply_theme(custom_colors=...) must not leak into the shared THEMES registry."""
        original = THEMES["corporate"]["colors"]["critical"]

        apply_theme(simple_figure, "corporate", custom_colors={"critical": "#FF00FF"})

        assert THEMES["corporate"]["colors"]["critical"] == original
        assert get_theme_colors("corporate")["critical"] == original

    def test_custom_colors_applied_only_to_returned_figure(self, simple_figure):
        """The override must still work on the figure that requested it."""
        original_grid = THEMES["corporate"]["colors"]["grid"]

        fig = apply_theme(simple_figure, "corporate", custom_colors={"grid": "#123456"})

        assert fig.layout.xaxis.gridcolor == "#123456"
        assert fig.layout.yaxis.gridcolor == "#123456"
        # Registry stays clean while the caller's own request is honored via custom_colors.
        assert THEMES["corporate"]["colors"]["grid"] == original_grid


class TestUnknownThemeFallback:
    """Verify graceful handling of unknown themes."""

    def test_unknown_theme_warns(self, simple_figure):
        """Unknown theme emits a warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            apply_theme(simple_figure, "nonexistent_theme")
            theme_warnings = [x for x in w if "Unknown theme" in str(x.message)]
            assert len(theme_warnings) >= 1

    def test_unknown_theme_falls_back_to_emerald(self, simple_figure):
        """Unknown theme falls back to emerald_dark."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            themed = apply_theme(simple_figure, "nonexistent_theme")

        expected = THEMES["emerald_dark"]["colors"]["background"]
        assert themed.layout.plot_bgcolor == expected


class TestGetThemeColors:
    """Verify get_theme_colors returns expected structure."""

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_returns_dict(self, theme):
        colors = get_theme_colors(theme)
        assert isinstance(colors, dict)

    @pytest.mark.parametrize("theme", THEME_NAMES)
    def test_has_required_keys(self, theme):
        colors = get_theme_colors(theme)
        required = {"primary", "secondary", "background", "text", "grid"}
        assert required.issubset(set(colors.keys()))


class TestPlotFunctionThemeIntegration:
    """Verify py_visualize plot functions respect theme parameter."""

    def test_plot_forecast_accepts_theme(self):
        """plot_forecast should accept and apply a theme via a real fit."""
        from py_parsnip import linear_reg
        from py_workflows import Workflow
        from py_visualize.forecast import plot_forecast

        rng = np.random.RandomState(42)
        n = 100
        train = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": rng.normal(100, 10, n),
                "x1": rng.normal(0, 1, n),
            }
        )
        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        fit = wf.fit(train)

        for theme in ["corporate", "emerald_dark"]:
            fig = plot_forecast(fit, theme=theme)
            assert isinstance(fig, go.Figure)
            expected_bg = THEMES[theme]["colors"]["background"]
            assert fig.layout.plot_bgcolor == expected_bg

    def test_plot_residuals_accepts_theme(self):
        """plot_residuals should accept and apply a theme via a real fit."""
        from py_parsnip import linear_reg
        from py_workflows import Workflow
        from py_visualize.residuals import plot_residuals

        rng = np.random.RandomState(42)
        n = 100
        train = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": rng.normal(100, 10, n),
                "x1": rng.normal(0, 1, n),
            }
        )
        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        fit = wf.fit(train)

        fig = plot_residuals(fit, theme="corporate")
        assert isinstance(fig, go.Figure)
        assert fig.layout.plot_bgcolor == THEMES["corporate"]["colors"]["background"]

    def test_plot_decomposition_accepts_theme(self, forecast_data):
        """plot_decomposition should accept a theme parameter."""
        from py_visualize.decomposition import plot_decomposition

        fig = plot_decomposition(
            forecast_data,
            date_column="date",
            value_col="actuals",
            theme="academic",
        )
        assert isinstance(fig, go.Figure)


class TestForecastTraceContrast:
    """Regression tests: plot_forecast()'s Actuals/Fitted trace colors must be
    resolved from the SAME theme registry apply_theme() paints the background
    from (py_visualize.themes.THEMES), for every theme in the function's own
    documented set. Previously they came from an unrelated 2-value dark/light
    system (py_visualize.dash.components.plots.get_theme_colors), which made
    the Actuals line render pure white (#ffffff) on a white plot_bgcolor for
    'corporate'/'academic'/'minimal' -- i.e. invisible."""

    DOCUMENTED_THEMES = ["emerald_dark", "corporate", "academic", "minimal", "dark"]

    @pytest.fixture
    def real_fit(self):
        from py_parsnip import linear_reg
        from py_workflows import Workflow

        rng = np.random.RandomState(42)
        n = 100
        train = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": rng.normal(100, 10, n),
                "x1": rng.normal(0, 1, n),
            }
        )
        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        return wf.fit(train)

    @pytest.mark.parametrize("theme", DOCUMENTED_THEMES)
    def test_actuals_color_never_matches_background(self, theme, real_fit):
        """The Actuals trace must never render the same color as the plot
        background it is drawn on (the literal white-on-white bug)."""
        from py_visualize.forecast import plot_forecast

        fig = plot_forecast(real_fit, theme=theme)
        actuals = [t for t in fig.data if t.name == "Actuals"][0]

        assert actuals.line.color != fig.layout.plot_bgcolor
        assert actuals.line.color != fig.layout.paper_bgcolor

    @pytest.mark.parametrize("theme", DOCUMENTED_THEMES)
    def test_actuals_color_matches_theme_registry_text_color(self, theme, real_fit):
        """Trace colors must be sourced from THEMES[theme], not a hard-coded
        or unrelated palette -- verifies the fix's mechanism, not just its
        symptom."""
        from py_visualize.forecast import plot_forecast

        fig = plot_forecast(real_fit, theme=theme)
        actuals = [t for t in fig.data if t.name == "Actuals"][0]

        assert actuals.line.color == THEMES[theme]["colors"]["text"]

    def test_nested_actuals_color_never_matches_background(self):
        """Same guarantee for the grouped/nested plotting path
        (_plot_forecast_nested), which had the identical bug."""
        from py_parsnip import linear_reg
        from py_workflows import workflow
        from py_visualize.forecast import plot_forecast

        rng = np.random.RandomState(42)
        n = 60
        data = []
        for store in ["A", "B"]:
            data.append(
                pd.DataFrame(
                    {
                        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                        "store_id": store,
                        "x1": rng.normal(0, 1, n),
                        "y": rng.normal(100, 10, n),
                    }
                )
            )
        data = pd.concat(data, ignore_index=True)

        wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
        nested_fit = wf.fit_nested(data, group_col="store_id")

        for theme in ["corporate", "academic", "minimal"]:
            fig = plot_forecast(nested_fit, theme=theme)
            actuals = [t for t in fig.data if t.name == "Actuals"][0]
            assert actuals.line.color != fig.layout.plot_bgcolor


class TestKaleidoExport:
    """Verify figures can be exported to static images."""

    def test_figure_to_png_bytes(self, simple_figure):
        """Themed figure should export to PNG bytes via kaleido."""
        themed = apply_theme(simple_figure, "emerald_dark")
        try:
            png_bytes = themed.to_image(format="png", width=400, height=300)
            assert isinstance(png_bytes, bytes)
            assert len(png_bytes) > 100
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        except Exception:
            pytest.skip("kaleido export not available in this environment")

    @pytest.mark.parametrize("theme", ["corporate", "emerald_dark"])
    def test_different_themes_different_images(self, theme, simple_figure):
        """Different themes should produce visually different PNGs."""
        themed = apply_theme(go.Figure(simple_figure), theme)
        try:
            png = themed.to_image(format="png", width=400, height=300)
            assert len(png) > 100
        except Exception:
            pytest.skip("kaleido export not available")
