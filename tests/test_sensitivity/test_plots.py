"""
Smoke tests for py_sensitivity.plots.

Verifies each plot helper returns a plotly.graph_objects.Figure without
crashing. We do not assert on figure content; these are smoke tests.
"""

import pytest

pytest.importorskip("plotly")
import plotly.graph_objects as go

from py_sensitivity import (
    curve_line,
    importance_bar,
    morris_ee_scatter,
    plot_sensitivity,
    tornado_chart,
)


class TestImportanceBar:
    def test_pfi_importance_bar(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        fig = importance_bar(result)
        assert isinstance(fig, go.Figure)

    def test_top_n_limits_bars(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        fig = importance_bar(result, top_n=2)
        assert isinstance(fig, go.Figure)


class TestCurveLine:
    def test_pdp_curve_line(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            variables=["x1"],
            grid_resolution=10,
        )
        fig = curve_line(result)
        assert isinstance(fig, go.Figure)

    def test_ice_curve_line(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ice",
            variables=["x1"],
            grid_resolution=10,
            sample_size=5,
        )
        fig = curve_line(result, feature="x1")
        assert isinstance(fig, go.Figure)

    def test_ale_curve_line(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ale",
            variables=["x1"],
            n_bins=5,
        )
        fig = curve_line(result)
        assert isinstance(fig, go.Figure)


class TestTornadoChart:
    def test_tornado_chart(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="tornado", shock_pct=0.1
        )
        fig = tornado_chart(result)
        assert isinstance(fig, go.Figure)

    def test_tornado_requires_curves(self):
        from py_sensitivity import SensitivityResult
        import pandas as pd

        # Build a SensitivityResult with no curves
        scores = pd.DataFrame({"feature": ["a"], "importance": [1.0]})
        result = SensitivityResult(method="tornado", perturb="raw", scores=scores)
        with pytest.raises(ValueError, match="no curves"):
            tornado_chart(result)


class TestMorrisScatter:
    def test_morris_scatter(self, fitted_linear_workflow, linear_regression_data):
        pytest.importorskip("SALib")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="morris",
                n_trajectories=4,
            )
        fig = morris_ee_scatter(result)
        assert isinstance(fig, go.Figure)

    def test_morris_scatter_requires_mu_star(self, fitted_linear_workflow, linear_regression_data):
        # A PFI result has no mu_star column
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        with pytest.raises(ValueError, match="mu_star"):
            morris_ee_scatter(result)


class TestPlotDispatch:
    def test_plot_sensitivity_auto_picks_bar_for_pfi(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        fig = plot_sensitivity(result)
        assert isinstance(fig, go.Figure)

    def test_plot_sensitivity_auto_picks_line_for_pdp(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pdp", grid_resolution=10
        )
        fig = plot_sensitivity(result)
        assert isinstance(fig, go.Figure)

    def test_result_plot_method(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        fig = result.plot()
        assert isinstance(fig, go.Figure)

    def test_unknown_plot_type_raises(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        with pytest.raises(ValueError, match="Unknown plot_type"):
            plot_sensitivity(result, plot_type="rainbow_explosion")
