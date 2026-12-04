"""
Tests for backtesting visualization functions (Plotly version).
"""

import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

from py_backtest import BacktestResults
from py_backtest.visualizations import (
    plot_accuracy_over_time,
    plot_horizon_comparison,
    plot_vintage_drift,
    plot_revision_impact,
)


class TestPlotAccuracyOverTime:
    """Tests for plot_accuracy_over_time function."""

    def setup_method(self):
        """Create mock backtest results"""
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
        ]

        self.results = {}

        for wf_id in ["wf1", "wf2"]:
            folds = []

            for i, vintage_date in enumerate(vintage_dates):
                metrics = pd.DataFrame(
                    {
                        "metric": ["rmse", "mae"],
                        "value": (
                            [5.0 + i * 0.5, 4.0 + i * 0.3]
                            if wf_id == "wf1"
                            else [6.0 + i * 0.6, 5.0 + i * 0.4]
                        ),
                    }
                )

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": timedelta(days=1),
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            self.results[wf_id] = {"wflow_id": wf_id, "folds": folds}

        self.backtest_results = BacktestResults(self.results)

    def test_plot_by_workflow(self):
        """Test plotting separate lines per workflow"""
        fig = plot_accuracy_over_time(self.backtest_results, metric="rmse", by_workflow=True)

        assert isinstance(fig, go.Figure)
        # Should have 2 traces (one per workflow)
        assert len(fig.data) == 2
        # Check trace names
        trace_names = [trace.name for trace in fig.data]
        assert "wf1" in trace_names
        assert "wf2" in trace_names

    def test_plot_aggregated(self):
        """Test aggregated plotting (by_workflow=False)"""
        fig = plot_accuracy_over_time(self.backtest_results, metric="rmse", by_workflow=False)

        assert isinstance(fig, go.Figure)
        # Should have multiple traces (line + fill)
        assert len(fig.data) >= 1

    def test_plot_filtered_workflows(self):
        """Test filtering to specific workflows"""
        fig = plot_accuracy_over_time(
            self.backtest_results, metric="rmse", by_workflow=True, workflows=["wf1"]
        )

        assert isinstance(fig, go.Figure)
        # Should only have 1 trace
        assert len(fig.data) == 1
        assert fig.data[0].name == "wf1"

    def test_plot_invalid_metric(self):
        """Test error on invalid metric"""
        with pytest.raises(ValueError, match="Metric 'invalid' not found"):
            plot_accuracy_over_time(self.backtest_results, metric="invalid")

    def test_plot_custom_kwargs(self):
        """Test custom plot dimensions"""
        fig = plot_accuracy_over_time(
            self.backtest_results, metric="rmse", by_workflow=True, height=600
        )

        assert isinstance(fig, go.Figure)
        assert fig.layout.height == 600


class TestPlotHorizonComparison:
    """Tests for plot_horizon_comparison function."""

    def setup_method(self):
        """Create mock backtest results with varying horizons"""
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
        ]

        horizons = [timedelta(days=1), timedelta(days=7), timedelta(days=14)]

        self.results = {}

        for wf_id in ["wf1", "wf2"]:
            folds = []

            for i, (vintage_date, horizon) in enumerate(zip(vintage_dates, horizons)):
                metrics = pd.DataFrame(
                    {
                        "metric": ["rmse", "mae"],
                        "value": (
                            [5.0 + i * 0.5, 4.0 + i * 0.3]
                            if wf_id == "wf1"
                            else [6.0 + i * 0.6, 5.0 + i * 0.4]
                        ),
                    }
                )

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + horizon,
                    "test_end": vintage_date + horizon + timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": horizon,
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            self.results[wf_id] = {"wflow_id": wf_id, "folds": folds}

        self.backtest_results = BacktestResults(self.results)

    def test_plot_single_workflow_bar(self):
        """Test bar chart for single workflow"""
        fig = plot_horizon_comparison(self.backtest_results, metric="rmse", workflows=["wf1"])

        assert isinstance(fig, go.Figure)
        # Should have bar traces
        assert len(fig.data) >= 1

    def test_plot_multiple_workflows_line(self):
        """Test line plot for multiple workflows"""
        fig = plot_horizon_comparison(self.backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)
        # Should have 2 traces (one per workflow)
        assert len(fig.data) == 2

    def test_plot_filtered_workflows(self):
        """Test filtering to specific workflows"""
        fig = plot_horizon_comparison(self.backtest_results, metric="rmse", workflows=["wf2"])

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1

    def test_plot_invalid_metric(self):
        """Test error on invalid metric via analyze_forecast_horizon"""
        with pytest.raises(ValueError, match="Metric 'invalid' not found"):
            plot_horizon_comparison(self.backtest_results, metric="invalid")

    def test_plot_custom_kwargs(self):
        """Test custom plot dimensions"""
        fig = plot_horizon_comparison(self.backtest_results, metric="rmse", height=600)

        assert isinstance(fig, go.Figure)
        assert fig.layout.height == 600


class TestPlotVintageDrift:
    """Tests for plot_vintage_drift function."""

    def setup_method(self):
        """Create mock backtest results"""
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
        ]

        self.results = {}

        for wf_id in ["wf1", "wf2"]:
            folds = []

            for i, vintage_date in enumerate(vintage_dates):
                # Simulate drift: metric increases over time
                metrics = pd.DataFrame(
                    {
                        "metric": ["rmse", "mae"],
                        "value": (
                            [5.0 + i * 0.5, 4.0 + i * 0.3]
                            if wf_id == "wf1"
                            else [6.0 + i * 0.6, 5.0 + i * 0.4]
                        ),
                    }
                )

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": timedelta(days=1),
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            self.results[wf_id] = {"wflow_id": wf_id, "folds": folds}

        self.backtest_results = BacktestResults(self.results)

    def test_plot_basic_drift(self):
        """Test basic drift plot"""
        fig = plot_vintage_drift(self.backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)
        # Should have traces for both workflows
        assert len(fig.data) >= 2

    def test_plot_multiple_workflows(self):
        """Test drift plot with multiple workflows"""
        fig = plot_vintage_drift(self.backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)
        # Check traces exist
        trace_names = [trace.name for trace in fig.data if trace.name]
        assert len(trace_names) >= 2

    def test_plot_filtered_workflows(self):
        """Test filtering to specific workflows"""
        fig = plot_vintage_drift(self.backtest_results, metric="rmse", workflows=["wf1"])

        assert isinstance(fig, go.Figure)
        # Should only have 1 workflow's traces
        trace_names = [trace.name for trace in fig.data if trace.name and trace.name != "Reference"]
        # All traces should be wf1
        for name in trace_names:
            assert "wf1" in name or name == "wf1"

    def test_plot_invalid_metric(self):
        """Test error on invalid metric"""
        with pytest.raises(ValueError, match="Metric 'invalid' not found"):
            plot_vintage_drift(self.backtest_results, metric="invalid")

    def test_plot_custom_kwargs(self):
        """Test custom plot dimensions"""
        fig = plot_vintage_drift(self.backtest_results, metric="rmse", height=700)

        assert isinstance(fig, go.Figure)
        assert fig.layout.height == 700


class TestPlotRevisionImpact:
    """Tests for plot_revision_impact function."""

    def setup_method(self):
        """Create mock backtest results"""
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
            pd.Timestamp("2023-03-01"),
        ]

        self.results = {}

        for wf_id in ["wf1", "wf2"]:
            folds = []

            for i, vintage_date in enumerate(vintage_dates):
                metrics = pd.DataFrame(
                    {"metric": ["rmse", "mae"], "value": [5.0 + i * 0.5, 4.0 + i * 0.3]}
                )

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": timedelta(days=1),
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            self.results[wf_id] = {"wflow_id": wf_id, "folds": folds}

        self.backtest_results = BacktestResults(self.results)

    def test_plot_with_final_data(self):
        """Test plot with final data provided"""
        # Create mock vintage vs final comparison
        vintage_vs_final = pd.DataFrame(
            {"wflow_id": ["wf1", "wf2"], "vintage_rmse": [5.5, 6.6], "final_rmse": [5.2, 6.3]}
        )

        fig = plot_revision_impact(
            self.backtest_results, metric="rmse", vintage_vs_final_data=vintage_vs_final
        )

        assert isinstance(fig, go.Figure)
        # Should have scatter traces
        assert len(fig.data) >= 1

    def test_plot_without_final_data(self):
        """Test plot without final data (placeholder)"""
        fig = plot_revision_impact(self.backtest_results, metric="rmse")

        assert isinstance(fig, go.Figure)
        # Should have annotation about no data
        assert len(fig.layout.annotations) >= 1

    def test_plot_multiple_workflows(self):
        """Test plot with multiple workflows"""
        vintage_vs_final = pd.DataFrame(
            {"wflow_id": ["wf1", "wf2"], "vintage_rmse": [5.5, 6.6], "final_rmse": [5.2, 6.3]}
        )

        fig = plot_revision_impact(
            self.backtest_results, metric="rmse", vintage_vs_final_data=vintage_vs_final
        )

        assert isinstance(fig, go.Figure)
        # Should have 2 scatter traces + reference line
        assert len(fig.data) >= 2

    def test_plot_single_workflow(self):
        """Test plot with single workflow"""
        vintage_vs_final = pd.DataFrame(
            {"wflow_id": ["wf1"], "vintage_rmse": [5.5], "final_rmse": [5.2]}
        )

        fig = plot_revision_impact(
            self.backtest_results,
            metric="rmse",
            workflows=["wf1"],
            vintage_vs_final_data=vintage_vs_final,
        )

        assert isinstance(fig, go.Figure)
        # Should have scatter trace
        assert len(fig.data) >= 1

    def test_plot_filtered_workflows(self):
        """Test filtering to specific workflows"""
        vintage_vs_final = pd.DataFrame(
            {"wflow_id": ["wf1", "wf2"], "vintage_rmse": [5.5, 6.6], "final_rmse": [5.2, 6.3]}
        )

        fig = plot_revision_impact(
            self.backtest_results,
            metric="rmse",
            workflows=["wf1"],
            vintage_vs_final_data=vintage_vs_final,
        )

        assert isinstance(fig, go.Figure)


class TestBacktestResultsPlotMethods:
    """Tests for plot methods on BacktestResults class."""

    def setup_method(self):
        """Create mock backtest results"""
        vintage_dates = [
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-02-01"),
        ]

        self.results = {}

        for wf_id in ["wf1"]:
            folds = []

            for i, vintage_date in enumerate(vintage_dates):
                metrics = pd.DataFrame(
                    {"metric": ["rmse", "mae"], "value": [5.0 + i * 0.5, 4.0 + i * 0.3]}
                )

                vintage_info = {
                    "vintage_date": vintage_date,
                    "training_start": vintage_date - timedelta(days=30),
                    "training_end": vintage_date,
                    "test_start": vintage_date + timedelta(days=1),
                    "test_end": vintage_date + timedelta(days=10),
                    "n_train_obs": 30,
                    "n_test_obs": 10,
                    "forecast_horizon": timedelta(days=1 + i),
                }

                folds.append({"fold_idx": i, "vintage_info": vintage_info, "metrics": metrics})

            self.results[wf_id] = {"wflow_id": wf_id, "folds": folds}

        self.backtest_results = BacktestResults(self.results)

    def test_plot_accuracy_over_time_method(self):
        """Test plot_accuracy_over_time method on BacktestResults"""
        fig = self.backtest_results.plot_accuracy_over_time(metric="rmse")
        assert isinstance(fig, go.Figure)

    def test_plot_horizon_comparison_method(self):
        """Test plot_horizon_comparison method on BacktestResults"""
        fig = self.backtest_results.plot_horizon_comparison(metric="rmse")
        assert isinstance(fig, go.Figure)

    def test_plot_vintage_drift_method(self):
        """Test plot_vintage_drift method on BacktestResults"""
        fig = self.backtest_results.plot_vintage_drift(metric="rmse")
        assert isinstance(fig, go.Figure)

    def test_plot_revision_impact_method(self):
        """Test plot_revision_impact method on BacktestResults"""
        fig = self.backtest_results.plot_revision_impact(metric="rmse")
        assert isinstance(fig, go.Figure)
