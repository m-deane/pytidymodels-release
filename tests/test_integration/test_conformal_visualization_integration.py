"""
Integration tests for conformal prediction visualization workflow.

Tests the complete workflow: fit → conformal_predict → add_conformal_intervals → plot_forecast
"""

import pytest
import pandas as pd

pytestmark = [pytest.mark.integration, pytest.mark.slow]
import numpy as np
from py_parsnip import linear_reg, add_conformal_intervals
from py_workflows import workflow
from py_visualize import plot_forecast
import plotly.graph_objects as go


class TestConformalVisualizationIntegration:
    """Test complete conformal visualization workflow."""

    def test_basic_workflow(self):
        """Test: fit → conformal_predict → add_conformal_intervals → visualize."""
        # Create synthetic data
        np.random.seed(42)
        n = 100
        data = pd.DataFrame(
            {"x1": np.random.randn(n), "x2": np.random.randn(n), "y": np.random.randn(n) * 2 + 5}
        )

        train = data.iloc[:80].copy()
        test = data.iloc[80:].copy()

        # Fit model
        spec = linear_reg()
        fit = spec.fit(train, "y ~ x1 + x2")

        # Get outputs
        outputs_train, _, _ = fit.extract_outputs()

        # Generate conformal predictions on test data
        conformal_preds = fit.conformal_predict(test, alpha=0.05, method="split")

        # Verify conformal columns
        assert ".pred_lower" in conformal_preds.columns
        assert ".pred_upper" in conformal_preds.columns
        assert ".conf_method" in conformal_preds.columns

        # Add conformal intervals to outputs
        # Note: We need to combine train and test outputs first
        test_outputs = pd.DataFrame(
            {
                "model": ["linear_reg"] * len(test),
                "split": ["test"] * len(test),
                "actuals": test["y"].values,
                "fitted": conformal_preds[".pred"].values,
            }
        )

        # Combine train and test
        combined_outputs = pd.concat([outputs_train, test_outputs], ignore_index=True)

        # Add conformal intervals (only test rows will have values)
        combined_outputs_with_conf = add_conformal_intervals(combined_outputs, conformal_preds)

        # Verify conformal columns added
        assert ".pred_lower" in combined_outputs_with_conf.columns
        assert ".pred_upper" in combined_outputs_with_conf.columns

        # Visualize (create mock fit with combined outputs)
        class MockFit:
            def extract_outputs(self):
                return combined_outputs_with_conf, None, None

        fig = plot_forecast(MockFit())

        # Verify plot created
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # Verify conformal intervals in plot
        trace_names = [trace.name for trace in fig.data if trace.name is not None]
        assert any("Conformal" in name for name in trace_names)

    def test_multiple_alphas_workflow(self):
        """Test workflow with multiple confidence levels."""
        # Create synthetic data
        np.random.seed(123)
        n = 100
        data = pd.DataFrame({"x": np.random.randn(n), "y": 2 * np.random.randn(n) + 10})

        train = data.iloc[:80].copy()
        test = data.iloc[80:].copy()

        # Fit model
        spec = linear_reg()
        fit = spec.fit(train, "y ~ x")

        # Generate conformal predictions with multiple alphas
        conformal_preds = fit.conformal_predict(test, alpha=[0.05, 0.1, 0.2], method="split")

        # Verify multiple alpha columns
        assert ".pred_lower_95" in conformal_preds.columns
        assert ".pred_upper_95" in conformal_preds.columns
        assert ".pred_lower_90" in conformal_preds.columns
        assert ".pred_upper_90" in conformal_preds.columns
        assert ".pred_lower_80" in conformal_preds.columns
        assert ".pred_upper_80" in conformal_preds.columns

        # Get outputs
        outputs_train, _, _ = fit.extract_outputs()

        # Create test outputs
        test_outputs = pd.DataFrame(
            {
                "model": ["linear_reg"] * len(test),
                "split": ["test"] * len(test),
                "actuals": test["y"].values,
                "fitted": conformal_preds[".pred"].values,
            }
        )

        # Combine
        combined_outputs = pd.concat([outputs_train, test_outputs], ignore_index=True)

        # Add conformal intervals
        combined_with_conf = add_conformal_intervals(combined_outputs, conformal_preds)

        # Verify all alpha columns added
        assert ".pred_lower_95" in combined_with_conf.columns
        assert ".pred_lower_90" in combined_with_conf.columns
        assert ".pred_lower_80" in combined_with_conf.columns

        # Visualize
        class MockFit:
            def extract_outputs(self):
                return combined_with_conf, None, None

        fig = plot_forecast(MockFit())

        # Verify plot has multiple conformal intervals
        trace_names = [trace.name for trace in fig.data if trace.name is not None]
        conformal_traces = [name for name in trace_names if "Conformal" in name]
        assert len(conformal_traces) == 3  # 95%, 90%, 80%

        # Verify different opacities
        filled_traces = [trace for trace in fig.data if trace.fill == "tonexty"]
        conformal_filled = [trace for trace in filled_traces if "Conformal" in str(trace.name)]
        assert len(conformal_filled) == 3

        # Check opacities are different
        opacities = []
        for trace in conformal_filled:
            if trace.fillcolor:
                opacity_str = trace.fillcolor.split(",")[-1].strip().rstrip(")")
                opacities.append(float(opacity_str))

        assert len(set(opacities)) == 3  # All different

    def test_time_series_workflow(self):
        """Test workflow with time series data."""
        # Create time series data
        np.random.seed(456)
        dates = pd.date_range("2020-01-01", periods=120, freq="D")
        data = pd.DataFrame({"date": dates, "value": np.cumsum(np.random.randn(120)) + 50})

        train = data.iloc[:100].copy()
        test = data.iloc[100:].copy()

        # Note: We use x1, x2 features instead of date to avoid datetime categorical issues
        # Add lagged features
        data["lag1"] = data["value"].shift(1)
        data["lag2"] = data["value"].shift(2)
        data = data.dropna().reset_index(drop=True)

        train = data.iloc[:80].copy()
        test = data.iloc[80:].copy()

        # Fit model
        spec = linear_reg()
        fit = spec.fit(train, "value ~ lag1 + lag2")

        # Generate conformal predictions
        conformal_preds = fit.conformal_predict(test, alpha=0.05, method="split")

        # Get outputs
        outputs_train, _, _ = fit.extract_outputs()

        # Add date column to outputs
        outputs_train["date"] = train["date"].values

        # Create test outputs
        test_outputs = pd.DataFrame(
            {
                "date": test["date"].values,
                "model": ["linear_reg"] * len(test),
                "split": ["test"] * len(test),
                "actuals": test["value"].values,
                "fitted": conformal_preds[".pred"].values,
            }
        )

        # Combine
        combined_outputs = pd.concat([outputs_train, test_outputs], ignore_index=True)

        # Add conformal intervals (merge by date)
        conformal_preds["date"] = test["date"].values
        combined_with_conf = add_conformal_intervals(combined_outputs, conformal_preds, on="date")

        # Verify merge worked
        assert len(combined_with_conf) == len(combined_outputs)
        assert "date" in combined_with_conf.columns

        # Visualize
        class MockFit:
            def extract_outputs(self):
                return combined_with_conf, None, None

        fig = plot_forecast(MockFit())

        # Verify plot created with date axis
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_workflow_preserves_all_metadata(self):
        """Test that workflow preserves all metadata columns."""
        # Create data
        np.random.seed(789)
        n = 100
        data = pd.DataFrame({"x": np.random.randn(n), "y": np.random.randn(n)})

        train = data.iloc[:80].copy()
        test = data.iloc[80:].copy()

        # Fit model
        spec = linear_reg()
        fit = spec.fit(train, "y ~ x")

        # Get full outputs with all metadata
        outputs_train, coefs, stats = fit.extract_outputs()

        # Verify metadata columns
        assert "model" in outputs_train.columns
        assert "model_group_name" in outputs_train.columns
        assert "group" in outputs_train.columns
        assert "split" in outputs_train.columns
        assert "actuals" in outputs_train.columns
        assert "fitted" in outputs_train.columns

        # Generate conformal predictions
        conformal_preds = fit.conformal_predict(test, alpha=0.05, method="split")

        # Create test outputs with all metadata
        test_outputs = pd.DataFrame(
            {
                "model": outputs_train["model"].iloc[0],
                "model_group_name": outputs_train["model_group_name"].iloc[0],
                "group": outputs_train["group"].iloc[0],
                "split": "test",
                "actuals": test["y"].values,
                "fitted": conformal_preds[".pred"].values,
            },
            index=range(len(test)),
        )

        # Combine
        combined_outputs = pd.concat([outputs_train, test_outputs], ignore_index=True)

        # Add conformal intervals
        combined_with_conf = add_conformal_intervals(combined_outputs, conformal_preds)

        # Verify ALL metadata preserved
        for col in outputs_train.columns:
            assert col in combined_with_conf.columns, f"Column {col} not preserved"

        # Verify conformal columns added
        assert ".pred_lower" in combined_with_conf.columns
        assert ".pred_upper" in combined_with_conf.columns

        # Verify data integrity
        assert len(combined_with_conf) == len(combined_outputs)
        assert combined_with_conf["model"].notna().all()
        assert combined_with_conf["split"].notna().all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
