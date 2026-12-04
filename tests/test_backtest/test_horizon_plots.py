"""
Tests for BacktestResults horizon methods and horizon plot functions.

Tests collect_predictions_by_horizon(), compute_horizon_metrics(),
plot_horizon_error_timeline(), and plot_horizon_model_comparison().
"""

import pytest
import pandas as pd
import numpy as np
from datetime import timedelta

from py_backtest import BacktestResults


@pytest.fixture
def backtest_results():
    """Create a BacktestResults with 2 workflows x 3 folds, each fold ~3 months of predictions."""
    np.random.seed(42)
    results = {}

    vintage_dates = [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2023-02-01"),
        pd.Timestamp("2023-03-01"),
    ]

    for wf_id in ["wf_linear", "wf_boost"]:
        folds = []
        for i, vintage_date in enumerate(vintage_dates):
            # Create ~3 months of prediction dates starting from the vintage date
            pred_dates = pd.date_range(vintage_date + timedelta(days=1), periods=90, freq="D")
            actuals = np.random.randn(90) * 10 + 100
            # wf_boost has smaller residuals than wf_linear
            noise_scale = 3.0 if wf_id == "wf_linear" else 1.5
            preds = actuals + np.random.randn(90) * noise_scale

            predictions = pd.DataFrame(
                {
                    "date": pred_dates,
                    ".pred": preds,
                    "actual": actuals,
                    "residual": actuals - preds,
                }
            )

            metrics = pd.DataFrame(
                {
                    "metric": ["rmse", "mae", "mape"],
                    "value": [
                        np.sqrt(np.mean((actuals - preds) ** 2)),
                        np.mean(np.abs(actuals - preds)),
                        np.mean(np.abs((actuals - preds) / actuals)) * 100,
                    ],
                }
            )

            vintage_info = {
                "vintage_date": vintage_date,
                "training_start": vintage_date - timedelta(days=365),
                "training_end": vintage_date,
                "test_start": pred_dates[0],
                "test_end": pred_dates[-1],
                "n_train_obs": 365,
                "n_test_obs": 90,
                "forecast_horizon": timedelta(days=90),
            }

            folds.append(
                {
                    "fold_idx": i,
                    "vintage_info": vintage_info,
                    "predictions": predictions,
                    "metrics": metrics,
                }
            )

        results[wf_id] = {"wflow_id": wf_id, "folds": folds}

    return BacktestResults(results)


class TestCollectPredictionsByHorizon:
    """Tests for BacktestResults.collect_predictions_by_horizon()."""

    def test_columns(self, backtest_results):
        """Returned DataFrame has all expected columns including relative_horizon."""
        preds = backtest_results.collect_predictions_by_horizon()
        expected_cols = {
            "wflow_id",
            "vintage_date",
            "date",
            "actual",
            ".pred",
            "residual",
            "relative_horizon",
        }
        assert expected_cols.issubset(set(preds.columns))

    def test_buckets(self, backtest_results):
        """Predictions are bucketed into 1M ahead, 2M ahead, 3M ahead."""
        preds = backtest_results.collect_predictions_by_horizon()
        horizons = preds["relative_horizon"].unique()
        assert "1M ahead" in horizons
        assert "2M ahead" in horizons
        assert "3M ahead" in horizons

    def test_sorted(self, backtest_results):
        """Output is sorted by wflow_id, vintage_date, date."""
        preds = backtest_results.collect_predictions_by_horizon()
        sort_cols = ["wflow_id", "vintage_date", "date"]
        expected = preds.sort_values(sort_cols).reset_index(drop=True)
        pd.testing.assert_frame_equal(preds, expected)

    def test_multiple_workflows(self, backtest_results):
        """Both workflows appear in the output."""
        preds = backtest_results.collect_predictions_by_horizon()
        wf_ids = set(preds["wflow_id"].unique())
        assert wf_ids == {"wf_linear", "wf_boost"}


class TestComputeHorizonMetrics:
    """Tests for BacktestResults.compute_horizon_metrics()."""

    def test_columns(self, backtest_results):
        """Returned DataFrame has wflow_id, relative_horizon, metric, value."""
        hm = backtest_results.compute_horizon_metrics()
        expected_cols = {"wflow_id", "relative_horizon", "metric", "value"}
        assert expected_cols == set(hm.columns)

    def test_default_metrics(self, backtest_results):
        """Default metrics are rmse, mae, mape."""
        hm = backtest_results.compute_horizon_metrics()
        metric_names = set(hm["metric"].unique())
        assert {"rmse", "mae", "mape"}.issubset(metric_names)

    def test_custom_metrics(self, backtest_results):
        """Custom metrics_list is respected."""
        from py_yardstick import rmse, mae

        hm = backtest_results.compute_horizon_metrics(metrics_list=[rmse, mae])
        metric_names = set(hm["metric"].unique())
        assert "rmse" in metric_names
        assert "mae" in metric_names
        assert "mape" not in metric_names

    def test_values_positive(self, backtest_results):
        """RMSE and MAE values should be non-negative."""
        hm = backtest_results.compute_horizon_metrics()
        rmse_vals = hm[hm["metric"] == "rmse"]["value"]
        mae_vals = hm[hm["metric"] == "mae"]["value"]
        assert (rmse_vals >= 0).all()
        assert (mae_vals >= 0).all()


class TestPlotHorizonErrorTimeline:
    """Tests for plot_horizon_error_timeline()."""

    def test_returns_figure(self, backtest_results):
        """plot_horizon_error_timeline returns a plotly Figure."""
        import plotly.graph_objects as go

        fig = backtest_results.plot_horizon_error_timeline(metric="rmse", show=False)
        assert isinstance(fig, go.Figure)

    def test_traces_per_horizon(self, backtest_results):
        """One trace per horizon bucket."""
        preds = backtest_results.collect_predictions_by_horizon()
        n_horizons = preds["relative_horizon"].nunique()
        fig = backtest_results.plot_horizon_error_timeline(metric="rmse", show=False)
        assert len(fig.data) == n_horizons


class TestPlotHorizonModelComparison:
    """Tests for plot_horizon_model_comparison()."""

    def test_bar_returns_figure(self, backtest_results):
        """plot_horizon_model_comparison with bar mode returns a plotly Figure."""
        import plotly.graph_objects as go

        fig = backtest_results.plot_horizon_model_comparison(
            metric="rmse", plot_type="bar", show=False
        )
        assert isinstance(fig, go.Figure)

    def test_box_returns_figure(self, backtest_results):
        """plot_horizon_model_comparison with box mode returns a plotly Figure."""
        import plotly.graph_objects as go

        fig = backtest_results.plot_horizon_model_comparison(
            metric="rmse", plot_type="box", show=False
        )
        assert isinstance(fig, go.Figure)

    def test_workflow_filtering(self, backtest_results):
        """Filtering to a single workflow produces a valid figure."""
        import plotly.graph_objects as go

        fig = backtest_results.plot_horizon_model_comparison(
            metric="rmse", workflows=["wf_boost"], plot_type="bar", show=False
        )
        assert isinstance(fig, go.Figure)

    def test_bar_traces_have_data_for_present_horizons(self, backtest_results):
        """Regression: bar traces must carry one bar per horizon present.

        The reindex list used to be built from the integer index before
        set_index, so every horizon was dropped and all bars were empty.
        """
        fig = backtest_results.plot_horizon_model_comparison(
            metric="rmse", plot_type="bar", show=False
        )
        hm = backtest_results.compute_horizon_metrics(zero_based=False)
        hm = hm[hm["metric"] == "rmse"]
        assert len(fig.data) == 2
        for trace in fig.data:
            expected = hm[hm["wflow_id"] == trace.name].set_index("relative_horizon")
            xs = list(trace.x)
            assert len(xs) > 0
            assert set(xs) == set(expected.index)
            # Ordered by numeric horizon, labels as with zero_based=False
            assert xs == sorted(xs, key=lambda h: int(h.split("M")[0]))
            assert xs[0].startswith("1M")
            np.testing.assert_allclose(list(trace.y), expected.loc[xs, "value"].to_numpy())


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


def _make_backtest_results(vintage_date, pred_dates, wf_id="wf_test"):
    """Helper to build a BacktestResults from a single vintage + prediction dates."""
    np.random.seed(0)
    n = len(pred_dates)
    actuals = np.random.randn(n) * 10 + 100
    preds = actuals + np.random.randn(n) * 2.0

    predictions = pd.DataFrame(
        {
            "date": pred_dates,
            ".pred": preds,
            "actual": actuals,
            "residual": actuals - preds,
        }
    )

    metrics = pd.DataFrame(
        {
            "metric": ["rmse", "mae", "mape"],
            "value": [
                np.sqrt(np.mean((actuals - preds) ** 2)),
                np.mean(np.abs(actuals - preds)),
                np.mean(np.abs((actuals - preds) / actuals)) * 100,
            ],
        }
    )

    vintage_info = {
        "vintage_date": vintage_date,
        "training_start": vintage_date - timedelta(days=365),
        "training_end": vintage_date,
        "test_start": pred_dates[0],
        "test_end": pred_dates[-1],
        "n_train_obs": 365,
        "n_test_obs": n,
        "forecast_horizon": timedelta(days=n),
    }

    results = {
        wf_id: {
            "wflow_id": wf_id,
            "folds": [
                {
                    "fold_idx": 0,
                    "vintage_info": vintage_info,
                    "predictions": predictions,
                    "metrics": metrics,
                }
            ],
        }
    }
    return BacktestResults(results)


class TestBoundaryDays:
    """Test exact boundary values to verify horizon bucketing logic.

    Bucketing formula: calendar month difference, capped at min 1.
    months_ahead = max((pred.year - vint.year)*12 + (pred.month - vint.month), 1)
    """

    @pytest.mark.parametrize(
        "days_offset,expected_label",
        [
            (30, "1M ahead"),  # 2023-01-31: month diff = 0, max(0,1) = 1
            (31, "1M ahead"),  # 2023-02-01: month diff = 1, max(1,1) = 1
            (60, "2M ahead"),  # 2023-03-02: month diff = 2, max(2,1) = 2
            (61, "2M ahead"),  # 2023-03-03: month diff = 2, max(2,1) = 2
            (90, "3M ahead"),  # 2023-04-01: month diff = 3, max(3,1) = 3
            (91, "3M ahead"),  # 2023-04-02: month diff = 3, max(3,1) = 3
        ],
    )
    def test_boundary_days(self, days_offset, expected_label):
        """Horizon bucket transitions occur at the correct day boundaries."""
        vintage = pd.Timestamp("2023-01-01")
        pred_date = vintage + timedelta(days=days_offset)
        br = _make_backtest_results(vintage, [pred_date])
        preds = br.collect_predictions_by_horizon()
        assert preds["relative_horizon"].iloc[0] == expected_label


class TestSameDateAsVintage:
    """Test when prediction date equals the vintage date (0 days difference)."""

    def test_same_date_as_vintage(self):
        """A prediction on the vintage date itself is bucketed as 1M ahead."""
        vintage = pd.Timestamp("2023-06-15")
        br = _make_backtest_results(vintage, [vintage])
        preds = br.collect_predictions_by_horizon()
        # month diff=0, max(0,1)=1 -> "1M ahead"
        assert len(preds) == 1
        assert preds["relative_horizon"].iloc[0] == "1M ahead"


class TestSingleHorizonWindow:
    """Test with all predictions within a single month (1M ahead)."""

    def test_single_horizon_window(self):
        """When all predictions fall within 30 days, only '1M ahead' appears."""
        vintage = pd.Timestamp("2023-01-01")
        pred_dates = pd.date_range(vintage + timedelta(days=1), periods=30, freq="D")
        br = _make_backtest_results(vintage, pred_dates)
        preds = br.collect_predictions_by_horizon()
        horizons = preds["relative_horizon"].unique()
        assert list(horizons) == ["1M ahead"]


class TestHorizonLabelsReadable:
    """Test that labels follow the 'NM ahead' human-readable format."""

    def test_horizon_labels_readable(self, backtest_results):
        """All horizon labels match the pattern '<int>M ahead'."""
        import re

        preds = backtest_results.collect_predictions_by_horizon()
        pattern = re.compile(r"^\d+M ahead$")
        for label in preds["relative_horizon"].unique():
            assert pattern.match(label), f"Label '{label}' does not match '<int>M ahead' format"


class TestPlotVintageCvFoldsReturnsFigure:
    """Test that plot_vintage_cv_folds returns a plotly Figure."""

    def test_plot_vintage_cv_folds_returns_figure(self):
        """plot_vintage_cv_folds returns a plotly Figure when given a VintageCV."""
        import plotly.graph_objects as go
        from py_backtest import VintageCV
        from py_backtest.visualizations.backtest_plots import plot_vintage_cv_folds

        # Build a small vintage dataset
        dates = pd.date_range("2020-01-01", periods=36, freq="MS")
        rows = []
        for as_of in dates:
            for obs_date in dates[dates <= as_of]:
                rows.append(
                    {
                        "as_of_date": as_of,
                        "date": obs_date,
                        "target": np.random.randn(),
                    }
                )
        data = pd.DataFrame(rows)

        vcv = VintageCV(
            data=data,
            as_of_col="as_of_date",
            date_col="date",
            initial="12 months",
            assess="6 months",
            skip="6 months",
        )

        fig = plot_vintage_cv_folds(vcv, target_col="target", show=False)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


class TestPlotVintageCvFoldsNonDefaultDateColumn:
    """Regression test: plot_vintage_cv_folds must not hardcode the literal
    column name "date" for the x-axis -- it has to use the fold's actual
    observation-date column (VintageRSplit.split.date_col), since
    VintageCV's date_column is caller-supplied and routinely something
    other than "date" (e.g. "obs_date")."""

    def test_plot_vintage_cv_folds_non_default_date_column(self):
        """plot_vintage_cv_folds succeeds when date_column != 'date'."""
        import plotly.graph_objects as go
        from py_backtest import VintageCV
        from py_backtest.visualizations.backtest_plots import plot_vintage_cv_folds

        dates = pd.date_range("2020-01-01", periods=36, freq="MS")
        rows = []
        for as_of in dates:
            for obs_date in dates[dates <= as_of]:
                rows.append(
                    {
                        "as_of_date": as_of,
                        "obs_date": obs_date,
                        "target": np.random.randn(),
                    }
                )
        data = pd.DataFrame(rows)

        vcv = VintageCV(
            data=data,
            as_of_col="as_of_date",
            date_column="obs_date",
            initial="12 months",
            assess="6 months",
            skip="6 months",
        )

        # Prior to the fix this raised KeyError: 'date' because the plot
        # function hardcoded x=train["date"] / x=test["date"].
        fig = plot_vintage_cv_folds(vcv, target_col="target", show=False)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

        # The actual observation-date column ("obs_date") must be the
        # x-axis data, not silently empty/missing.
        train_trace = fig.data[0]
        assert len(train_trace.x) > 0


class TestComputeHorizonMetricsEmptyWorkflow:
    """Test compute_horizon_metrics with no prediction data."""

    def test_compute_horizon_metrics_empty_workflow(self):
        """When predictions are empty, compute_horizon_metrics returns an empty DataFrame."""
        # Build a BacktestResults with folds that have no 'predictions' key
        results = {
            "wf_empty": {
                "wflow_id": "wf_empty",
                "folds": [
                    {
                        "fold_idx": 0,
                        "vintage_info": {
                            "vintage_date": pd.Timestamp("2023-01-01"),
                            "training_start": pd.Timestamp("2022-01-01"),
                            "training_end": pd.Timestamp("2023-01-01"),
                            "test_start": pd.Timestamp("2023-01-02"),
                            "test_end": pd.Timestamp("2023-04-01"),
                            "n_train_obs": 365,
                            "n_test_obs": 0,
                            "forecast_horizon": timedelta(days=90),
                        },
                        "metrics": pd.DataFrame(
                            {
                                "metric": ["rmse"],
                                "value": [0.0],
                            }
                        ),
                        # No 'predictions' key
                    }
                ],
            }
        }
        br = BacktestResults(results)
        hm = br.compute_horizon_metrics()
        assert isinstance(hm, pd.DataFrame)
        assert len(hm) == 0
        expected_cols = {"wflow_id", "relative_horizon", "metric", "value"}
        assert expected_cols == set(hm.columns)


class TestMissingVintageDateInFold:
    """Test behavior when vintage_date is missing from vintage_info."""

    def test_missing_vintage_date_raises_key_error(self):
        """collect_predictions_by_horizon raises KeyError when vintage_date is absent."""
        results = {
            "wf_bad": {
                "wflow_id": "wf_bad",
                "folds": [
                    {
                        "fold_idx": 0,
                        "vintage_info": {
                            # vintage_date intentionally omitted
                            "training_start": pd.Timestamp("2022-01-01"),
                            "training_end": pd.Timestamp("2023-01-01"),
                            "test_start": pd.Timestamp("2023-01-02"),
                            "test_end": pd.Timestamp("2023-04-01"),
                            "n_train_obs": 365,
                            "n_test_obs": 10,
                            "forecast_horizon": timedelta(days=90),
                        },
                        "predictions": pd.DataFrame(
                            {
                                "date": pd.date_range("2023-01-02", periods=10, freq="D"),
                                ".pred": np.random.randn(10),
                                "actual": np.random.randn(10),
                                "residual": np.random.randn(10),
                            }
                        ),
                        "metrics": pd.DataFrame(
                            {
                                "metric": ["rmse"],
                                "value": [1.0],
                            }
                        ),
                    }
                ],
            }
        }
        br = BacktestResults(results)
        with pytest.raises(KeyError):
            br.collect_predictions_by_horizon()
