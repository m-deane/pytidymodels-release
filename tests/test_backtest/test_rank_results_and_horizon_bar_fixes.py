"""
Regression tests for two py_backtest fixes:

1. ``BacktestResults.rank_results(by_vintage=False)`` must compute mean/std/
   n_vintages from per-vintage metrics (previously std was always NaN and
   n_vintages always 1 because metrics were pre-averaged).
2. ``plot_horizon_model_comparison(plot_type="bar")`` must produce non-empty
   bars (previously the reindex list was built from the integer index, so
   every bar trace was empty).
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults

VINTAGES = [
    pd.Timestamp("2023-01-01"),
    pd.Timestamp("2023-02-01"),
    pd.Timestamp("2023-03-01"),
]


@pytest.fixture
def results():
    rng = np.random.default_rng(0)
    out = {}
    for wf_id, scale in [("wf_linear", 3.0), ("wf_boost", 1.0)]:
        folds = []
        for i, vintage_date in enumerate(VINTAGES):
            pred_dates = pd.date_range(vintage_date + timedelta(days=1), periods=90, freq="D")
            actuals = rng.normal(100, 10, 90)
            preds = actuals + rng.normal(0, scale * (i + 1), 90)
            err = actuals - preds
            folds.append(
                {
                    "fold_idx": i,
                    "vintage_info": {
                        "vintage_date": vintage_date,
                        "training_start": vintage_date - timedelta(days=365),
                        "training_end": vintage_date,
                        "test_start": pred_dates[0],
                        "test_end": pred_dates[-1],
                        "n_train_obs": 365,
                        "n_test_obs": 90,
                        "forecast_horizon": timedelta(days=90),
                    },
                    "predictions": pd.DataFrame(
                        {
                            "date": pred_dates,
                            ".pred": preds,
                            "actual": actuals,
                            "residual": err,
                        }
                    ),
                    "metrics": pd.DataFrame(
                        {
                            "metric": ["rmse", "mae"],
                            "value": [
                                float(np.sqrt(np.mean(err**2))),
                                float(np.mean(np.abs(err))),
                            ],
                        }
                    ),
                }
            )
        out[wf_id] = {"wflow_id": wf_id, "folds": folds}
    return BacktestResults(out)


class TestRankResultsAcrossVintages:
    def test_std_and_n_vintages_from_per_vintage_metrics(self, results):
        ranked = results.rank_results("rmse", n=5)

        assert list(ranked.columns) == ["rank", "wflow_id", "mean_rmse", "std_rmse", "n_vintages"]
        assert list(ranked["n_vintages"]) == [3, 3]
        assert ranked["std_rmse"].notna().all()
        assert (ranked["std_rmse"] > 0).all()

        per_vintage = results.collect_metrics(by_vintage=True)
        per_vintage = per_vintage[per_vintage["metric"] == "rmse"]
        expected = per_vintage.groupby("wflow_id")["value"].agg(["mean", "std"])
        for _, row in ranked.iterrows():
            assert row["mean_rmse"] == pytest.approx(expected.loc[row["wflow_id"], "mean"])
            assert row["std_rmse"] == pytest.approx(expected.loc[row["wflow_id"], "std"])

    def test_ranking_order_unchanged(self, results):
        ranked = results.rank_results("rmse", n=5)
        assert list(ranked["rank"]) == [1, 2]
        assert list(ranked["wflow_id"]) == ["wf_boost", "wf_linear"]
        ranked_max = results.rank_results("rmse", n=5, maximize=True)
        assert list(ranked_max["wflow_id"]) == ["wf_linear", "wf_boost"]

    def test_by_vintage_true_unchanged(self, results):
        ranked = results.rank_results("rmse", by_vintage=True, n=1)
        assert list(ranked.columns) == ["rank", "wflow_id", "vintage_date", "rmse"]
        assert len(ranked) == len(VINTAGES)
        assert (ranked["wflow_id"] == "wf_boost").all()


class TestHorizonModelComparisonBar:
    def test_bar_traces_are_populated(self, results):
        pytest.importorskip("plotly")
        from py_backtest.visualizations.backtest_plots import (
            plot_horizon_model_comparison,
        )

        fig = plot_horizon_model_comparison(results, metric="rmse", plot_type="bar")
        hm = results.compute_horizon_metrics(zero_based=False)
        hm = hm[hm["metric"] == "rmse"]

        assert len(fig.data) == 2
        for trace in fig.data:
            assert trace.type == "bar"
            expected = hm[hm["wflow_id"] == trace.name]
            assert len(trace.x) == len(expected) > 0
            assert all(v is not None and np.isfinite(v) for v in trace.y)
            lookup = dict(zip(expected["relative_horizon"], expected["value"]))
            for x, y in zip(trace.x, trace.y):
                assert y == pytest.approx(lookup[x])
            # Horizons are in numeric order
            nums = [int(str(x).split("M")[0]) for x in trace.x]
            assert nums == sorted(nums)
