"""A short backtest must not report a measured degradation of 0%."""

import pandas as pd

from py_backtest import BacktestResults


def _one_vintage():
    fold = {
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [4.0]}),
        "vintage_info": {
            "vintage_date": pd.Timestamp("2020-02-01"),
            "n_test_obs": 3,
            "forecast_horizon": pd.Timedelta(days=28),
        },
    }
    return BacktestResults({"wf": {"folds": [fold]}})


def test_one_vintage_degradation_is_missing():
    monitor = _one_vintage().detect_performance_degradation("rmse", threshold_pct=10, window=3)
    assert monitor["n_total"] == 0
    assert monitor["has_degradation"] is False
    assert monitor["trend"] == "unknown"
    assert monitor["degradation_pct"] is None
    assert monitor["recent_avg"] is None
    assert monitor["historical_avg"] is None
