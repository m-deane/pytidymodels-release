"""Pinned numbers for a fixed vintage frame and a fixed result object.

These lock the rows a later edit is not allowed to move. They passed on the
code as it stood before the SW2 behaviour changes.
"""

import numpy as np
import pandas as pd

from py_backtest import BacktestResults, VintageCV, create_vintage_data
from py_yardstick import mae, rmse


def _folds(values):
    start = pd.Timestamp("2020-01-01")
    folds = []
    for i, value in enumerate(values):
        vintage = start + pd.DateOffset(months=i)
        folds.append(
            {
                "metrics": pd.DataFrame({"metric": ["rmse"], "value": [float(value)]}),
                "predictions": pd.DataFrame(
                    {
                        "date": [vintage + pd.DateOffset(months=1)],
                        "actual": [10.0 + i],
                        ".pred": [12.0 + i],
                    }
                ),
                "vintage_info": {
                    "vintage_date": vintage,
                    "n_test_obs": 1,
                    "forecast_horizon": pd.Timedelta(days=28),
                },
            }
        )
    return folds


def test_zero_noise_vintage_training_matches_the_source_series():
    dates = pd.date_range("2020-01-01", periods=8, freq="MS")
    source = pd.DataFrame({"date": dates, "y": np.arange(8, dtype=float), "x": np.ones(8)})
    vintage = create_vintage_data(
        source, date_column="date", n_revisions=2, revision_std=0.0, seed=0
    )
    cv = VintageCV(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial=4,
        assess=1,
        outcome_col="y",
    )
    train = cv[0].training().sort_values("date")
    test = cv[0].testing().sort_values("date")

    assert len(cv) == 4
    assert train["y"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert train["x"].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert test["y"].tolist() == [4.0]
    assert test["x"].isna().all()


def test_two_point_horizon_rmse_and_six_vintage_degradation():
    # Two predictions in the same month-ahead bucket: errors 2 and 2.
    same_month = {
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [2.0]}),
        "predictions": pd.DataFrame(
            {
                "date": [pd.Timestamp("2020-03-01"), pd.Timestamp("2020-03-20")],
                "actual": [10.0, 20.0],
                ".pred": [12.0, 18.0],
            }
        ),
        "vintage_info": {
            "vintage_date": pd.Timestamp("2020-02-01"),
            "n_test_obs": 2,
            "forecast_horizon": pd.Timedelta(days=28),
        },
    }
    horizon = BacktestResults({"wf": {"folds": [same_month]}}).compute_horizon_metrics(
        metrics_list=[rmse, mae]
    )
    rmse_row = horizon[horizon["metric"] == "rmse"]
    mae_row = horizon[horizon["metric"] == "mae"]
    assert rmse_row["relative_horizon"].tolist() == ["1M ahead"]
    assert rmse_row["value"].iloc[0] == 2.0
    assert mae_row["value"].iloc[0] == 2.0

    # Historical mean of [1, 2, 3] is 2. Recent mean of [4, 5, 6] is 5.
    # (5 - 2) / 2 * 100 = 150 for a metric that should be small.
    monitor = BacktestResults(
        {"wf": {"folds": _folds([1, 2, 3, 4, 5, 6])}}
    ).detect_performance_degradation("rmse", threshold_pct=10.0, window=3)
    assert monitor["historical_avg"] == 2.0
    assert monitor["recent_avg"] == 5.0
    assert monitor["degradation_pct"] == 150.0
    assert monitor["has_degradation"] is True
    assert monitor["n_total"] == 1
