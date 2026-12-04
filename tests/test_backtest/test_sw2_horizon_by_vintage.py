"""Horizon metrics by vintage, and a warning when every horizon is too short."""

import warnings

import pandas as pd
import pytest

from py_backtest import BacktestResults
from py_yardstick import rmse


def _fold(vintage, date, actual, pred):
    return {
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [abs(actual - pred)]}),
        "predictions": pd.DataFrame(
            {"date": [pd.Timestamp(date)], "actual": [actual], ".pred": [pred]}
        ),
        "vintage_info": {
            "vintage_date": pd.Timestamp(vintage),
            "n_test_obs": 1,
            "forecast_horizon": pd.Timedelta(days=28),
        },
    }


def test_one_prediction_is_scored_per_vintage_and_the_default_warns():
    results = BacktestResults({"wf": {"folds": [_fold("2020-02-01", "2020-03-01", 1.0, 1.5)]}})
    with pytest.warns(UserWarning, match="fewer than 2"):
        pooled = results.compute_horizon_metrics(metrics_list=[rmse])
    assert pooled.empty
    assert list(pooled.columns) == ["wflow_id", "relative_horizon", "metric", "value"]

    by_vintage = results.compute_horizon_metrics(metrics_list=[rmse], by_vintage=True)
    assert len(by_vintage) == 1
    assert by_vintage["value"].iloc[0] == pytest.approx(0.5)
    assert by_vintage["relative_horizon"].iloc[0] == "1M ahead"
    assert by_vintage["vintage_date"].iloc[0] == pd.Timestamp("2020-02-01")


def test_pooled_horizon_keeps_its_rows_when_another_horizon_has_one_prediction():
    """A horizon with two predictions is unchanged. The short one stays out."""
    short = _fold("2020-02-01", "2020-03-01", 1.0, 1.5)
    long = {
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [2.0]}),
        "predictions": pd.DataFrame(
            {
                "date": [pd.Timestamp("2020-04-01"), pd.Timestamp("2020-04-15")],
                "actual": [10.0, 20.0],
                ".pred": [12.0, 18.0],
            }
        ),
        "vintage_info": {
            "vintage_date": pd.Timestamp("2020-02-01"),
            "n_test_obs": 2,
            "forecast_horizon": pd.Timedelta(days=60),
        },
    }
    results = BacktestResults({"wf": {"folds": [short, long]}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pooled = results.compute_horizon_metrics(metrics_list=[rmse])
    assert pooled["relative_horizon"].tolist() == ["2M ahead"]
    assert pooled["value"].iloc[0] == pytest.approx(2.0)
    assert not any("fewer than 2" in str(item.message) for item in caught)
