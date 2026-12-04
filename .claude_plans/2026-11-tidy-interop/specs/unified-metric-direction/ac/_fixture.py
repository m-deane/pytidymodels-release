"""Shared fixtures for the unified metric-direction acceptance checks.

'good' has r_squared 0.9 and 'bad' has -1.0 in every group and vintage, so any
direction-correct ranking puts 'good' first.
"""
import pandas as pd

from py_backtest.backtest_results import BacktestResults
from py_backtest.backtest_results_grouped import BacktestResultsGrouped

VINTAGES = pd.date_range("2023-01-01", periods=6, freq="MS")


def _fold(value, vintage):
    return {"metrics": pd.DataFrame({"metric": ["r_squared"], "value": [value]}),
            "vintage_info": {"vintage_date": vintage, "n_test_obs": 10, "forecast_horizon": pd.Timedelta(days=30)}}


def grouped():
    res = {}
    for wf, by_group in {"good": {"A": 0.9, "B": 0.8}, "bad": {"A": -1.0, "B": -0.5}}.items():
        res[wf] = {"groups": {g: {"folds": [_fold(v, d) for d in VINTAGES]} for g, v in by_group.items()}}
    return BacktestResultsGrouped(res, group_col="group", groups=["A", "B"])


def ungrouped(series=None):
    series = series or {"good": [0.9] * 6, "bad": [-1.0] * 6}
    return BacktestResults({wf: {"folds": [_fold(v, d) for v, d in zip(vals, VINTAGES)]}
                            for wf, vals in series.items()})
