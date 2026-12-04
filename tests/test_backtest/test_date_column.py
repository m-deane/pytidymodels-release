"""BacktestResults honours the VintageCV observation-date column (spec backtest-date-column)."""

import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults, VintageCV
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse


def _panel(date_name, groups=None):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    rows = []
    for g in groups or [None]:
        for d in dates:
            x, z = rng.normal(), rng.normal()
            y = 2 * x + rng.normal(0.3)
            for r in range(2):
                row = {
                    date_name: d,
                    "as_of": d + pd.DateOffset(months=1 + r),
                    "x": x + 0.01 * r,
                    "z": z,
                    "y": y + 0.05 * r,
                }
                if g is not None:
                    row["region"] = g
                rows.append(row)
    return pd.DataFrame(rows)


def _cv(date_name, groups=None):
    return VintageCV(
        _panel(date_name, groups),
        as_of_col="as_of",
        date_column=date_name,
        initial=24,
        assess=3,
        outcome_col="y",
        future_predictors="persistence",
        group_by="region" if groups else None,
    )


def _backtest(date_name):
    wfs = WorkflowSet.from_cross(preproc=["y ~ x", "y ~ z"], models=[linear_reg()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wfs.fit_backtests(_cv(date_name), metrics=metric_set(rmse), suppress_warnings=True)


@pytest.fixture(scope="module")
def runs():
    return _backtest("date"), _backtest("ds")


def test_date_col_default_and_propagated(runs):
    default, custom = runs
    assert default.date_col == "date"
    assert custom.date_col == "ds"


def test_predictions_by_horizon(runs):
    default, custom = runs
    a = default.collect_predictions_by_horizon()
    b = custom.collect_predictions_by_horizon()
    assert len(a) == len(b) > 0
    assert "ds" in b.columns
    pd.testing.assert_frame_equal(
        a.drop(columns="date").reset_index(drop=True),
        b.drop(columns="ds").reset_index(drop=True),
        check_like=True,
    )


def test_horizon_metrics(runs):
    default, custom = runs
    pd.testing.assert_frame_equal(
        default.compute_horizon_metrics(), custom.compute_horizon_metrics()
    )


def test_diebold_mariano(runs):
    default, custom = runs
    ids = sorted(default.results)
    a = default.diebold_mariano_test(ids[0], ids[1])
    b = custom.diebold_mariano_test(ids[0], ids[1])
    for k in ("statistic", "p_value", "n_obs"):
        assert math.isclose(float(a[k]), float(b[k]), rel_tol=1e-12)


def test_old_pickle_without_date_col_loads_with_default(runs):
    default, _ = runs
    state = dict(default.__dict__)
    del state["date_col"]
    obj = BacktestResults.__new__(BacktestResults)
    obj.__setstate__(state)
    assert obj.date_col == "date"
    assert len(obj.collect_predictions_by_horizon()) > 0


def test_pickle_round_trip_keeps_custom_date_col(runs):
    _, custom = runs
    again = pickle.loads(pickle.dumps(custom))
    assert again.date_col == "ds"


def test_grouped_results_use_date_column():
    wfs = WorkflowSet.from_cross(preproc=["y ~ x"], models=[linear_reg()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wfs.fit_backtests_grouped(
            _cv("ds", groups=["a", "b"]), group_col="region", metrics=metric_set(rmse)
        )
    assert res.date_col == "ds"
    sub = res.get_group_results("a")
    assert sub.date_col == "ds"
    assert "ds" in sub.collect_predictions_by_horizon().columns
