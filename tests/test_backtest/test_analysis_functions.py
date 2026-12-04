"""py_backtest.analysis functions delegate to BacktestResults.analyze_* and return long frames."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import py_backtest.analysis as analysis
from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse


@pytest.fixture(scope="module")
def vintage_and_results():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    rows = []
    for d in dates:
        x = rng.normal()
        for lag in (7, 14):
            rows.append(
                {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "x": x + 0.01 * lag,
                    "y": 2.0 * x + rng.normal(0, 0.1),
                }
            )
    data = pd.DataFrame(rows)
    cv = VintageCV(
        data,
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="y",
        future_predictors="persistence",
    )
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x"], models=[linear_reg()])
    results = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))
    assert results.results
    return data, results


def test_all_exports():
    assert sorted(analysis.__all__) == ["forecast_horizon", "revision_magnitude", "vintage_drift"]


def test_vintage_drift_matches_method(vintage_and_results):
    _, res = vintage_and_results
    wide = res.analyze_vintage_drift("rmse")
    long = analysis.vintage_drift(res, "rmse")
    assert set(long["metric"]) == {"rmse", "rmse_drift_from_start", "rmse_drift_pct"}
    for col, label in (
        ("metric_value", "rmse"),
        ("drift_from_start", "rmse_drift_from_start"),
        ("drift_pct", "rmse_drift_pct"),
    ):
        got = long[long["metric"] == label]["value"].to_numpy(float)
        np.testing.assert_allclose(got, wide[col].to_numpy(float), equal_nan=True)


def test_forecast_horizon_matches_method(vintage_and_results):
    _, res = vintage_and_results
    wide = res.analyze_forecast_horizon("mae")
    long = analysis.forecast_horizon(res, "mae")
    assert list(long.columns) == ["wflow_id", "horizon", "n_folds", "metric", "value"]
    assert set(long["metric"]) == {"mae"}
    np.testing.assert_allclose(long["value"].to_numpy(float), wide["mae"].to_numpy(float))


def test_revision_magnitude_matches_method(vintage_and_results):
    data, res = vintage_and_results
    kw = dict(as_of_col="as_of_date", date_column="date", value_cols=["x"])
    wide = res.analyze_revision_magnitude(vintage_data=data, **kw)
    long = analysis.revision_magnitude(res, data, **kw)
    stats = [
        "first_value",
        "final_value",
        "revision",
        "revision_pct",
        "n_revisions",
        "revision_std",
    ]
    assert set(long["metric"]) == set(stats)
    assert len(long) == len(wide) * len(stats)
    got = long[long["metric"] == "revision"]["value"].to_numpy(float)
    np.testing.assert_allclose(got, wide["revision"].to_numpy(float), equal_nan=True)


def test_unknown_metric_error_propagates(vintage_and_results):
    _, res = vintage_and_results
    with pytest.raises(ValueError, match="not found"):
        analysis.vintage_drift(res, "no_such_metric")


@pytest.mark.parametrize(
    "call",
    [
        lambda: analysis.vintage_drift(object()),
        lambda: analysis.forecast_horizon(object()),
        lambda: analysis.revision_magnitude(object(), pd.DataFrame()),
    ],
)
def test_non_results_object_raises_type_error(call):
    with pytest.raises(TypeError):
        call()
