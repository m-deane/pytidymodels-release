"""Docstring and plot-wrapper contracts for py_backtest (A2-05, A2-09, A2-13)."""

import inspect
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from py_backtest import VintageCV, vintage_cv
from py_backtest.backtest_results import BacktestResults
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

PLOT_WRAPPERS = [
    "plot_accuracy_over_time",
    "plot_horizon_comparison",
    "plot_vintage_drift",
    "plot_revision_impact",
]


@pytest.fixture(scope="module")
def results():
    rng = np.random.default_rng(1)
    rows = []
    for d in pd.date_range("2018-01-01", periods=48, freq="MS"):
        x = rng.normal()
        y = 2 * x + rng.normal(0.3)
        for r in range(2):
            rows.append(
                {"date": d, "as_of": d + pd.DateOffset(months=1 + r), "x": x + 0.01 * r, "y": y}
            )
    wfs = WorkflowSet.from_cross(preproc=["y ~ x"], models=[linear_reg()])
    cv = VintageCV(
        pd.DataFrame(rows),
        as_of_col="as_of",
        date_column="date",
        initial=24,
        assess=3,
        outcome_col="y",
        future_predictors="persistence",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wfs.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=True)


def test_analyze_forecast_horizon_docstring_and_columns(results):
    doc = inspect.getdoc(BacktestResults.analyze_forecast_horizon)
    assert "metric_value" not in doc
    assert "collect_predictions_by_horizon" in doc
    out = results.analyze_forecast_horizon("rmse")
    assert {"wflow_id", "horizon", "rmse", "n_folds"} <= set(out.columns)
    assert "metric_value" not in out.columns


def test_horizon_freq_deprecated_but_accepted():
    r = BacktestResults(results={})
    with pytest.warns(DeprecationWarning, match="horizon_freq"):
        r.collect_predictions_by_horizon(horizon_freq="D")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        r.collect_predictions_by_horizon()


def test_horizon_freq_ignored_on_real_results(results):
    base = results.collect_predictions_by_horizon(zero_based=True)
    with pytest.warns(DeprecationWarning):
        other = results.collect_predictions_by_horizon(horizon_freq="D", zero_based=True)
    pd.testing.assert_frame_equal(base, other)


def test_vintage_cv_docstrings_cite_cumulative():
    params = inspect.signature(time_series_cv).parameters
    assert "cumulative" in params and "expanding" not in params
    for obj in (VintageCV.__init__, vintage_cv):
        doc = inspect.getdoc(obj)
        assert "time_series_cv(expanding" not in doc
        assert "time_series_cv(cumulative" in doc


@pytest.mark.parametrize("name", PLOT_WRAPPERS)
def test_wrapper_docstrings_say_plotly(name):
    doc = inspect.getdoc(getattr(BacktestResults, name))
    assert "matplotlib" not in doc.lower()
    assert "savefig" not in doc
    assert "plotly" in doc.lower()


def test_figsize_maps_to_layout(results):
    fig = results.plot_accuracy_over_time(figsize=(3, 3))
    assert isinstance(fig, go.Figure)
    assert (fig.layout.width, fig.layout.height) == (300, 300)
    fig = results.plot_horizon_comparison(figsize=(6, 4))
    assert (fig.layout.width, fig.layout.height) == (600, 400)


def test_default_figsize_keeps_plot_height(results):
    fig = results.plot_accuracy_over_time()
    assert fig.layout.height == 500
    assert fig.layout.width is None
