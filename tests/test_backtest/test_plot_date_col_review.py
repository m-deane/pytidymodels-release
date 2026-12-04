"""plot_forecast_vs_actual must plot observation dates, not vintage dates.

Review 2026-11-08, L1 (PR #488): with ``date_col=None`` the plot took the
first datetime column of ``collect_predictions()``. When a vintage / as-of
datetime column precedes the observation-date column (here ``obs_dt``), the
x-axis showed vintage dates. The plot now prefers ``BacktestResults.date_col``
and never auto-picks a vintage column.

All results come from a real ``WorkflowSet.fit_backtests`` run.
"""

import copy
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from py_backtest import VintageCV, create_vintage_data
from py_backtest.visualizations.backtest_plots import plot_forecast_vs_actual
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet


@pytest.fixture(scope="module")
def obs_dt_results():
    rng = np.random.default_rng(1)
    n = 60
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    x = np.cumsum(rng.normal(size=n))
    y = 2 * x + rng.normal(size=n)
    final = pd.DataFrame({"obs_dt": dates, "x": x, "y": y})
    vintages = create_vintage_data(
        final, date_column="obs_dt", n_revisions=2, revision_lag="1 month", seed=0
    )
    cv = VintageCV(
        vintages,
        as_of_col="as_of_date",
        date_column="obs_dt",
        initial="24 months",
        assess="3 months",
        skip="3 months",
        outcome_col="y",
        future_predictors="persistence",
    )
    wf_set = WorkflowSet.from_workflows([workflow().add_formula("y ~ x").add_model(linear_reg())])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = wf_set.fit_backtests(cv)
    assert not results.errors
    assert results.workflow_ids
    return results


def _with_vintage_first(results):
    """Copy of real results whose fold predictions carry ``vintage_date``
    before ``obs_dt`` (the column order that broke auto-detection)."""
    out = copy.deepcopy(results)
    for wf in out.results.values():
        for fold in wf["folds"]:
            preds = fold["predictions"]
            preds.insert(0, "vintage_date", fold["vintage_info"]["vintage_date"])
    return out


def _x_dates(fig):
    return pd.to_datetime(pd.Series(fig.data[0].x)).reset_index(drop=True)


def test_vintage_column_first_still_plots_observation_dates(obs_dt_results):
    results = _with_vintage_first(obs_dt_results)
    preds = results.collect_predictions()
    first_dt = next(c for c in preds.columns if pd.api.types.is_datetime64_any_dtype(preds[c]))
    assert first_dt == "vintage_date"  # the order that used to break the plot

    wid = results.workflow_ids[0]
    fig = plot_forecast_vs_actual(results, wid)
    xs = _x_dates(fig)
    expected = pd.to_datetime(preds["obs_dt"]).sort_values().reset_index(drop=True)
    assert xs.equals(expected)
    assert fig.layout.xaxis.title.text == "Date"


def test_configured_date_col_is_preferred(obs_dt_results):
    """``BacktestResults.date_col`` (set by fit_backtests after #488) wins over
    any earlier datetime column, including a non-vintage one."""
    results = _with_vintage_first(obs_dt_results)
    for wf in results.results.values():
        for fold in wf["folds"]:
            preds = fold["predictions"]
            # A second, non-vintage datetime column placed first.
            preds.insert(0, "published_dt", preds["obs_dt"] + pd.Timedelta(days=45))
    results.date_col = "obs_dt"

    fig = plot_forecast_vs_actual(results, results.workflow_ids[0])
    expected = (
        pd.to_datetime(results.collect_predictions()["obs_dt"]).sort_values().reset_index(drop=True)
    )
    assert _x_dates(fig).equals(expected)


def test_explicit_date_col_argument_wins(obs_dt_results):
    results = _with_vintage_first(obs_dt_results)
    results.date_col = "obs_dt"
    fig = plot_forecast_vs_actual(results, results.workflow_ids[0], date_col="vintage_date")
    vint = set(pd.to_datetime(results.collect_predictions()["vintage_date"]))
    assert set(_x_dates(fig)) <= vint


def test_no_observation_date_falls_back_to_index_not_vintage(obs_dt_results):
    results = copy.deepcopy(obs_dt_results)
    for wf in results.results.values():
        for fold in wf["folds"]:
            fold["predictions"] = fold["predictions"].drop(columns=["obs_dt"])

    fig = plot_forecast_vs_actual(results, results.workflow_ids[0])
    n = len(results.collect_predictions())
    assert list(fig.data[0].x) == list(range(n))
    assert fig.layout.xaxis.title.text == "Observation Index"


def test_default_obs_dt_order_unchanged(obs_dt_results):
    preds = obs_dt_results.collect_predictions()
    fig = plot_forecast_vs_actual(obs_dt_results, obs_dt_results.workflow_ids[0])
    expected = pd.to_datetime(preds["obs_dt"]).sort_values().reset_index(drop=True)
    assert _x_dates(fig).equals(expected)
