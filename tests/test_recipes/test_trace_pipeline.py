"""
Tests for Recipe.trace_pipeline() and Recipe.plot_trace() -- §3.2
cumulative, step-by-step pipeline visualization.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from py_recipes import Recipe, StepTrace


@pytest.fixture
def ts_data():
    n = 30
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "sales": np.arange(n, dtype=float),
            "price": np.arange(n, dtype=float) * 2.0 + 10.0,
        }
    )


def test_trace_pipeline_returns_baseline_plus_one_per_step(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["price"], window=3)
    trace = rec.trace_pipeline(ts_data)

    assert len(trace) == 3  # baseline + 2 steps
    assert all(isinstance(t, StepTrace) for t in trace)

    assert trace[0].index == -1
    assert trace[0].step_type == "__input__"
    assert trace[1].index == 0
    assert trace[1].step_type == "StepLag"
    assert trace[2].index == 1
    assert trace[2].step_type == "StepRolling"


def test_trace_pipeline_cumulative_column_growth(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["price"], window=3)
    trace = rec.trace_pipeline(ts_data)

    n_columns = [t.n_columns for t in trace]
    # Strictly non-decreasing (each step only adds columns here)
    assert n_columns == sorted(n_columns)
    assert n_columns[0] == 3  # date, sales, price
    assert n_columns[1] == 4  # + sales_lag_1
    assert n_columns[2] == 5  # + price_rolling_3_mean

    assert trace[1].columns_added == ["sales_lag_1"]
    assert trace[2].columns_added == ["price_rolling_3_mean"]
    assert trace[1].columns_removed == []


def test_trace_pipeline_removed_columns_tracked(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rm(["price"])
    trace = rec.trace_pipeline(ts_data)

    assert trace[2].columns_removed == ["price"]
    assert "price" not in trace[2].columns


def test_trace_pipeline_missingness_increases_cumulatively(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_lag(["price"], lags=[5])
    trace = rec.trace_pipeline(ts_data)

    assert trace[0].missingness_pct == 0.0
    assert trace[1].missingness_pct > trace[0].missingness_pct
    assert trace[2].missingness_pct > trace[1].missingness_pct

    assert trace[1].per_column_missingness_pct["sales_lag_1"] == pytest.approx(1 / 30 * 100.0)
    assert trace[2].per_column_missingness_pct["price_lag_5"] == pytest.approx(5 / 30 * 100.0)


def test_trace_pipeline_matches_final_bake_output(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1, 7]).step_naomit()
    trace = rec.trace_pipeline(ts_data)

    prepared = rec.prep(ts_data)
    final = prepared.bake(ts_data)

    last_trace = trace[-1]
    assert last_trace.n_rows == len(final)
    assert set(last_trace.columns) == set(final.columns)


def test_trace_pipeline_baseline_columns_added_is_empty(ts_data):
    """Regression test: the __input__ baseline must not report every input
    column as "added" -- StepTrace.columns_added docstring guarantees this
    is empty for the baseline (index=-1)."""
    rec = Recipe().step_lag(["sales"], lags=[1]).step_naomit()
    trace = rec.trace_pipeline(ts_data)

    baseline = trace[0]
    assert baseline.index == -1
    assert baseline.columns_added == []
    assert baseline.columns_removed == []
    assert set(baseline.columns) == set(ts_data.columns)


def test_trace_pipeline_empty_recipe(ts_data):
    rec = Recipe()
    trace = rec.trace_pipeline(ts_data)
    assert len(trace) == 1
    assert trace[0].index == -1
    assert trace[0].n_rows == len(ts_data)


def test_trace_pipeline_to_dict():
    rec = Recipe().step_lag(["sales"], lags=[1])
    data = pd.DataFrame({"sales": np.arange(10, dtype=float)})
    trace = rec.trace_pipeline(data)
    d = trace[1].to_dict()
    assert d["step_type"] == "StepLag"
    assert "sales_lag_1" in d["columns"]


def test_plot_trace_returns_figure(ts_data):
    import matplotlib.figure

    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["price"], window=3)
    fig = rec.plot_trace(ts_data)

    assert isinstance(fig, matplotlib.figure.Figure)
    axes = fig.axes
    # Primary axis (column count) + twin axis (missingness %)
    assert len(axes) == 2


def test_plot_trace_axis_data_matches_trace(ts_data):
    rec = Recipe().step_lag(["sales"], lags=[1]).step_rolling(["price"], window=3)
    trace = rec.trace_pipeline(ts_data)
    fig = rec.plot_trace(ts_data)

    ax1 = fig.axes[0]
    line = ax1.get_lines()[0]
    plotted_y = list(line.get_ydata())
    expected_y = [t.n_columns for t in trace]
    assert plotted_y == expected_y
