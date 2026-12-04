"""Every public plot_* returns a Plotly figure and leaves matplotlib empty.

Runs under the Agg backend. Fixtures are tiny on purpose: one linear fit,
a handful of rows, no dashboard server.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import py_visualize
from py_parsnip import linear_reg
from py_rsample import time_series_cv
from py_visualize.calibration import plot_calibration
from py_workflows import workflow

PUBLIC_PLOTS = [name for name in py_visualize.__all__ if name.startswith("plot_")]


class _Tune:
    def __init__(self, metrics, grid):
        self.metrics = metrics
        self.grid = grid


@pytest.fixture(scope="module")
def tiny_fit():
    rng = np.random.default_rng(0)
    n = 36
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": np.arange(n, dtype=float),
            "y": np.arange(n, dtype=float) + rng.normal(scale=0.4, size=n),
        }
    )
    train, test = frame.iloc[:28], frame.iloc[28:]
    fit = (
        workflow()
        .add_formula("y ~ x")
        .add_model(linear_reg())
        .fit(train)
        .evaluate(test, inplace=True)
    )
    return frame, fit


def _assert_figure(name, fig):
    assert isinstance(fig, go.Figure), name
    assert len(fig.data) >= 1, name


def test_public_plot_gallery(tiny_fit):
    frame, fit = tiny_fit
    plt.close("all")
    rng = np.random.default_rng(1)
    y = frame["y"].to_numpy()
    x = frame["x"].to_numpy()
    binary = (y > np.median(y)).astype(int)
    prob = 1 / (1 + np.exp(-(x - x.mean()) / 8))

    panel = pd.DataFrame(
        {
            "date": list(pd.date_range("2020-01-01", periods=12, freq="D")) * 2,
            "store": ["a"] * 12 + ["b"] * 12,
            "sales": np.concatenate([np.arange(12), np.arange(12) + 3]).astype(float),
        }
    )
    events = frame[["date", "y"]].copy()
    events["holiday"] = [""] * 30 + ["New Year"] * 6
    lagged = pd.DataFrame({"y": np.arange(12, dtype=float), "y_lag_1": [np.nan, *range(11)]})
    quantiles = pd.DataFrame(
        {
            ".pred_q10": y[:12] - 1,
            ".pred_q50": y[:12],
            ".pred_q90": y[:12] + 1,
        }
    )
    tune = _Tune(
        pd.DataFrame(
            {
                "metric": ["rmse"] * 3,
                "value": [1.2, 0.8, 0.9],
                ".config": ["c1", "c2", "c3"],
                "penalty": [0.01, 0.1, 1.0],
            }
        ),
        pd.DataFrame({".config": ["c1", "c2", "c3"], "penalty": [0.01, 0.1, 1.0]}),
    )
    _, _, stats = fit.extract_outputs()
    outputs, _, _ = fit.extract_outputs()
    components = type("Fit", (), {})()
    components.extract_outputs = lambda: (
        outputs.rename(columns={"actuals": "actual", "residuals": "residual"}),
        pd.DataFrame(),
        pd.DataFrame(),
    )

    calls = {
        "plot_forecast": lambda: py_visualize.plot_forecast(fit, prediction_intervals=False),
        "plot_forecast_multi": lambda: py_visualize.plot_forecast_multi([fit]),
        "plot_residuals": lambda: py_visualize.plot_residuals(fit, plot_type="fitted"),
        "plot_acf": lambda: py_visualize.plot_acf(y),
        "plot_pacf": lambda: py_visualize.plot_pacf(y, max_lags=10),
        "plot_quantile_scatter": lambda: py_visualize.plot_quantile_scatter(frame, "x", "y"),
        "plot_model_comparison": lambda: py_visualize.plot_model_comparison(
            [stats], model_names=["linear"], metrics=["rmse"]
        ),
        "plot_tune_results": lambda: py_visualize.plot_tune_results(tune, metric="rmse"),
        "plot_decomposition": lambda: py_visualize.plot_decomposition(
            frame, value_col="y", date_col="date", period=7, method="classical"
        ),
        "plot_forecast_components": lambda: py_visualize.plot_forecast_components(components),
        "plot_correlation": lambda: py_visualize.plot_correlation(frame[["x", "y"]]),
        "plot_correlation_pairs": lambda: py_visualize.plot_correlation_pairs(frame[["x", "y"]]),
        "plot_panel_eda": lambda: py_visualize.plot_panel_eda(
            panel, date_col="date", target_col="sales", group_col="store"
        ),
        "plot_panel_acf": lambda: py_visualize.plot_panel_acf(
            panel, date_col="date", target_col="sales", group_col="store", max_lags=4
        ),
        "plot_series_with_events": lambda: py_visualize.plot_series_with_events(
            events, date_col="date", value_col="y", event_columns="holiday"
        ),
        "plot_lag_coverage": lambda: py_visualize.plot_lag_coverage(lagged),
        "plot_cv_splits": lambda: py_visualize.plot_cv_splits(
            time_series_cv(frame, date_column="date", initial=20, assess=8, slice_limit=2),
            target_col="y",
            date_col="date",
        ),
        "plot_rec": lambda: py_visualize.plot_rec(y, x),
        "plot_rroc": lambda: py_visualize.plot_rroc(y, x),
        "plot_halfnormal": lambda: py_visualize.plot_halfnormal(rng.normal(size=40), seed=1),
        "plot_pr": lambda: py_visualize.plot_pr(binary, prob),
        "plot_gain": lambda: py_visualize.plot_gain(binary, prob, n_bins=5),
        "plot_lift": lambda: py_visualize.plot_lift(binary, prob),
        "plot_ecdf_residuals": lambda: py_visualize.plot_ecdf_residuals(rng.normal(size=40)),
        "plot_influence": lambda: py_visualize.plot_influence(fit),
        "plot_prediction": lambda: py_visualize.plot_prediction(fit),
        "plot_residual_lag1": lambda: py_visualize.plot_residual_lag1(fit),
        "plot_residual_boxplot": lambda: py_visualize.plot_residual_boxplot(fit),
        "plot_residual_density": lambda: py_visualize.plot_residual_density(fit),
        "plot_calibration": lambda: plot_calibration(y[:12], quantiles, plot_type="reliability"),
    }

    missing = sorted(set(PUBLIC_PLOTS) - set(calls))
    assert missing == [], missing

    for name in [*PUBLIC_PLOTS, "plot_calibration"]:
        _assert_figure(name, calls[name]())

    assert plt.get_fignums() == []
