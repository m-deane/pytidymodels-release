"""Tests for R-parity plots: plot_prediction, plot_residual_lag1,
plot_residual_boxplot and plot_residual_density. Check traces and data."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_visualize import (
    plot_prediction,
    plot_residual_boxplot,
    plot_residual_density,
    plot_residual_lag1,
)
from py_workflows import workflow
from py_workflowsets.workflow_set_results import WorkflowSetResults


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(3)
    n = 150
    x = np.arange(n, dtype=float)
    z = rng.randn(n)
    y = 2.0 * x + 3 * z + rng.randn(n) * 10
    return pd.DataFrame({"x": x, "z": z, "y": y})


@pytest.fixture(scope="module")
def fits(data):
    train, test = data.iloc[:110], data.iloc[110:]
    out = {}
    for name, f in {"m_x": "y ~ x", "m_xz": "y ~ x + z"}.items():
        wf = workflow().add_formula(f).add_model(linear_reg())
        out[name] = wf.fit(train)
    out["m_x"] = out["m_x"].evaluate(test)
    out["m_xz"] = out["m_xz"].evaluate(test)
    return out


def _outs(fit, split):
    o, _, _ = fit.extract_outputs()
    return o[o["split"] == split]


def test_plot_prediction_scatter_and_diagonal(fits):
    fit = fits["m_x"]
    fig = plot_prediction(fit)
    o = _outs(fit, "train")
    pts = [t for t in fig.data if t.mode == "markers"][0]
    np.testing.assert_allclose(np.asarray(pts.x), o["actuals"].to_numpy())
    np.testing.assert_allclose(np.asarray(pts.y), o["fitted"].to_numpy())
    line = [t for t in fig.data if t.mode == "lines"][0]
    assert list(line.x) == list(line.y)
    assert min(line.x) <= o[["actuals", "fitted"]].min().min()
    assert max(line.x) >= o[["actuals", "fitted"]].max().max()


def test_plot_prediction_split_and_frame(fits):
    fit = fits["m_x"]
    fig_t = plot_prediction(fit, split="test")
    assert len(fig_t.data[0].x) == len(_outs(fit, "test"))
    fig_all = plot_prediction(fit, split="all")
    assert len(fig_all.data[0].x) == len(_outs(fit, "train")) + len(_outs(fit, "test"))
    frame = pd.DataFrame({"truth": [1.0, 2, 3], ".pred": [1.1, 2.2, 2.9]})
    fig = plot_prediction(frame, truth_col="truth", pred_col=".pred")
    assert list(fig.data[0].x) == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        plot_prediction(fit, split="bogus")


def test_plot_residual_lag1_matches_helper(fits):
    from py_yardstick.residual_stats import residual_lag1

    fit = fits["m_x"]
    fig = plot_residual_lag1(fit)
    exp = residual_lag1(_outs(fit, "train")["residuals"].to_numpy())
    pts = [t for t in fig.data if t.mode == "markers"][0]
    np.testing.assert_allclose(np.asarray(pts.x), exp["resid_lag1"].to_numpy())
    np.testing.assert_allclose(np.asarray(pts.y), exp["resid"].to_numpy())
    assert "lag-1" in fig.layout.title.text.lower()


def test_plot_residual_lag1_raw_residuals():
    r = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    fig = plot_residual_lag1(r)
    pts = [t for t in fig.data if t.mode == "markers"][0]
    assert list(pts.x) == [1.0, 4.0] and list(pts.y) == [2.0, 5.0]


def test_boxplot_one_trace_per_model_abs(fits):
    fig = plot_residual_boxplot(fits, split="train")
    assert [t.name for t in fig.data] == ["m_x", "m_xz"]
    for t, name in zip(fig.data, fits):
        np.testing.assert_allclose(
            np.asarray(t.y), np.abs(_outs(fits[name], "train")["residuals"].to_numpy())
        )


def test_density_overlay_traces(fits):
    fig = plot_residual_density(fits, split="train")
    assert [t.name for t in fig.data] == ["m_x", "m_xz"]
    for t in fig.data:
        x, y = np.asarray(t.x), np.asarray(t.y)
        assert len(x) == len(y) > 10 and (y >= 0).all()
        trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid is NumPy >= 2.0 only
        assert trapezoid(y, x) == pytest.approx(1.0, abs=0.05)


def test_list_input_and_names(fits):
    fig = plot_residual_boxplot(list(fits.values()))
    assert len(fig.data) == 2
    assert len({t.name for t in fig.data}) == 2


def test_workflowset_results_input():
    rng = np.random.RandomState(0)
    rows = []
    for wid in ("a", "b"):
        rows.append(pd.DataFrame({"y": rng.randn(20), ".pred": rng.randn(20), "wflow_id": wid}))
    preds = pd.concat(rows, ignore_index=True)

    class _TR:
        def __init__(self, p):
            self.p = p

        def collect_predictions(self):
            return self.p.copy()

    res = WorkflowSetResults(
        results=[
            {
                "wflow_id": w,
                "tune_results": _TR(preds[preds.wflow_id == w].drop(columns="wflow_id")),
            }
            for w in ("a", "b")
        ],
        workflow_set=None,
        metrics=None,
    )
    fig = plot_residual_boxplot(res, truth_col="y")
    assert [t.name for t in fig.data] == ["a", "b"]
    a = preds[preds.wflow_id == "a"]
    np.testing.assert_allclose(np.asarray(fig.data[0].y), np.abs(a["y"] - a[".pred"]).to_numpy())
    with pytest.raises(ValueError):
        plot_residual_density(res)  # truth_col required


def test_errors(fits):
    with pytest.raises(ValueError):
        plot_residual_boxplot({})
    with pytest.raises(ValueError):
        plot_residual_density(fits, split="nope")
