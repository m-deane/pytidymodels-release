"""Tests for py_visualize.curves plots."""

import numpy as np
import plotly.graph_objects as go
import pytest

from py_visualize.curves import (
    plot_ecdf_residuals,
    plot_gain,
    plot_halfnormal,
    plot_lift,
    plot_pr,
    plot_rec,
    plot_rroc,
)
from py_visualize.themes import get_theme_colors


@pytest.fixture
def reg():
    rng = np.random.default_rng(0)
    x = rng.normal(size=150)
    y = 5 + 2 * x + rng.normal(size=150)
    return x, y


@pytest.fixture
def clf():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    p = 1 / (1 + np.exp(-2 * x))
    return rng.binomial(1, p), p


def test_plot_rec_multi_model(reg):
    x, y = reg
    fig = plot_rec(y, {"good": 5 + 2 * x, "mean": np.full_like(y, y.mean())})
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert "AOC" in fig.data[0].name
    assert fig.data[0].line.color == get_theme_colors("emerald_dark")["primary"]


def test_plot_rroc(reg):
    x, y = reg
    fig = plot_rroc(y, 5 + 2 * x, theme="corporate")
    assert isinstance(fig, go.Figure)
    assert fig.data[0].line.color == get_theme_colors("corporate")["primary"]


def test_plot_halfnormal_residuals_and_fit():
    import pandas as pd
    from py_parsnip import linear_reg

    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(size=80)})
    df["y"] = 1 + df["x"] + rng.normal(size=80)
    fig = plot_halfnormal(rng.normal(size=80), seed=1)
    assert isinstance(fig, go.Figure)
    fig2 = plot_halfnormal(linear_reg().fit(df, "y ~ x"), seed=1)
    assert isinstance(fig2, go.Figure)
    assert "studentized" in fig2.data[-1].name


def test_plot_pr(clf):
    y, p = clf
    fig = plot_pr(y, {"m1": p, "noise": np.random.default_rng(3).uniform(size=len(y))})
    assert isinstance(fig, go.Figure)
    assert "AUPRC" in fig.data[0].name


def test_plot_gain_classification_and_regression(clf, reg):
    y, p = clf
    fig = plot_gain(y, p, n_bins=10)
    assert isinstance(fig, go.Figure)
    names = [t.name for t in fig.data]
    assert "random" in names and "perfect" in names
    x, yr = reg
    fig2 = plot_gain(yr - yr.min() + 1, x)
    assert isinstance(fig2, go.Figure)


def test_plot_lift(clf):
    y, p = clf
    fig = plot_lift(y, p)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].y[0] >= 1.0


def test_plot_ecdf_residuals():
    fig = plot_ecdf_residuals(np.random.default_rng(4).normal(size=60))
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
