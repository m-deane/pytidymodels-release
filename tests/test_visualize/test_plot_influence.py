"""plot_influence: leverage vs studentized residual bubble plot."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from py_parsnip import glm, linear_reg
from py_visualize.influence import plot_influence


@pytest.fixture
def planted():
    rng = np.random.default_rng(3)
    n = 60
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 1 + df["x1"] - df["x2"] + rng.normal(scale=0.4, size=n)
    df.loc[n] = {"x1": 7.0, "x2": 0.0, "y": -9.0}
    return df


def test_plot_influence_returns_figure(planted):
    fit = linear_reg().set_engine("statsmodels").fit(planted, "y ~ x1 + x2")
    fig = plot_influence(fit)
    assert isinstance(fig, go.Figure)
    scatter = [t for t in fig.data if isinstance(t, go.Scatter) and t.mode == "markers"]
    n_points = sum(len(t.x) for t in scatter)
    assert n_points == len(planted)
    outputs = fit.extract_outputs()[0]
    xs = np.concatenate([np.asarray(t.x, dtype=float) for t in scatter])
    np.testing.assert_allclose(np.sort(xs), np.sort(outputs["leverage"].to_numpy()))
    # Flagged trace contains the planted point
    flagged = [t for t in scatter if t.name and "flagged" in t.name.lower()]
    assert flagged and float(max(flagged[0].x)) == pytest.approx(outputs["leverage"].max())
    assert fig.layout.xaxis.title.text.lower().startswith("leverage")


def test_plot_influence_from_outputs_sklearn_and_glm(planted):
    for spec in [linear_reg(), glm(family="gaussian")]:
        fit = spec.fit(planted, "y ~ x1 + x2")
        fig = plot_influence(fit.extract_outputs()[0], title="Influence")
        assert isinstance(fig, go.Figure)
        assert fig.layout.title.text == "Influence"


def test_plot_influence_ignores_test_rows(planted):
    fit = linear_reg().fit(planted.iloc[:50], "y ~ x1 + x2").evaluate(planted.iloc[50:])
    fig = plot_influence(fit)
    scatter = [t for t in fig.data if isinstance(t, go.Scatter) and t.mode == "markers"]
    assert sum(len(t.x) for t in scatter) == 50


def test_plot_influence_rejects_unsupported(planted):
    with pytest.raises(ValueError, match="leverage"):
        plot_influence(pd.DataFrame({"split": ["train"], "actuals": [1.0]}))
