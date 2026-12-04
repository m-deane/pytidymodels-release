"""Backtest plots take apply_theme from py_visualize.themes."""

from pathlib import Path

import pandas as pd

from py_backtest import BacktestResults, plot_accuracy_over_time
from py_backtest.visualizations import backtest_plots


def _results():
    fold = {
        "metrics": pd.DataFrame({"metric": ["rmse"], "value": [1.5]}),
        "vintage_info": {
            "vintage_date": pd.Timestamp("2020-02-01"),
            "n_test_obs": 4,
            "forecast_horizon": pd.Timedelta(days=28),
        },
    }
    return BacktestResults({"wf": {"folds": [fold]}})


def test_accuracy_plot_calls_py_visualize_apply_theme(monkeypatch):
    source = Path(backtest_plots.__file__).read_text(encoding="utf-8")
    assert "py_story" not in source
    assert "from py_visualize.themes import apply_theme" in source

    import py_story.visualizations as story_viz
    import py_visualize.themes as viz_themes

    calls = []

    def from_story(*args, **kwargs):
        raise AssertionError("plot imported apply_theme from py_story")

    def from_visualize(fig, theme="emerald_dark", custom_colors=None):
        calls.append(theme)
        return fig

    monkeypatch.setattr(story_viz, "apply_theme", from_story)
    monkeypatch.setattr(viz_themes, "apply_theme", from_visualize)

    fig = plot_accuracy_over_time(_results(), metric="rmse", show=False)
    assert calls == ["emerald_dark"]
    assert fig is not None
