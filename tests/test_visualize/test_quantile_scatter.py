"""plot_quantile_scatter colours by y quantile and can panel by a group."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from py_visualize import plot_quantile_scatter
from py_visualize.themes import THEMES


def _frame():
    return pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "y": [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0],
            "region": ["north", "north", "north", "north", "south", "south", "south", "south"],
        }
    )


def test_default_is_one_panel_of_quantile_traces():
    fig = plot_quantile_scatter(_frame(), "x", "y", n_quantiles=4)
    assert "xaxis2" not in fig.layout
    names = [trace.name for trace in fig.data]
    assert names[0].startswith("Q1")
    assert len(fig.data) == 4
    lowest = list(fig.data[0].y)
    assert max(lowest) <= min(fig.data[-1].y)
    assert fig.layout.paper_bgcolor == THEMES["emerald_dark"]["colors"]["paper"]
    assert plt.get_fignums() == []


def test_group_col_opens_one_panel_per_value():
    fig = plot_quantile_scatter(_frame(), "x", "y", group_col="region", n_quantiles=2)
    titles = [ann.text for ann in fig.layout.annotations]
    assert titles[:2] == ["north", "south"]
    north_x = [x for trace in fig.data if trace.xaxis == "x" for x in trace.x]
    south_x = [x for trace in fig.data if trace.xaxis == "x2" for x in trace.x]
    assert set(north_x) == {1, 2, 3, 4}
    assert set(south_x) == {5, 6, 7, 8}
    assert fig.layout.paper_bgcolor == THEMES["emerald_dark"]["colors"]["paper"]


def test_missing_group_rows_are_left_out():
    frame = _frame()
    frame.loc[0, "region"] = None
    fig = plot_quantile_scatter(frame, "x", "y", group_col="region", n_quantiles=2)
    drawn = [x for trace in fig.data for x in trace.x]
    assert 1 not in drawn


def test_unknown_group_col_raises():
    with pytest.raises(ValueError, match="region"):
        plot_quantile_scatter(_frame().drop(columns=["region"]), "x", "y", group_col="region")
