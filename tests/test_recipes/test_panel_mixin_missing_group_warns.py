"""grouped_transform must WARN (not silently degrade) when a requested
group_by column is missing from the data at bake time.

Before this fix, `step_lag(group_by='store_id')` (or any windowed step) on a
frame that lost 'store_id' -- e.g. a feature-selection step dropped it --
silently computed the UNGROUPED result: lags/rolling windows would pull
values across series boundaries with no signal that the leak-safety
guarantee `group_by` exists to provide had silently stopped applying.
"""

import warnings

import pandas as pd
import pytest

from py_recipes.steps._panel_mixin import grouped_transform
from py_recipes.steps.timeseries import StepLag


def test_grouped_transform_warns_when_group_column_missing():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})  # no 'store' column

    with pytest.warns(UserWarning, match="falling back to an UNGROUPED computation"):
        result = grouped_transform(df, "x", lambda s: s.shift(1), group_by="store")

    # Still computes the (now ungrouped) result rather than raising.
    pd.testing.assert_series_equal(result, df["x"].shift(1), check_names=False)


def test_grouped_transform_no_warning_when_group_by_none():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grouped_transform(df, "x", lambda s: s.shift(1), group_by=None)


def test_grouped_transform_no_warning_when_group_column_present():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "store": ["a", "a", "b"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grouped_transform(df, "x", lambda s: s.shift(1), group_by="store")


def test_step_lag_bake_warns_when_group_column_dropped():
    """End-to-end: a step with group_by set, baked on data missing that
    column (e.g. after an upstream column-dropping step), warns."""
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "store": ["a", "a", "b", "b"]})
    prepped = StepLag(columns=["x"], lags=[1], group_by="store").prep(train)

    test_no_store = pd.DataFrame({"x": [5.0, 6.0]})
    with pytest.warns(UserWarning, match="falling back to an UNGROUPED computation"):
        prepped.bake(test_no_store)
