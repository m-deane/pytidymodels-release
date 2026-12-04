"""
Panel-awareness tests for windowed time series recipe steps (FIX-3 / F-079).

Windowed steps (lag, diff, pct_change, rolling, ewm, expanding, lead, stationary)
previously leaked across series boundaries on PANEL data (multiple series stacked
in one DataFrame). With ``group_by`` set, each series' window must reset at its
boundary so the FIRST row of each group's engineered feature is NaN -- proving
the operation did not pull the previous group's tail.

These tests exercise the Step/PreparedStep dataclasses directly via prep()/bake()
so the new ``group_by`` parameter is tested regardless of recipe-wrapper plumbing.
Strategy mirrors tests/test_recipes/test_ts_leakage_verification.py.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.timeseries import (
    StepLag,
    StepDiff,
    StepPctChange,
    StepRolling,
)
from py_recipes.steps.timeseries_extended import (
    StepLead,
    StepEwm,
    StepExpanding,
)
from py_recipes.steps.timeseries_transformations import StepStationary


@pytest.fixture
def panel_df():
    """Two stacked series ('A' then 'B'), each a short increasing run.

    Group A: x = 1..6   (index 0..5)
    Group B: x = 11..16 (index 6..11)

    With a single-series (non-panel) window these would bleed across the A->B
    boundary at index 6. With group_by='group_id' the window must reset, so the
    first row of group B (index 6) is NaN for any backward-looking feature.
    """
    a = np.arange(1.0, 7.0)  # 1,2,3,4,5,6
    b = np.arange(11.0, 17.0)  # 11,12,13,14,15,16
    return pd.DataFrame(
        {
            "group_id": ["A"] * 6 + ["B"] * 6,
            "x": np.concatenate([a, b]),
        }
    )


def _group_b_first_pos(df):
    """Integer position of the first row of group 'B'."""
    return int(np.flatnonzero((df["group_id"] == "B").to_numpy())[0])


def _bake(step, df):
    return step.prep(df).bake(df)


# ---------------------------------------------------------------------------
# StepLag
# ---------------------------------------------------------------------------
class TestStepLagPanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(StepLag(columns=["x"], lags=[1], group_by="group_id"), panel_df)
        col = "x_lag_1"
        b0 = _group_b_first_pos(panel_df)

        # First row of EACH group must be NaN (window reset at boundary).
        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; lag pulled previous group's tail"
        # Within group B, lag_1 of x=12 (index b0+1) should be 11 (B's own past),
        # NOT 6 (A's tail).
        assert baked[col].iloc[b0 + 1] == 11.0

    def test_group_by_none_matches_cross_boundary_baseline(self, panel_df):
        """group_by=None reproduces the old single-series (leaky) behavior."""
        baked = _bake(StepLag(columns=["x"], lags=[1], group_by=None), panel_df)
        col = "x_lag_1"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].shift(1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # The first row of group B is NOT NaN in the leaky baseline: it equals A's tail.
        assert baked[col].iloc[b0] == 6.0


# ---------------------------------------------------------------------------
# StepDiff
# ---------------------------------------------------------------------------
class TestStepDiffPanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(StepDiff(columns=["x"], lag=1, group_by="group_id"), panel_df)
        col = "x_diff_lag_1"
        b0 = _group_b_first_pos(panel_df)

        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; diff crossed group boundary"
        # Within group B the diff is the within-series step (+1), not 12-6=6.
        assert baked[col].iloc[b0 + 1] == 1.0

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(StepDiff(columns=["x"], lag=1, group_by=None), panel_df)
        col = "x_diff_lag_1"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].diff(periods=1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: B's first row crosses the boundary => 11 - 6 = 5.
        assert baked[col].iloc[b0] == 5.0


# ---------------------------------------------------------------------------
# StepPctChange
# ---------------------------------------------------------------------------
class TestStepPctChangePanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(StepPctChange(columns=["x"], periods=1, group_by="group_id"), panel_df)
        col = "x_pct_change_1"
        b0 = _group_b_first_pos(panel_df)

        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; pct_change crossed boundary"

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(StepPctChange(columns=["x"], periods=1, group_by=None), panel_df)
        col = "x_pct_change_1"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].pct_change(periods=1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: B's first row is (11-6)/6, finite and not NaN.
        assert not pd.isna(baked[col].iloc[b0])


# ---------------------------------------------------------------------------
# StepRolling  (closed='left' integer window => internal shift(1))
# ---------------------------------------------------------------------------
class TestStepRollingPanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(
            StepRolling(
                columns=["x"],
                window=2,
                stats=["mean"],
                closed="left",
                group_by="group_id",
            ),
            panel_df,
        )
        col = "x_rolling_2_mean"
        b0 = _group_b_first_pos(panel_df)

        # closed='left' excludes current, and the window resets per group, so the
        # first row of each group is NaN.
        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; rolling window crossed boundary"
        # For an increasing series the within-group rolling-left max/mean must be
        # strictly below the current value (never includes the current or other
        # group's rows).
        valid = baked.dropna(subset=[col])
        assert (valid[col] < valid["x"]).all()

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(
            StepRolling(columns=["x"], window=2, stats=["mean"], closed="left", group_by=None),
            panel_df,
        )
        col = "x_rolling_2_mean"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].rolling(window=2).mean().shift(1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: B's first row uses A's tail (mean of 5,6) and is not NaN.
        assert baked[col].iloc[b0] == np.mean([5.0, 6.0])


# ---------------------------------------------------------------------------
# StepEwm  (exclude_current=True => internal shift(1))
# ---------------------------------------------------------------------------
class TestStepEwmPanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(
            StepEwm(
                columns=["x"],
                span=3,
                statistics=["mean"],
                exclude_current=True,
                group_by="group_id",
            ),
            panel_df,
        )
        col = "ewm_x_mean_3"
        b0 = _group_b_first_pos(panel_df)

        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; EWM crossed group boundary"

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(
            StepEwm(
                columns=["x"],
                span=3,
                statistics=["mean"],
                exclude_current=True,
                group_by=None,
            ),
            panel_df,
        )
        col = "ewm_x_mean_3"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].ewm(span=3).mean().shift(1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: B's first row is the (shifted) running EWM and not NaN.
        assert not pd.isna(baked[col].iloc[b0])


# ---------------------------------------------------------------------------
# StepExpanding  (exclude_current=True => internal shift(1))
# ---------------------------------------------------------------------------
class TestStepExpandingPanel:
    def test_grouped_first_row_of_group_is_nan(self, panel_df):
        baked = _bake(
            StepExpanding(
                columns=["x"],
                statistics=["mean"],
                exclude_current=True,
                group_by="group_id",
            ),
            panel_df,
        )
        col = "expanding_x_mean"
        b0 = _group_b_first_pos(panel_df)

        assert pd.isna(baked[col].iloc[0])
        assert pd.isna(
            baked[col].iloc[b0]
        ), "First row of group B should be NaN; expanding window crossed boundary"
        # Second row of group B: expanding mean (exclude current) over B's history
        # so far = mean([11]) = 11, NOT a value contaminated by group A.
        assert baked[col].iloc[b0 + 1] == 11.0

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(
            StepExpanding(
                columns=["x"],
                statistics=["mean"],
                exclude_current=True,
                group_by=None,
            ),
            panel_df,
        )
        col = "expanding_x_mean"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].expanding(min_periods=1).mean().shift(1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: B's second row mixes A and B history (cumulative mean of
        # 1..6 plus 11), so it is NOT 11.
        assert baked[col].iloc[b0 + 1] != 11.0


# ---------------------------------------------------------------------------
# StepLead  (negative shift => look ahead; last row of each group must be NaN)
# ---------------------------------------------------------------------------
class TestStepLeadPanel:
    def test_grouped_last_row_of_group_is_nan(self, panel_df):
        baked = _bake(StepLead(columns=["x"], leads=[1], group_by="group_id"), panel_df)
        col = "lead_x_lead_1"
        b0 = _group_b_first_pos(panel_df)

        # lead looks ahead, so the LAST row of group A (index b0-1) must be NaN
        # (cannot borrow group B's first value) and the last overall row is NaN.
        assert pd.isna(
            baked[col].iloc[b0 - 1]
        ), "Last row of group A should be NaN; lead pulled next group's head"
        assert pd.isna(baked[col].iloc[-1])
        # Within group A the lead is the next within-series value (+1), not B's head.
        assert baked[col].iloc[0] == 2.0

    def test_group_by_none_matches_baseline(self, panel_df):
        baked = _bake(StepLead(columns=["x"], leads=[1], group_by=None), panel_df)
        col = "lead_x_lead_1"
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].shift(-1)
        pd.testing.assert_series_equal(
            baked[col].reset_index(drop=True),
            expected.rename(col).reset_index(drop=True),
        )
        # Leaky baseline: last row of group A borrows group B's first value (11).
        assert baked[col].iloc[b0 - 1] == 11.0


# ---------------------------------------------------------------------------
# StepStationary (in-place differencing within each series)
# ---------------------------------------------------------------------------
class TestStepStationaryPanel:
    def test_grouped_regular_diff_first_row_of_group_is_nan(self, panel_df):
        """Regular differencing resets per group when group_by is set.

        suffix=None exercises the legacy in-place overwrite path.
        """
        step = StepStationary(columns=["x"], max_diff=1, group_by="group_id", suffix=None)
        prepared = step.prep(panel_df)
        # Force a deterministic, non-zero differencing order (avoid depending on
        # the stationarity test outcome for this tiny synthetic series).
        prepared._diff_orders["x"] = 1
        prepared._seasonal_diff_applied["x"] = False
        baked = prepared.bake(panel_df)
        b0 = _group_b_first_pos(panel_df)

        assert pd.isna(baked["x"].iloc[0])
        assert pd.isna(
            baked["x"].iloc[b0]
        ), "First row of group B should be NaN; in-place diff crossed boundary"
        # Within group B the diff is +1, not the cross-boundary 11-6=5.
        assert baked["x"].iloc[b0 + 1] == 1.0

    def test_grouped_seasonal_diff_resets_per_group(self, panel_df):
        """Seasonal differencing (period=2) resets per group."""
        step = StepStationary(
            columns=["x"],
            max_diff=1,
            seasonal_diff=True,
            seasonal_period=2,
            group_by="group_id",
            suffix=None,
        )
        prepared = step.prep(panel_df)
        prepared._diff_orders["x"] = 0  # only seasonal diff, no extra regular diff
        prepared._seasonal_diff_applied["x"] = True
        baked = prepared.bake(panel_df)
        b0 = _group_b_first_pos(panel_df)

        # period-2 seasonal diff: first 2 rows of EACH group are NaN.
        assert pd.isna(baked["x"].iloc[0])
        assert pd.isna(baked["x"].iloc[1])
        assert pd.isna(baked["x"].iloc[b0])
        assert pd.isna(
            baked["x"].iloc[b0 + 1]
        ), "First two rows of group B should be NaN under per-group seasonal diff"

    def test_group_by_none_matches_baseline(self, panel_df):
        step = StepStationary(columns=["x"], max_diff=1, group_by=None, suffix=None)
        prepared = step.prep(panel_df)
        prepared._diff_orders["x"] = 1
        prepared._seasonal_diff_applied["x"] = False
        baked = prepared.bake(panel_df)
        b0 = _group_b_first_pos(panel_df)

        expected = panel_df["x"].diff()
        pd.testing.assert_series_equal(
            baked["x"].reset_index(drop=True),
            expected.rename("x").reset_index(drop=True),
        )
        # Leaky baseline: B's first row crosses the boundary (11 - 6 = 5).
        assert baked["x"].iloc[b0] == 5.0
