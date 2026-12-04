"""
Tests verifying that time series recipe steps do NOT leak future data.

Strategy: For time series steps, verify that the value at time t does NOT
depend on observations after time t.
"""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def ts_df():
    """Simple monotonically increasing series for leakage detection."""
    n = 20
    return pd.DataFrame(
        {
            "x": np.arange(1.0, n + 1),  # 1, 2, 3, ..., 20
            "other": np.random.randn(n),
        }
    )


class TestStepRollingNoLeakage:
    """Verify step_rolling with closed='left' excludes current observation."""

    def test_step_rolling_no_leakage(self, ts_df):
        """Value at index t uses only observations before t (not including t)."""
        from py_recipes import recipe

        rec = recipe().step_rolling(["x"], window=3, stats=["mean"], closed="left")
        prepped = rec.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "x_rolling_3_mean"
        assert col in baked.columns

        # For index 3 (x=4), rolling mean with closed='left' should use x[0..2] = (1,2,3)
        # i.e., mean of observations BEFORE index 3
        val_at_3 = baked[col].iloc[3]
        expected = np.mean([1.0, 2.0, 3.0])
        assert (
            abs(val_at_3 - expected) < 1e-10
        ), f"At index 3, rolling mean should be mean(1,2,3)={expected}, got {val_at_3}"

        # At index 4 (x=5): should use x[1..3] = (2,3,4) -- NOT include x[4]=5
        val_at_4 = baked[col].iloc[4]
        expected_4 = np.mean([2.0, 3.0, 4.0])
        assert (
            abs(val_at_4 - expected_4) < 1e-10
        ), f"At index 4, rolling mean should be mean(2,3,4)={expected_4}, got {val_at_4}"

    def test_rolling_closed_left_never_uses_current(self, ts_df):
        """For every row, the rolling value should be strictly less than x (since x is increasing)."""
        from py_recipes import recipe

        rec = recipe().step_rolling(["x"], window=3, stats=["max"], closed="left")
        prepped = rec.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "x_rolling_3_max"
        # After warmup period (first few NaN rows), the rolling max should never
        # equal the current x value if current observation is excluded
        valid = baked.dropna(subset=[col])
        # For an increasing series, max of past values < current value
        assert (
            valid[col] < valid["x"]
        ).all(), "Rolling max with closed='left' should never include current observation"


class TestStepExpandingNoLeakage:
    """Verify step_expanding with exclude_current=True excludes current observation."""

    def test_step_expanding_no_leakage(self, ts_df):
        """Value at index t uses only observations 0..t-1."""
        from py_recipes import recipe

        rec = recipe().step_expanding(["x"], statistics=["mean"], exclude_current=True)
        prepped = rec.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "expanding_x_mean"
        assert col in baked.columns

        # At index 5 (x=6): expanding mean with exclude_current should use x[0..4] = mean(1..5)
        val_at_5 = baked[col].iloc[5]
        expected = np.mean([1.0, 2.0, 3.0, 4.0, 5.0])
        assert (
            abs(val_at_5 - expected) < 1e-10
        ), f"At index 5, expanding mean should be {expected}, got {val_at_5}"

    def test_expanding_exclude_current_never_uses_current(self, ts_df):
        """Expanding max should be strictly less than current for increasing series."""
        from py_recipes import recipe

        rec = recipe().step_expanding(["x"], statistics=["max"], exclude_current=True)
        prepped = rec.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "expanding_x_max"
        valid = baked.dropna(subset=[col])
        # Skip the very first valid row (index 1) where expanding max of [1] = 1 < 2
        assert (
            valid[col] < valid["x"]
        ).all(), "Expanding max with exclude_current=True should never include current"


class TestStepEwmNoLeakage:
    """Verify step_ewm exclude_current prevents data leakage."""

    def test_step_ewm_no_leakage(self, ts_df):
        """With exclude_current=True (default), EWM at index t uses only past values."""
        from py_recipes.steps.timeseries_extended import StepEwm

        step = StepEwm(columns=["x"], span=3, statistics=["mean"], exclude_current=True)
        prepped = step.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "ewm_x_mean_3"
        assert col in baked.columns

        # The first row should be NaN (shifted by 1 due to exclude_current)
        assert pd.isna(baked[col].iloc[0])

        # For increasing series, EWM mean of past values < current value
        valid = baked.dropna(subset=[col])
        assert (
            valid[col] < valid["x"]
        ).all(), (
            "EWM mean with exclude_current=True should be less than current for increasing series"
        )


class TestStepLagNoLeakage:
    """Verify step_lag naturally looks backward."""

    def test_step_lag_no_leakage(self, ts_df):
        """Lag naturally uses past values -- verify shift direction."""
        from py_recipes import recipe

        rec = recipe().step_lag(["x"], lags=[1, 3])
        prepped = rec.prep(ts_df)
        baked = prepped.bake(ts_df)

        # Lag 1 at index 5 should equal x at index 4
        assert baked["x_lag_1"].iloc[5] == ts_df["x"].iloc[4]

        # Lag 3 at index 5 should equal x at index 2
        assert baked["x_lag_3"].iloc[5] == ts_df["x"].iloc[2]

        # Lag 1 at index 0 should be NaN (no past data)
        assert pd.isna(baked["x_lag_1"].iloc[0])


class TestStepLeadIsLeakageByDesign:
    """Verify step_lead uses future values -- this IS intentional leakage."""

    def test_step_lead_uses_future(self, ts_df):
        """step_lead should use future values (intentional for target creation)."""
        from py_recipes.steps.timeseries_extended import StepLead

        step = StepLead(columns=["x"], leads=[1])
        prepped = step.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "lead_x_lead_1"
        # Lead 1 at index 5 should equal x at index 6 (future value)
        assert baked[col].iloc[5] == ts_df["x"].iloc[6]

        # Lead 1 at last index should be NaN (no future data)
        assert pd.isna(baked[col].iloc[-1])

    def test_step_lead_docstring_warns(self):
        """step_lead class should have a warning about data leakage."""
        from py_recipes.steps.timeseries_extended import StepLead

        assert "leakage" in StepLead.__doc__.lower() or "WARNING" in StepLead.__doc__

    def test_step_lead_f021_raises_when_column_missing_at_bake(self, ts_df):
        """F-021: a column present at prep() but missing at bake/forge time
        must raise, not silently skip."""
        from py_recipes.steps.timeseries_extended import StepLead

        step = StepLead(columns=["x"], leads=[1])
        prepped = step.prep(ts_df)
        with pytest.raises(ValueError, match="x"):
            prepped.bake(ts_df.drop(columns=["x"]))


class TestLeakageWhenIncludingCurrent:
    """Verify that including current observation DOES introduce leakage."""

    def test_expanding_include_current_leaks(self, ts_df):
        """With exclude_current=False, expanding stat includes current value."""
        from py_recipes.steps.timeseries_extended import StepExpanding

        step = StepExpanding(
            columns=["x"],
            statistics=["max"],
            exclude_current=False,
        )
        prepped = step.prep(ts_df)
        baked = prepped.bake(ts_df)

        col = "expanding_x_max"
        # With exclude_current=False, expanding max should equal current value
        # for a monotonically increasing series (since current is always the max)
        valid = baked.dropna(subset=[col])
        # After first observation, expanding max == current value for increasing series
        assert (
            valid[col] == valid["x"]
        ).all(), "Expanding max with exclude_current=False should include current observation"

    def test_ewm_include_current_leaks(self, ts_df):
        """With exclude_current=False, EWM includes current value."""
        from py_recipes.steps.timeseries_extended import StepEwm

        step_no_excl = StepEwm(columns=["x"], span=3, statistics=["mean"], exclude_current=False)
        step_excl = StepEwm(columns=["x"], span=3, statistics=["mean"], exclude_current=True)

        prepped_no = step_no_excl.prep(ts_df)
        prepped_yes = step_excl.prep(ts_df)

        baked_no = prepped_no.bake(ts_df)
        baked_yes = prepped_yes.bake(ts_df)

        col = "ewm_x_mean_3"

        # Without exclusion: EWM at index 5 should include x[5]
        # With exclusion: EWM at index 5 should NOT include x[5] (shifted by 1)
        # They should differ
        valid_no = baked_no[col].dropna()
        valid_yes = baked_yes[col].dropna()

        # The two should produce different values (different alignment)
        common_idx = valid_no.index.intersection(valid_yes.index)
        if len(common_idx) > 2:
            assert not np.allclose(
                valid_no.loc[common_idx].values,
                valid_yes.loc[common_idx].values,
            ), "EWM with and without exclude_current should differ"
