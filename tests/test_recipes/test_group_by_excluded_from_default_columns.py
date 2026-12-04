"""
Regression tests: a numeric group_by identifier column must NOT be selected
into the DEFAULT (columns=None) column set for group_by-aware windowed steps.

Bug: when ``columns=None`` (the default) and ``group_by=`` names a NUMERIC
group id column (e.g. an integer ``store_id``), ``resolve_step_columns``
delegates to ``all_numeric_predictors()`` -- a selector with no awareness of
``group_by`` -- so the id column itself was selected as a "predictor" and got
lagged/rolled/EWM'd/expanding-stat'd/Hampel-filtered/streak-counted right
alongside the real signal columns, polluting the feature space with a
near-constant proxy for group membership (e.g. ``store_id_lag_1``).

``StepStationary`` already excluded group_by column(s) from its default
selection (py_recipes/steps/timeseries_transformations.py); these tests
confirm the six sibling steps now match that behavior via the shared
``resolve_step_columns_excluding_group`` helper
(py_recipes/steps/_panel_mixin.py): StepLag, StepRolling, StepEwm,
StepExpanding, StepHampel, StepCumcountSign.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.timeseries import StepLag, StepRolling
from py_recipes.steps.timeseries_extended import StepEwm, StepExpanding
from py_recipes.steps.hampel import StepHampel
from py_recipes.steps.cumcount_sign import StepCumcountSign


@pytest.fixture
def panel_df():
    """Two stacked series with a NUMERIC group id column (the leak vector)."""
    return pd.DataFrame(
        {
            "store_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "value": [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0],
        }
    )


def _bake(step, df):
    return step.prep(df).bake(df)


def _derived_cols_for(baked_columns, source_cols, group_col):
    """Columns present in baked output but not in the original source columns,
    that reference the group column (i.e. accidental derived features)."""
    new_cols = [c for c in baked_columns if c not in source_cols]
    return [c for c in new_cols if group_col in c]


class TestStepLagExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepLag(columns=None, lags=[1], group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_lag_column(self, panel_df):
        baked = _bake(StepLag(columns=None, lags=[1], group_by="store_id"), panel_df)
        assert "store_id_lag_1" not in baked.columns.tolist()

    def test_explicit_columns_including_group_col_are_honored(self, panel_df):
        """An explicit request for the group column is the caller's deliberate
        choice and must NOT be silently filtered out."""
        step = StepLag(columns=["store_id", "value"], lags=[1], group_by="store_id")
        prepped = step.prep(panel_df)
        assert prepped.columns == ["store_id", "value"]


class TestStepRollingExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepRolling(columns=None, window=2, group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_rolling_column(self, panel_df):
        baked = _bake(StepRolling(columns=None, window=2, group_by="store_id"), panel_df)
        assert not _derived_cols_for(baked.columns.tolist(), panel_df.columns.tolist(), "store_id")


class TestStepEwmExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepEwm(columns=None, span=2, group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_ewm_column(self, panel_df):
        baked = _bake(StepEwm(columns=None, span=2, group_by="store_id"), panel_df)
        assert not _derived_cols_for(baked.columns.tolist(), panel_df.columns.tolist(), "store_id")


class TestStepExpandingExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepExpanding(columns=None, group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_expanding_column(self, panel_df):
        baked = _bake(StepExpanding(columns=None, group_by="store_id"), panel_df)
        assert not _derived_cols_for(baked.columns.tolist(), panel_df.columns.tolist(), "store_id")


class TestStepHampelExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepHampel(columns=None, window=3, group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_hampel_column(self, panel_df):
        baked = _bake(StepHampel(columns=None, window=3, group_by="store_id"), panel_df)
        assert "store_id_hampel_outlier" not in baked.columns.tolist()


class TestStepCumcountSignExcludesGroupCol:
    def test_default_columns_excludes_numeric_group_id(self, panel_df):
        step = StepCumcountSign(columns=None, group_by="store_id")
        prepped = step.prep(panel_df)
        assert "store_id" not in prepped.columns
        assert prepped.columns == ["value"]

    def test_bake_emits_no_group_id_signrun_column(self, panel_df):
        baked = _bake(StepCumcountSign(columns=None, group_by="store_id"), panel_df)
        assert "store_id_signrun" not in baked.columns.tolist()


def test_no_group_by_default_selection_unaffected(panel_df):
    """When group_by is None, the default selector's behavior is untouched
    (there's no group column to exclude)."""
    step = StepLag(columns=None, lags=[1])
    prepped = step.prep(panel_df)
    assert set(prepped.columns) == {"store_id", "value"}


def test_step_lag_recipe_wrapper_excludes_numeric_group_id():
    """End-to-end through the Recipe wrapper with columns omitted (default).

    Uses a genuine multivariate panel (a real predictor `promo` alongside the
    numeric group id `store_id` and outcome `value`) so the assertion isolates
    the group-id exclusion without also tripping the separate univariate
    all_numeric() fallback (resolve_step_columns) -- that fallback runs BEFORE
    group-column exclusion and only fires when all_numeric_predictors() itself
    resolves to zero columns, so it does not fire here (`promo` keeps the
    predictor set non-empty). A formula-only-outcome scenario, where the
    numeric group id is left as the SOLE predictor, degenerates to zero
    columns after group exclusion -- matching StepStationary's own precedent
    of raising ValueError("No columns to transform...") in that same corner
    case (py_recipes/steps/timeseries_transformations.py), not a regression
    introduced here.
    """
    df = pd.DataFrame(
        {
            "store_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "promo": [0, 1, 0, 1, 0, 0, 1, 1],
            "value": [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0],
        }
    )
    rec = recipe("value ~ .").step_lag(lags=[1], group_by="store_id")
    baked = rec.prep(df).bake(df)
    assert "store_id_lag_1" not in baked.columns.tolist()
    assert "promo_lag_1" in baked.columns.tolist()
