"""Tests for step_remove_original_predictors().

Verifies the canonical "lag everything, then keep only the engineered features"
flow: the step drops the ORIGINAL predictor columns while keeping the outcome,
the datetime time-index, group/categorical columns, and every column created by
earlier steps.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import Recipe
from py_recipes.selectors import all_numeric_predictors
from py_recipes.steps.remove import StepRemoveOriginalPredictors


@pytest.fixture
def data():
    n = 40
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "region": (["north", "south"] * (n // 2)),
            "sales": rng.normal(100, 10, n),  # outcome
            "x1": rng.normal(0, 1, n),  # original numeric predictor
            "x2": rng.normal(5, 2, n),  # original numeric predictor
        }
    )


def test_lag_then_remove_originals_keeps_lags_and_outcome(data):
    rec = (
        Recipe("sales ~ .")
        .step_lag(all_numeric_predictors(), lags=[1, 2])
        .step_remove_original_predictors()
    )
    baked = rec.prep(data).bake(data)

    # Lagged features survive.
    assert "x1_lag_1" in baked.columns
    assert "x1_lag_2" in baked.columns
    assert "x2_lag_1" in baked.columns
    # Original numeric predictors are gone.
    assert "x1" not in baked.columns
    assert "x2" not in baked.columns
    # Outcome + time index + group column survive.
    assert "sales" in baked.columns
    assert "date" in baked.columns
    assert "region" in baked.columns


def test_preserves_outcome_even_when_outcome_is_lagged(data):
    # Lag ALL numeric (incl. the outcome) — the autoregressive case.
    from py_recipes.selectors import all_numeric

    rec = Recipe("sales ~ .").step_lag(all_numeric(), lags=[1]).step_remove_original_predictors()
    baked = rec.prep(data).bake(data)

    assert "sales_lag_1" in baked.columns  # autoregressive feature kept
    assert "sales" in baked.columns  # the outcome itself is never removed
    assert "x1" not in baked.columns  # original predictors removed
    assert "x2" not in baked.columns


def test_numeric_only_false_also_removes_categorical_originals(data):
    rec = (
        Recipe("sales ~ .")
        .step_lag(all_numeric_predictors(), lags=[1])
        .step_remove_original_predictors(numeric_only=False)
    )
    baked = rec.prep(data).bake(data)

    # With numeric_only=False the categorical original is removed too...
    assert "region" not in baked.columns
    # ...but the datetime time-index and the outcome are still kept.
    assert "date" in baked.columns
    assert "sales" in baked.columns
    assert "x1" not in baked.columns


def test_keep_overrides_removal(data):
    rec = (
        Recipe("sales ~ .")
        .step_lag(all_numeric_predictors(), lags=[1])
        .step_remove_original_predictors(keep=["x1"])
    )
    baked = rec.prep(data).bake(data)

    assert "x1" in baked.columns  # explicitly kept
    assert "x2" not in baked.columns  # still removed


def test_bake_on_new_data_drops_same_columns(data):
    rec = (
        Recipe("sales ~ .")
        .step_lag(all_numeric_predictors(), lags=[1])
        .step_remove_original_predictors()
    )
    prepared = rec.prep(data)
    new = data.iloc[20:].copy()
    baked = prepared.bake(new)

    assert "x1" not in baked.columns
    assert "x2" not in baked.columns
    assert "x1_lag_1" in baked.columns
    assert "sales" in baked.columns


def test_standalone_use_without_recipe_context_removes_nothing(data):
    # Used directly (no Recipe.prep stamping _original_columns) it is a no-op + warns.
    step = StepRemoveOriginalPredictors()
    with pytest.warns(UserWarning):
        prepared = step.prep(data)
    out = prepared.bake(data)
    pd.testing.assert_frame_equal(out, data)
