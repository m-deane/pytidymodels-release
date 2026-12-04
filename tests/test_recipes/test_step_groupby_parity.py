"""
Tests for group_by parity on the Recipe.step_lag / Recipe.step_rolling wrappers
and method passthrough on Recipe.step_vif, plus the estimator coercion on
Recipe.step_select_for_model (G6 / G7 / G8).

The underlying StepLag / StepRolling dataclasses already supported group_by; these
tests confirm the Recipe wrappers now thread it through (mirroring step_hampel),
so panel/series boundaries reset correctly with no cross-series leakage.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


@pytest.fixture
def panel_df():
    """Two stacked series (group a then group b)."""
    return pd.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "sales": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            "y": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


# ---------------------------------------------------------------------------
# G6: step_lag group_by
# ---------------------------------------------------------------------------


def test_step_lag_group_by_resets_per_group(panel_df):
    """Lag resets at the group boundary instead of leaking across series."""
    rec = recipe("y ~ .").step_lag(["sales"], lags=[1], group_by="g")
    baked = rec.prep(panel_df).bake(panel_df)
    lag_col = next(c for c in baked.columns if "lag" in c)
    # First row of group 'b' (index 3) must be NaN — no leak from group 'a'.
    assert pd.isna(baked[lag_col].iloc[3])
    # Within group 'b', the lag of 20 is 10.
    assert baked[lag_col].iloc[4] == 10.0


def test_step_lag_group_by_none_leaks_across_boundary(panel_df):
    """Without group_by, the lag at the boundary carries the prior group's value."""
    rec = recipe("y ~ .").step_lag(["sales"], lags=[1])
    baked = rec.prep(panel_df).bake(panel_df)
    lag_col = next(c for c in baked.columns if "lag" in c)
    # Index 3 lags index 2 (value 3.0) — cross-group, the leaky baseline.
    assert baked[lag_col].iloc[3] == 3.0


# ---------------------------------------------------------------------------
# G6: step_rolling group_by
# ---------------------------------------------------------------------------


def test_step_rolling_group_by_resets_per_group(panel_df):
    """Rolling window resets at the group boundary."""
    rec = recipe("y ~ .").step_rolling(["sales"], window=2, stats=["mean"], group_by="g")
    baked = rec.prep(panel_df).bake(panel_df)
    roll_col = next(c for c in baked.columns if "roll" in c or "mean" in c)
    # Leak-safe (closed='left') + per-group: first row of group b should not
    # incorporate any group-a values. The very first row of group b is NaN.
    assert pd.isna(baked[roll_col].iloc[3])


def test_step_rolling_group_by_accepts_list(panel_df):
    """group_by accepts a list of id columns without error."""
    rec = recipe("y ~ .").step_rolling(["sales"], window=2, stats=["mean"], group_by=["g"])
    baked = rec.prep(panel_df).bake(panel_df)
    assert any("mean" in c or "roll" in c for c in baked.columns)


# ---------------------------------------------------------------------------
# G8: step_vif method passthrough
# ---------------------------------------------------------------------------


def test_step_vif_method_ts_passthrough():
    """method='ts' is forwarded to StepVif (HAC-corrected VIF)."""
    rng = np.random.default_rng(1)
    n = 120
    x1 = np.cumsum(rng.standard_normal(n))
    x2 = x1 + rng.standard_normal(n) * 0.1  # collinear with x1
    x3 = rng.standard_normal(n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": x1 * 2 + rng.standard_normal(n)})

    rec = recipe("y ~ .").step_vif(threshold=5.0, outcome="y", method="ts")
    prepared = rec.prep(df)
    baked = prepared.bake(df)
    # One of the collinear pair (x1/x2) must be dropped; x3 retained.
    kept = [c for c in baked.columns if c != "y"]
    assert "x3" in kept
    assert not ("x1" in kept and "x2" in kept), "one collinear feature must be dropped"


def test_step_vif_method_default_is_standard():
    """The wrapper default keeps method='standard'."""
    from py_recipes.steps.advanced_selection import StepVif

    df = pd.DataFrame({"x1": [1.0, 2, 3, 4], "x2": [2.0, 4, 6, 8], "y": [1.0, 2, 3, 4]})
    rec = recipe("y ~ .").step_vif(threshold=5.0, outcome="y")
    step = rec.steps[-1]
    assert isinstance(step, StepVif)
    assert step.method == "standard"


# ---------------------------------------------------------------------------
# G7: step_select_for_model estimator coercion
# ---------------------------------------------------------------------------


@pytest.fixture
def signal_df():
    rng = np.random.default_rng(2)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 5.0 * x1 + 0.01 * x2 + 0.01 * x3 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def test_select_for_model_default_estimator(signal_df):
    """Default tree path uses the built-in RandomForest and finds x1."""
    rec = recipe("y ~ .").step_select_for_model(outcome="y", model_type="rand_forest", top_n=1)
    baked = rec.prep(signal_df).bake(signal_df)
    assert "x1" in baked.columns
    assert "x2" not in baked.columns and "x3" not in baked.columns


def test_select_for_model_sklearn_estimator(signal_df):
    """A sklearn estimator is accepted and used for the tree path."""
    from sklearn.ensemble import ExtraTreesRegressor

    rec = recipe("y ~ .").step_select_for_model(
        outcome="y",
        model_type="rand_forest",
        top_n=1,
        estimator=ExtraTreesRegressor(n_estimators=30, random_state=0),
    )
    baked = rec.prep(signal_df).bake(signal_df)
    assert "x1" in baked.columns


def test_select_for_model_modelspec_estimator(signal_df):
    """A parsnip ModelSpec is coerced to a sklearn estimator."""
    from py_parsnip import rand_forest

    rec = recipe("y ~ .").step_select_for_model(
        outcome="y", model_type="rand_forest", top_n=1, estimator=rand_forest(trees=40)
    )
    baked = rec.prep(signal_df).bake(signal_df)
    assert "x1" in baked.columns


def test_select_for_model_non_tree_modelspec_raises(signal_df):
    """A non-tree ModelSpec gives a clear, actionable error."""
    from py_parsnip import linear_reg

    rec = recipe("y ~ .").step_select_for_model(
        outcome="y", model_type="rand_forest", top_n=1, estimator=linear_reg()
    )
    with pytest.raises(ValueError, match="cannot coerce ModelSpec"):
        rec.prep(signal_df)


def test_select_for_model_bad_estimator_type_raises(signal_df):
    """A non-estimator, non-ModelSpec value raises TypeError."""
    rec = recipe("y ~ .").step_select_for_model(
        outcome="y", model_type="rand_forest", top_n=1, estimator=42
    )
    with pytest.raises(TypeError, match="must be a sklearn estimator"):
        rec.prep(signal_df)
