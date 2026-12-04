"""Wave 6 follow-ups: FEAT-HIST, FEAT-CAP, FEAT-STACK helpers."""

from __future__ import annotations

import pandas as pd
import pytest


def test_recipe_needs_history_detects_rolling_and_stationary():
    from py_recipes import recipe
    from py_workflows.history_bake import recipe_needs_history

    df = pd.DataFrame({"y": range(20), "x": range(20)})
    rec = recipe(df, "y ~ x").step_rolling(window=[3], stats=["mean"]).prep(df)
    assert recipe_needs_history(rec) is True

    rec2 = recipe(df, "y ~ x").step_lag(lags=[1]).prep(df)
    assert recipe_needs_history(rec2) is True

    rec3 = recipe(df, "y ~ x").step_normalize(["x"]).prep(df)
    assert recipe_needs_history(rec3) is False


def test_bake_with_history_preserves_oos_row_count():
    from py_recipes import recipe
    from py_workflows import workflow
    from py_parsnip import linear_reg
    from py_workflows.history_bake import bake_with_history

    train = pd.DataFrame({"y": list(range(15)), "x": list(range(15))})
    test = pd.DataFrame({"y": [15, 16, 17], "x": [15, 16, 17]})
    rec = recipe(train, "y ~ x").step_rolling(["x"], window=[3], stats=["mean"])
    prepared = rec.prep(train)

    baked = bake_with_history(prepared, test, train)
    assert len(baked) == len(test)
    # Leading OOS rows should have non-null rolling features thanks to history.
    roll_cols = [c for c in baked.columns if "roll" in c.lower() or "mean" in c.lower()]
    assert roll_cols, f"expected rolling columns, got {list(baked.columns)}"
    assert baked[roll_cols[0]].notna().all()

    # WorkflowFit.predict should also keep full OOS length for rolling recipes.
    wf_fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ x").step_rolling(["x"], window=[3], stats=["mean"]))
        .add_model(linear_reg())
        .fit(train)
    )
    preds = wf_fit.predict(test)
    assert len(preds) == len(test)


def test_engine_capabilities_filters_catboost_knobs():
    from py_parsnip.engine_capabilities import (
        filter_unsupported,
        unsupported_engines_for_param,
        unsupported_params,
    )
    from py_parsnip import boost_tree

    assert "reg_alpha" in unsupported_params("boost_tree", "catboost")
    assert unsupported_engines_for_param("boost_tree", "reg_alpha") == [
        "catboost",
        "hist_gradient",
    ]
    filtered = filter_unsupported(
        "boost_tree",
        "catboost",
        {"trees": 100, "reg_alpha": 0.1, "loss_reduction": 1.0, "learn_rate": 0.1},
    )
    assert "reg_alpha" not in filtered
    assert "loss_reduction" not in filtered
    assert filtered["trees"] == 100

    with pytest.warns(UserWarning, match="reg_alpha"):
        spec = boost_tree(engine="catboost", reg_alpha=0.5, trees=10)
    assert "reg_alpha" not in spec.args
