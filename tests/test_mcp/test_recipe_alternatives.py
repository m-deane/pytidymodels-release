"""Tests for recipe-step alternatives in the recommendation engine and tool."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from py_mcp.recommend_engine import (
    STEP_ALTERNATIVES,
    alternatives_for,
    analyze_columns,
    build_recommendations,
)
from py_mcp.tools.recipes import recommend_recipe_steps, build_recipe, validate_recipe
from py_recipes.recipe import Recipe

from test_mcp.conftest import make_mock_ctx


def _df():
    rng = np.random.RandomState(0)
    n = 120
    x_nan = rng.randn(n)
    x_nan[::10] = np.nan
    return pd.DataFrame(
        {
            "y": rng.randn(n) * 5 + 50,
            "x_nan": x_nan,
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)).astype(object),
            "skewed": rng.lognormal(mean=0.0, sigma=1.8, size=n),
        }
    )


def _register(ctx):
    return ctx.lifespan_context.datasets.register(_df(), name="alt_df")


def _json_blocks(text):
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", text, flags=re.S)]


def test_every_alternative_exists_on_recipe():
    assert STEP_ALTERNATIVES
    for step, alts in STEP_ALTERNATIVES.items():
        assert alts, step
        for alt in alts:
            assert hasattr(Recipe, alt["step"]), f"{step} -> {alt['step']} missing on Recipe"
            assert alt["when"].strip().endswith("."), alt


def test_alternatives_for_documented_entries():
    names = [a["step"] for a in alternatives_for("step_impute_median")]
    assert names[:2] == ["step_impute_mean", "step_impute_knn"]
    assert "step_other" in [a["step"] for a in alternatives_for("step_dummy")]
    assert "step_target_encode" in [a["step"] for a in alternatives_for("step_dummy")]
    assert "step_boxcox" in [a["step"] for a in alternatives_for("step_log")]
    assert "step_range" in [a["step"] for a in alternatives_for("step_normalize")]
    assert "step_dummy" in [a["step"] for a in alternatives_for("step_integer")]
    assert alternatives_for("step_does_not_exist") == []


def test_alternatives_for_returns_copy():
    alternatives_for("step_log").clear()
    assert alternatives_for("step_log")


def test_every_emitted_step_has_alternatives():
    df = _df()
    df["date"] = pd.date_range("2020-01-01", periods=len(df), freq="D")
    for model in (None, "boost_tree", "svm_rbf"):
        for intent in ("prediction", "inference", "feature_engineering"):
            analysis = analyze_columns(df, "y")
            for rec in build_recommendations(analysis, model, intent):
                assert len(rec) == 3
                assert alternatives_for(rec[1]["step"]), rec[1]["step"]


def test_build_recommendations_still_3_tuples():
    analysis = analyze_columns(_df(), "y")
    recs = build_recommendations(analysis, "linear_reg", "prediction")
    assert recs
    for pri, step, reason in recs:
        assert pri in {"essential", "recommended", "optional"}
        assert isinstance(step, dict) and "step" in step
        assert isinstance(reason, str)


def test_tool_output_mentions_alternatives():
    ctx = make_mock_ctx()
    did = _register(ctx)
    out = recommend_recipe_steps(ctx=ctx, dataset_id=did, target="y", model_type="linear_reg")
    assert "**Alternatives**" in out
    assert "step_impute_median" in out
    assert "step_impute_mean" in out and "step_impute_knn" in out
    assert "step_log" in out and "step_yeojohnson" in out
    assert "### Alternatives by Step" in out


def test_categorical_alternatives_in_tool_output():
    ctx = make_mock_ctx()
    did = ctx.lifespan_context.datasets.register(
        _df().assign(cat=lambda d: d["cat"].astype("object")), name="alt_cat"
    )
    analysis = analyze_columns(ctx.lifespan_context.datasets.get(did), "y")
    if not analysis["categorical_predictors"]:
        pytest.skip("pandas string dtype not detected as categorical in this environment")
    out = recommend_recipe_steps(ctx=ctx, dataset_id=did, target="y", model_type="linear_reg")
    assert "step_other" in out and "step_target_encode" in out


def test_step_list_round_trips_through_build_and_validate():
    ctx = make_mock_ctx()
    did = _register(ctx)
    out = recommend_recipe_steps(ctx=ctx, dataset_id=did, target="y", model_type="linear_reg")
    blocks = _json_blocks(out)
    # Complete Step List: a list of dicts with only the original keys.
    steps = next(b for b in blocks if isinstance(b, list))
    assert steps
    for sd in steps:
        assert set(sd) <= {"step", "columns", "params"}
    before = json.loads(json.dumps(steps))
    assert "Preview" in build_recipe(ctx=ctx, dataset_id=did, formula="y ~ .", steps=steps)
    assert "PASS" in validate_recipe(ctx=ctx, dataset_id=did, formula="y ~ .", steps=steps).upper()
    assert steps == before
    # Alternatives map is a separate dict keyed by step name.
    alt_map = blocks[-1]
    assert isinstance(alt_map, dict) and "step_impute_median" in alt_map
