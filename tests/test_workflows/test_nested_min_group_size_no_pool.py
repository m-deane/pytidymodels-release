"""R-N02: default fit_nested must not pool undersized groups.

Regression for WB-01. Groups below min_group_size are skipped unless
``allow_pooled_fallback=True``. When a group *is* prepped on its own rows,
baked predictor moments match a recipe prepped on that group alone.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import Workflow

BIG_N = 100
SMALL_N = 12


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frames = []
    for group, n, loc in (("BIG", BIG_N, 10.0), ("SMALL", SMALL_N, -4.0)):
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
                    "group": group,
                    "y": rng.normal(0, 1, n).cumsum(),
                    "x1": rng.normal(loc, 1.0, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_default_skips_undersized_group():
    df = _panel()
    wf = Workflow().add_recipe(Recipe("y ~ x1").step_normalize(["x1"])).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nested = wf.fit_nested(df, group_col="group", per_group_prep=True, min_group_size=30)

    assert "BIG" in nested.group_fits
    assert "SMALL" not in nested.group_fits
    messages = [str(w.message) for w in caught]
    assert any("other groups" in m and "Skipping" in m for m in messages), messages


def test_small_baked_stats_match_small_only_prep():
    """When the small group *is* prepped on its own rows, moments match."""
    df = _panel()
    small = df[df["group"] == "SMALL"].drop(columns=["group"])
    rec_small = Recipe("y ~ x1").step_normalize(["x1"])
    baked_own = rec_small.prep(small).bake(small)

    wf = Workflow().add_recipe(Recipe("y ~ x1").step_normalize(["x1"])).add_model(linear_reg())
    nested = wf.fit_nested(df, group_col="group", per_group_prep=True, min_group_size=SMALL_N)
    small_fit = nested.group_fits["SMALL"]
    processed = small_fit.extract_preprocessed_data(small)
    # After normalize, x1 ~ mean 0 / std 1 on SMALL-only prep. Pooled BIG+SMALL
    # would shift SMALL's baked mean away from 0.
    assert processed["x1"].mean() == pytest.approx(baked_own["x1"].mean(), abs=1e-6)
    assert processed["x1"].std(ddof=0) == pytest.approx(baked_own["x1"].std(ddof=0), abs=1e-6)


def test_opt_in_pooled_fallback_warns_about_other_groups():
    df = _panel()
    wf = Workflow().add_recipe(Recipe("y ~ x1").step_normalize(["x1"])).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nested = wf.fit_nested(
            df,
            group_col="group",
            per_group_prep=True,
            min_group_size=30,
            allow_pooled_fallback=True,
        )
    assert "SMALL" in nested.group_fits
    messages = [str(w.message) for w in caught]
    assert any("other groups" in m and "allow_pooled_fallback=True" in m for m in messages)
