"""Sprint S2 regressions: picklable factory selectors and step_fpca default columns."""

import pickle

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selector_factory import make_pattern_selector, make_selector


@pytest.fixture
def frame():
    return pd.DataFrame({"price": [1], "price_lag1": [2], "macro_cpi": [3], "y": [4]})


def test_make_selector_is_picklable(frame):
    sel = make_selector("include_contains", patterns=["price"], ignore_case=True)
    clone = pickle.loads(pickle.dumps(sel))
    assert clone(frame) == sel(frame) == ["price", "price_lag1"]
    assert clone.mode == "include_contains"


def test_make_pattern_selector_is_picklable(frame):
    sel = make_pattern_selector(include_contains="price", exclude_ends_with="lag1")
    clone = pickle.loads(pickle.dumps(sel))
    assert clone(frame) == ["price"]
    assert clone.mode == "pattern_combo"


def test_recipe_with_make_selector_pickles_after_prep():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"a1": rng.normal(size=30), "a2": rng.normal(size=30), "b": rng.normal(size=30)}
    )
    df["y"] = rng.normal(size=30)
    sel = make_selector("include_starts_with", patterns="a")
    prepped = recipe(df, "y ~ .").step_normalize(columns=sel).prep(df)
    clone = pickle.loads(pickle.dumps(prepped))
    pd.testing.assert_frame_equal(clone.bake(df), prepped.bake(df))


def test_step_fpca_default_columns_use_numeric_predictors_not_outcome():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({f"w{i}": rng.normal(size=40) for i in range(6)})
    df["y"] = rng.normal(size=40)
    out = recipe(df, "y ~ .").step_fpca(n_components=2).prep(df).bake(df)
    assert "y" in out.columns
    np.testing.assert_allclose(out["y"].to_numpy(), df["y"].to_numpy())
    assert any(c.startswith("FPCA") for c in out.columns)
