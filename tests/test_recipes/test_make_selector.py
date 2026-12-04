"""
Tests for the make_selector factory and DatasetVariant helper (G15).

``make_selector(mode, ...)`` builds a tidyselect-style selector callable; the
result follows the same ``(df) -> List[str]`` contract as the built-in selectors
in :mod:`py_recipes.selectors`, so it can be passed straight to any ``step_*``
``columns=`` argument. ``DatasetVariant`` bundles a selector with light metadata.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe, make_selector, DatasetVariant


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "price": [1.0, 2.0, 3.0],
            "price_lag1": [0.0, 1.0, 2.0],
            "macro_cpi": [10.0, 11.0, 12.0],
            "macro_gdp": [100.0, 101.0, 102.0],
        }
    )


# ---------------------------------------------------------------------------
# make_selector modes
# ---------------------------------------------------------------------------


def test_include_mode(df):
    sel = make_selector("include", ["price", "macro_cpi"])
    assert sel(df) == ["price", "macro_cpi"]


def test_include_mode_preserves_data_order(df):
    # Order follows the DataFrame, not the argument order.
    sel = make_selector("include", ["macro_cpi", "price"])
    assert sel(df) == ["price", "macro_cpi"]


def test_include_mode_skips_missing(df):
    sel = make_selector("include", ["price", "does_not_exist"])
    assert sel(df) == ["price"]


def test_exclude_mode(df):
    sel = make_selector("exclude", "macro_cpi")
    assert sel(df) == ["price", "price_lag1", "macro_gdp"]


def test_exclude_mode_multiple(df):
    sel = make_selector("exclude", ["macro_cpi", "macro_gdp"])
    assert sel(df) == ["price", "price_lag1"]


def test_include_contains_mode(df):
    sel = make_selector("include_contains", patterns="price")
    assert sel(df) == ["price", "price_lag1"]


def test_include_contains_multiple_patterns(df):
    sel = make_selector("include_contains", patterns=["price", "gdp"])
    assert sel(df) == ["price", "price_lag1", "macro_gdp"]


def test_exclude_contains_mode(df):
    sel = make_selector("exclude_contains", patterns="macro")
    assert sel(df) == ["price", "price_lag1"]


def test_contains_uses_columns_when_patterns_omitted(df):
    # When patterns is omitted, columns doubles as the substring list.
    sel = make_selector("include_contains", "price")
    assert sel(df) == ["price", "price_lag1"]


def test_ignore_case(df):
    sel = make_selector("include_contains", patterns="PRICE", ignore_case=True)
    assert sel(df) == ["price", "price_lag1"]


def test_selector_exposes_mode(df):
    sel = make_selector("include", ["price"])
    assert sel.mode == "include"


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        make_selector("nonsense", ["price"])


def test_include_requires_columns():
    with pytest.raises(ValueError, match="requires a non-empty"):
        make_selector("include")


def test_contains_requires_patterns():
    with pytest.raises(ValueError, match="requires non-empty"):
        make_selector("include_contains")


# ---------------------------------------------------------------------------
# integration: usable as a step columns= argument
# ---------------------------------------------------------------------------


def test_make_selector_in_recipe_step(df):
    """A make_selector result drives a step's column selection."""
    df = df.copy()
    df["y"] = [1.0, 2.0, 3.0]
    sel = make_selector("include_contains", patterns="price")
    rec = recipe("y ~ .").step_log(sel)
    baked = rec.prep(df).bake(df)
    # Both price columns get a _log column; macro columns do not.
    assert "price_log" in baked.columns
    assert "price_lag1_log" in baked.columns
    assert "macro_cpi_log" not in baked.columns


# ---------------------------------------------------------------------------
# DatasetVariant
# ---------------------------------------------------------------------------


def test_dataset_variant_columns(df):
    v = DatasetVariant("price", make_selector("include_contains", patterns="price"))
    assert v.columns(df) == ["price", "price_lag1"]


def test_dataset_variant_apply(df):
    v = DatasetVariant("macro", make_selector("include_contains", patterns="macro"))
    out = v.apply(df)
    assert list(out.columns) == ["macro_cpi", "macro_gdp"]
    assert len(out) == len(df)


def test_dataset_variant_none_selector_returns_all(df):
    v = DatasetVariant("all", selector=None)
    assert v.columns(df) == list(df.columns)


def test_dataset_variant_is_frozen_and_metadata(df):
    v = DatasetVariant("price", make_selector("include", ["price"]), stack="lags", split="train")
    assert v.name == "price"
    assert v.stack == "lags"
    assert v.split == "train"
    # frozen dataclass: assignment raises
    with pytest.raises(Exception):
        v.name = "other"  # type: ignore[misc]
