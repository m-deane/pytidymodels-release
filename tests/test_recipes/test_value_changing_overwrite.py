"""
Tests for the value-changing-transform preserve-by-default policy.

VALUE-CHANGING transforms (log, sqrt, Box-Cox, Yeo-Johnson, inverse,
stationary/diff) must NOT overwrite the source column by default — the
transformed value MEANS something different than the original, so the original
must be preserved (non-destructive) unless the caller explicitly opts into the
legacy in-place behavior.

This is distinct from normalize/center/scale/dummy/encoder steps, whose in-place
behavior is the formula/selector contract and is intentionally left unchanged.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


@pytest.fixture
def positive_df():
    return pd.DataFrame(
        {
            "y": np.arange(1, 21, dtype=float),
            "x1": np.arange(1, 21, dtype=float) * 3.0,
            "x2": np.linspace(1.0, 10.0, 20),
        }
    )


# ---------------------------------------------------------------------------
# Default = preserve original (inplace=False)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "step_name,suffix",
    [
        ("step_log", "_log"),
        ("step_sqrt", "_sqrt"),
        ("step_boxcox", "_boxcox"),
        ("step_yeojohnson", "_yeojohnson"),
        ("step_inverse", "_inverse"),
    ],
)
def test_transform_preserves_original_by_default(positive_df, step_name, suffix):
    """Each value-changing transform preserves the source column by default."""
    original_x1 = positive_df["x1"].copy()
    rec = getattr(recipe("y ~ ."), step_name)(["x1"])
    baked = rec.prep(positive_df).bake(positive_df)

    # Original preserved unchanged
    assert "x1" in baked.columns
    pd.testing.assert_series_equal(baked["x1"], original_x1, check_names=False)
    # New suffixed column created
    assert f"x1{suffix}" in baked.columns


@pytest.mark.parametrize(
    "step_name",
    ["step_log", "step_sqrt", "step_boxcox", "step_yeojohnson", "step_inverse"],
)
def test_transform_inplace_true_overwrites(positive_df, step_name):
    """inplace=True restores the legacy overwrite behavior (no new column)."""
    rec = getattr(recipe("y ~ ."), step_name)(["x1"], inplace=True)
    baked = rec.prep(positive_df).bake(positive_df)

    # No suffixed column; original column overwritten
    suffix_cols = [c for c in baked.columns if c.startswith("x1_")]
    assert suffix_cols == [], f"inplace=True should not add suffixed columns: {suffix_cols}"
    assert "x1" in baked.columns
    assert not np.allclose(baked["x1"].values, positive_df["x1"].values)


@pytest.mark.parametrize(
    "step_name",
    ["step_log", "step_sqrt", "step_boxcox", "step_yeojohnson", "step_inverse"],
)
def test_transform_custom_suffix(positive_df, step_name):
    """A custom suffix names the new column."""
    rec = getattr(recipe("y ~ ."), step_name)(["x1"], suffix="_xform")
    baked = rec.prep(positive_df).bake(positive_df)
    assert "x1_xform" in baked.columns
    assert "x1" in baked.columns  # original preserved


def test_log_values_are_correct(positive_df):
    """The transformed column carries the actual log values."""
    rec = recipe("y ~ .").step_log(["x1"])
    baked = rec.prep(positive_df).bake(positive_df)
    np.testing.assert_array_almost_equal(baked["x1_log"].values, np.log(positive_df["x1"].values))


# ---------------------------------------------------------------------------
# Outcome leak protection: outcome stays out by default
# ---------------------------------------------------------------------------


def test_default_selection_excludes_outcome_no_leak(positive_df):
    """Default (no columns) transforms predictors only — outcome is preserved."""
    original_y = positive_df["y"].copy()
    rec = recipe("y ~ .").step_log()  # no explicit columns
    baked = rec.prep(positive_df).bake(positive_df)
    # Outcome must be untouched and must NOT spawn a y_log column.
    pd.testing.assert_series_equal(baked["y"], original_y, check_names=False)
    assert "y_log" not in baked.columns


# ---------------------------------------------------------------------------
# step_stationary preserve-by-default (suffix='_diff')
# ---------------------------------------------------------------------------


@pytest.fixture
def trend_df():
    np.random.seed(0)
    n = 80
    trend = np.linspace(0, 40, n)
    return pd.DataFrame(
        {
            "y": np.random.randn(n),
            "value": trend + np.random.randn(n) * 1.5,
        }
    )


def test_stationary_preserves_original_by_default(trend_df):
    """step_stationary writes to value_diff and preserves value by default."""
    original_value = trend_df["value"].copy()
    rec = recipe("y ~ .").step_stationary(["value"], max_diff=1)
    baked = rec.prep(trend_df).bake(trend_df)

    assert "value" in baked.columns
    assert "value_diff" in baked.columns
    pd.testing.assert_series_equal(baked["value"], original_value, check_names=False)
    # Differenced column has leading NaN
    assert baked["value_diff"].isna().any()


def test_stationary_suffix_none_overwrites(trend_df):
    """step_stationary(suffix=None) restores legacy in-place overwrite."""
    rec = recipe("y ~ .").step_stationary(["value"], max_diff=1, suffix=None)
    baked = rec.prep(trend_df).bake(trend_df)
    assert "value" in baked.columns
    assert "value_diff" not in baked.columns


def test_stationary_keep_original_false(trend_df):
    """keep_original=False drops the source column, leaving only value_diff."""
    rec = recipe("y ~ .").step_stationary(
        ["value"], max_diff=1, suffix="_diff", keep_original=False
    )
    baked = rec.prep(trend_df).bake(trend_df)
    assert "value_diff" in baked.columns
    assert "value" not in baked.columns


# ---------------------------------------------------------------------------
# Excluded steps: in-place behavior unchanged (normalize/center/scale)
# ---------------------------------------------------------------------------


def test_normalize_remains_in_place(positive_df):
    """step_normalize must keep its in-place contract (no new column)."""
    rec = recipe("y ~ .").step_normalize(["x1"])
    baked = rec.prep(positive_df).bake(positive_df)
    assert "x1" in baked.columns
    assert "x1_normalize" not in baked.columns
    # x1 should be standardized in place
    assert abs(baked["x1"].mean()) < 1e-9


def test_center_remains_in_place(positive_df):
    """step_center must keep its in-place contract."""
    rec = recipe("y ~ .").step_center(["x1"])
    baked = rec.prep(positive_df).bake(positive_df)
    assert "x1" in baked.columns
    assert not any(c.startswith("x1_") for c in baked.columns)
    assert abs(baked["x1"].mean()) < 1e-9
