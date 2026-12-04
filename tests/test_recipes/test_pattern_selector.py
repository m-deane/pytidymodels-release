"""Tests for the Feature-2 column pattern selectors.

Covers:
  * ``make_pattern_selector`` multi-rule include/exclude combinator
      - include_contains UNION of two patterns
      - include_combine="all" INTERSECTION
      - exclude rules ALWAYS subtract (contains + ends_with)
      - no-includes => all-minus-excludes
      - ignore_case
      - original column-order preservation
      - .mode == "pattern_combo"
      - end-to-end as a step ``columns=`` argument
  * ``make_selector`` new single modes
      - include_starts_with / exclude_starts_with
      - include_ends_with   / exclude_ends_with
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import make_pattern_selector, make_selector
from py_recipes.recipe import Recipe


def _frame():
    # Deliberately non-alphabetical column order to assert order preservation.
    return pd.DataFrame(
        {
            "margin": [1.0, 2.0, 3.0],
            "price_lag1": [4.0, 5.0, 6.0],
            "sin_x": [7.0, 8.0, 9.0],
            "vol_roll": [10.0, 11.0, 12.0],
            "margin_roll": [13.0, 14.0, 15.0],
            "y": [0.1, 0.2, 0.3],
        }
    )


# ---------------------------------------------------------------------------
# make_pattern_selector
# ---------------------------------------------------------------------------


def test_mode_attribute():
    sel = make_pattern_selector(include_contains="margin")
    assert sel.mode == "pattern_combo"


def test_include_contains_union_of_two_patterns():
    df = _frame()
    sel = make_pattern_selector(include_contains=["margin", "lag"])
    # union: any column containing "margin" OR "lag"
    assert sel(df) == ["margin", "price_lag1", "margin_roll"]


def test_include_combine_all_intersection():
    df = pd.DataFrame(
        {
            "margin_lag1": [1],
            "margin_roll": [2],
            "price_lag1": [3],
            "other": [4],
        }
    )
    # intersection across the two include rules: must contain BOTH "margin" and "lag"
    sel = make_pattern_selector(
        include_contains="margin",
        include_ends_with="lag1",
        include_combine="all",
    )
    assert sel(df) == ["margin_lag1"]


def test_include_combine_all_same_family_intersection():
    # Two patterns in the SAME family (include_contains) under "all" must be
    # ANDed per-pattern: a column must contain BOTH "margin" and "lag".
    df = pd.DataFrame(
        {
            "margin_pct": [1],
            "sales_lag_7": [2],
            "x_sin": [3],
            "margin_lag_1": [4],
        }
    )
    sel_all = make_pattern_selector(include_contains=["margin", "lag"], include_combine="all")
    assert sel_all(df) == ["margin_lag_1"]
    # and the default "any" unions them
    sel_any = make_pattern_selector(include_contains=["margin", "lag"])
    assert sel_any(df) == ["margin_pct", "sales_lag_7", "margin_lag_1"]


def test_include_combine_any_is_default():
    df = pd.DataFrame({"margin_x": [1], "y_lag1": [2], "other": [3]})
    default_sel = make_pattern_selector(include_contains="margin", include_ends_with="lag1")
    any_sel = make_pattern_selector(
        include_contains="margin", include_ends_with="lag1", include_combine="any"
    )
    assert default_sel(df) == any_sel(df) == ["margin_x", "y_lag1"]


def test_exclude_rules_subtract_contains_and_ends_with():
    df = _frame()
    # include everything containing margin/lag/sin/vol via no-include? No — use includes,
    # then subtract: exclude_contains="sin", exclude_ends_with="roll"
    sel = make_pattern_selector(
        include_contains=["margin", "lag", "sin", "vol"],
        exclude_contains="sin",
        exclude_ends_with="roll",
    )
    # margin (keep), price_lag1 (keep), sin_x (excluded by contains),
    # vol_roll (excluded by ends_with), margin_roll (excluded by ends_with)
    assert sel(df) == ["margin", "price_lag1"]


def test_no_includes_means_all_minus_excludes():
    df = _frame()
    sel = make_pattern_selector(exclude_contains="roll")
    # all columns except those containing "roll" (vol_roll, margin_roll)
    assert sel(df) == ["margin", "price_lag1", "sin_x", "y"]


def test_no_includes_no_excludes_returns_all():
    df = _frame()
    sel = make_pattern_selector()
    assert sel(df) == list(df.columns)


def test_exclude_starts_with():
    df = _frame()
    sel = make_pattern_selector(exclude_starts_with="margin")
    # drops margin, margin_roll
    assert sel(df) == ["price_lag1", "sin_x", "vol_roll", "y"]


def test_ignore_case():
    df = pd.DataFrame({"Margin": [1], "PRICE_LAG1": [2], "Sin_X": [3]})
    sel = make_pattern_selector(include_contains="margin", ignore_case=True)
    assert sel(df) == ["Margin"]
    sel_ends = make_pattern_selector(include_ends_with="LAG1", ignore_case=True)
    assert sel_ends(df) == ["PRICE_LAG1"]
    # case-sensitive (default) finds nothing for lowercase pattern
    sel_cs = make_pattern_selector(include_contains="margin", ignore_case=False)
    assert sel_cs(df) == []


def test_column_order_preserved():
    # Reverse-ordered columns: result must follow the DataFrame's order, not
    # the pattern/insertion order.
    df = pd.DataFrame(
        {
            "z_margin": [1],
            "a_margin": [2],
            "m_lag": [3],
            "b_margin": [4],
        }
    )
    sel = make_pattern_selector(include_contains=["margin", "lag"])
    assert sel(df) == ["z_margin", "a_margin", "m_lag", "b_margin"]


def test_include_combine_invalid_raises():
    with pytest.raises(ValueError, match="include_combine"):
        make_pattern_selector(include_contains="x", include_combine="both")


def test_starts_and_ends_with_include_rules():
    df = pd.DataFrame({"lag_a": [1], "b_lag": [2], "mid_lag_x": [3], "none": [4]})
    starts = make_pattern_selector(include_starts_with="lag")
    assert starts(df) == ["lag_a"]
    ends = make_pattern_selector(include_ends_with="lag")
    assert ends(df) == ["b_lag"]


# ---------------------------------------------------------------------------
# End-to-end as a step columns= argument
# ---------------------------------------------------------------------------


def test_end_to_end_step_normalize():
    df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [10.0, 20.0, 30.0, 40.0],
            "other": [5.0, 5.0, 5.0, 5.0],
            "y": [0.0, 1.0, 0.0, 1.0],
        }
    )
    sel = make_pattern_selector(include_contains="x")
    out = Recipe("y ~ .").step_normalize(sel).prep(df).bake(df)
    # x1 and x2 should be standardized (mean ~ 0); "other" and "y" untouched.
    assert abs(out["x1"].mean()) < 1e-9
    assert abs(out["x2"].mean()) < 1e-9
    # "other" was not selected -> values unchanged
    assert (out["other"] == 5.0).all()


# ---------------------------------------------------------------------------
# make_selector new single modes
# ---------------------------------------------------------------------------


def test_make_selector_include_starts_with():
    df = _frame()
    sel = make_selector("include_starts_with", patterns="margin")
    assert sel.mode == "include_starts_with"
    assert sel(df) == ["margin", "margin_roll"]


def test_make_selector_exclude_starts_with():
    df = _frame()
    sel = make_selector("exclude_starts_with", patterns="margin")
    assert sel(df) == ["price_lag1", "sin_x", "vol_roll", "y"]


def test_make_selector_include_ends_with():
    df = _frame()
    sel = make_selector("include_ends_with", patterns="roll")
    assert sel(df) == ["vol_roll", "margin_roll"]


def test_make_selector_exclude_ends_with():
    df = _frame()
    sel = make_selector("exclude_ends_with", patterns="roll")
    assert sel(df) == ["margin", "price_lag1", "sin_x", "y"]


def test_make_selector_new_modes_ignore_case():
    df = pd.DataFrame({"Margin": [1], "X_ROLL": [2], "other": [3]})
    assert make_selector("include_starts_with", patterns="margin", ignore_case=True)(df) == [
        "Margin"
    ]
    assert make_selector("include_ends_with", patterns="roll", ignore_case=True)(df) == ["X_ROLL"]


def test_make_selector_new_modes_use_columns_when_no_patterns():
    df = _frame()
    # columns= used as patterns when patterns= omitted, mirroring *_contains
    sel = make_selector("include_starts_with", ["margin"])
    assert sel(df) == ["margin", "margin_roll"]


def test_make_selector_new_modes_empty_patterns_raise():
    with pytest.raises(ValueError, match="requires non-empty"):
        make_selector("include_ends_with")
    with pytest.raises(ValueError, match="requires non-empty"):
        make_selector("exclude_starts_with")
