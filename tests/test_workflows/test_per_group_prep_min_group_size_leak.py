"""Characterisation tests for the `min_group_size` fallback in fit_nested.

Default (R-N02): undersized groups are skipped. The leaky pooled
``global_recipe`` path is opt-in via ``allow_pooled_fallback=True``, and the
warning must name other groups' rows.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import Workflow

BIG_N = 100
SMALL_N = 12  # deliberately under the default min_group_size=30
POOLED_N = BIG_N + SMALL_N


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frames = []
    for group, n in (("big", BIG_N), ("small", SMALL_N)):
        y = rng.normal(0, 1, n).cumsum()
        gA = y + rng.normal(0, 0.2, n) if group == "big" else rng.normal(0, 1, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
                    "grp": group,
                    "y": y,
                    "gA_only": gA,
                    "other": rng.normal(0, 1, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture()
def prep_row_counts(monkeypatch):
    seen: list = []
    original = Recipe.prep

    def spy(self, data, *args, **kwargs):
        seen.append(len(data))
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(Recipe, "prep", spy)
    return seen


def _recipe():
    return Recipe(formula="y ~ gA_only + other").step_select_lasso(outcome="y", alpha=0.05)


def test_default_skips_undersized_group_without_pooled_prep_of_small(prep_row_counts):
    df = _panel()
    wf = Workflow().add_recipe(_recipe()).add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = wf.fit_nested(df, group_col="grp", per_group_prep=True)

    assert "small" not in nested.group_fits
    assert SMALL_N not in prep_row_counts


def test_opt_in_fallback_uses_pooled_recipe(prep_row_counts):
    df = _panel()
    wf = Workflow().add_recipe(_recipe()).add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = wf.fit_nested(df, group_col="grp", per_group_prep=True, allow_pooled_fallback=True)

    assert "small" in nested.group_fits
    assert (
        POOLED_N in prep_row_counts
    ), f"expected a pooled prep over all {POOLED_N} rows, saw {prep_row_counts}"
    assert BIG_N in prep_row_counts
    assert SMALL_N not in prep_row_counts


def test_undersized_group_emits_an_honest_user_warning():
    df = _panel()
    wf = Workflow().add_recipe(_recipe()).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf.fit_nested(df, group_col="grp", per_group_prep=True)

    messages = [str(w.message) for w in caught]
    assert any(
        "only 12 samples" in m and "other groups" in m for m in messages
    ), f"expected an honest min_group_size warning, got: {messages}"


def test_groups_at_or_above_threshold_are_prepped_independently(prep_row_counts):
    rng = np.random.default_rng(5)
    frames = []
    for group in ("a", "b"):
        y = rng.normal(0, 1, 60).cumsum()
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2022-01-01", periods=60, freq="D"),
                    "grp": group,
                    "y": y,
                    "gA_only": y + rng.normal(0, 0.2, 60),
                    "other": rng.normal(0, 1, 60),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    wf = Workflow().add_recipe(_recipe()).add_model(linear_reg())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf.fit_nested(df, group_col="grp", per_group_prep=True)

    assert (
        prep_row_counts.count(60) >= 2
    ), f"expected each 60-row group to be prepped independently, saw {prep_row_counts}"
