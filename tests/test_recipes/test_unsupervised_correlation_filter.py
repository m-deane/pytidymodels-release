"""Golden fixture for unsupervised recipes::step_corr (preprocessing-10).

Two identical predictors, one weakly related column, and an outcome.
step_corr removes the earlier duplicate and does not take an outcome.
step_select_corr(outcome) on the same frame removes the later duplicate.

This filename is longer than test_feature_selection.py so the feature-selection
catalogue keeps pointing at that file for step_select_corr.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.corr import PreparedStepCorr, StepCorr


def golden_corr_frame():
    """x1 and x2 are the same series. x3 is not a near-duplicate of either."""
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float)
    x3 = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=float)
    y = np.array([0.2, 0.4, 0.1, 0.5, 0.3, 0.6], dtype=float)
    return pd.DataFrame({"x1": x1, "x2": x1.copy(), "x3": x3, "y": y})


def test_golden_unsupervised_corr_drops_earlier_duplicate_without_outcome():
    """preprocessing-10 golden fixture.

    Absolute correlation of x1 with x2 is 1. recipes::step_corr removes the
    earlier of two identical predictors. No outcome argument is passed.
    """
    data = golden_corr_frame()
    step = StepCorr(columns=["x1", "x2", "x3"], threshold=0.9)
    prepared = step.prep(data.drop(columns=["y"]))

    assert prepared.removals == ["x1"]
    baked = prepared.bake(data.drop(columns=["y"]))
    assert list(baked.columns) == ["x2", "x3"]

    fitted = recipe(data, "y ~ .").step_corr(threshold=0.9).prep(data)
    baked_recipe = fitted.bake(data)
    assert isinstance(fitted.steps[0], PreparedStepCorr)
    assert fitted.steps[0].removals == ["x1"]
    assert list(baked_recipe.columns) == ["x2", "x3", "y"]
    assert baked_recipe["y"].tolist() == data["y"].tolist()


def test_supervised_path_still_drops_the_later_duplicate():
    """step_select_corr(outcome) is unchanged: a tie drops the later column."""
    data = golden_corr_frame()
    fitted = (
        recipe(data, "y ~ .")
        .step_select_corr("y", threshold=0.9, method="multicollinearity")
        .prep(data)
    )
    baked = fitted.bake(data)
    assert "x1" in baked.columns
    assert "x2" not in baked.columns
    assert "y" in baked.columns
    assert "x3" in baked.columns


def test_near_duplicate_removed_when_frame_has_no_outcome_column():
    rng = np.random.default_rng(0)
    base = np.linspace(0.0, 1.0, 30)
    frame = pd.DataFrame(
        {
            "a": base,
            "a_copy": base + 1e-6,
            "other": rng.normal(size=30),
        }
    )
    prepared = StepCorr(columns=["a", "a_copy", "other"], threshold=0.9).prep(frame)
    assert prepared.removals
    assert set(prepared.removals).issubset({"a", "a_copy"})
    baked = prepared.bake(frame)
    survivors = [name for name in ("a", "a_copy") if name in baked.columns]
    assert len(survivors) == 1
    assert "other" in baked.columns


def test_outcome_method_keeps_both_duplicates_when_both_track_y():
    """method='outcome' keeps predictors correlated with y. It does not prune pairs."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float)
    frame = pd.DataFrame({"x1": y, "x2": y.copy(), "noise": [0, 1, 0, 1, 0, 1], "y": y})
    baked = (
        recipe(frame, "y ~ .")
        .step_select_corr("y", threshold=0.5, method="outcome")
        .prep(frame)
        .bake(frame)
    )
    assert "x1" in baked.columns and "x2" in baked.columns
    assert "noise" not in baked.columns

    unsupervised = recipe(frame, "y ~ .").step_corr(threshold=0.9).prep(frame).bake(frame)
    assert "x1" not in unsupervised.columns
    assert "x2" in unsupervised.columns
    assert "y" in unsupervised.columns


def test_threshold_and_method_validation():
    data = golden_corr_frame()
    with pytest.raises(ValueError, match="threshold"):
        StepCorr(threshold=1.5).prep(data)
    with pytest.raises(ValueError, match="method"):
        StepCorr(method="spearman_ts").prep(data)
    with pytest.raises(ValueError, match="numeric"):
        StepCorr(columns=["x1", "label"]).prep(data.assign(label=["a", "b", "c", "d", "e", "f"]))


def test_constant_column_is_excluded_not_removed():
    data = golden_corr_frame().assign(constant=1.0)
    with pytest.warns(UserWarning, match="excluded from the filter"):
        prepared = StepCorr(columns=["x1", "x2", "x3", "constant"], threshold=0.9).prep(data)
    assert "constant" not in prepared.removals
    assert prepared.removals == ["x1"]
    assert "constant" in prepared.bake(data).columns


def test_step_corr_is_unsupervised_and_exported():
    from py_recipes import StepCorr as exported

    assert exported is StepCorr
    assert StepCorr.is_supervised is False
    assert "outcome" not in StepCorr.__dataclass_fields__
