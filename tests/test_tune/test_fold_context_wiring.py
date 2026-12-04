"""
Tests for FoldContext wiring through tune fold-loop helpers.

Phase C of the vintage-context integration: verifies that _fit_single_fold
and _fit_single_config_fold construct and pass a FoldContext to Workflow.fit(),
and that fit_resamples / tune_grid propagate the correct fold_index / n_folds
values.
"""

import pytest
import pandas as pd
import numpy as np
import unittest.mock as mock
from dataclasses import dataclass, replace
from typing import Any

from py_tune.tune import _fit_single_fold, _fit_single_config_fold
from py_recipes.fold_context import FoldContext

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_data(n=100, seed=42):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    y = x1 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "y": y})


def _make_wf(data=None):
    """Return a simple formula workflow (no recipe)."""
    from py_workflows.workflow import workflow
    from py_parsnip import linear_reg

    return workflow().add_formula("y ~ x1").add_model(linear_reg())


def _make_recipe_wf(data):
    """Return a recipe-based workflow."""
    from py_workflows.workflow import workflow
    from py_parsnip import linear_reg
    from py_recipes.recipe import Recipe

    rec = Recipe("y ~ x1", data)
    return workflow().add_recipe(rec).add_model(linear_reg())


@dataclass
class MockSplit:
    """Minimal split compatible with training() / testing() from py_rsample."""

    _train: pd.DataFrame
    _test: pd.DataFrame
    in_id: Any = None
    out_id: Any = None

    def training(self):
        return self._train

    def testing(self):
        return self._test


def _make_splits(data, n=3):
    """Create n mock time-ordered splits from data."""
    n_rows = len(data)
    fold_size = n_rows // (n + 1)
    splits = []
    for i in range(n):
        train_end = fold_size * (i + 1)
        test_end = train_end + fold_size
        train = data.iloc[:train_end].reset_index(drop=True)
        test = data.iloc[train_end:test_end].reset_index(drop=True)
        splits.append(MockSplit(_train=train, _test=test))
    return splits


# ---------------------------------------------------------------------------
# Test 1 — _fit_single_fold accepts n_folds and completes without error
# ---------------------------------------------------------------------------


def test_fit_single_fold_accepts_n_folds_param():
    """n_folds kwarg is accepted; run completes without error."""
    data = _make_data()
    wf = _make_wf()
    splits = _make_splits(data, n=3)

    metrics_df, preds_df, err = _fit_single_fold(
        wf, splits[0], fold_idx=0, metrics=None, save_pred=False, n_folds=3
    )
    assert err is None, f"Unexpected error: {err}"


# ---------------------------------------------------------------------------
# Test 2 — _fit_single_fold backward-compat: default n_folds=1 still works
# ---------------------------------------------------------------------------


def test_fit_single_fold_default_n_folds_backward_compat():
    """Calling without n_folds (original signature) still works."""
    data = _make_data()
    wf = _make_wf()
    splits = _make_splits(data, n=3)

    metrics_df, preds_df, err = _fit_single_fold(
        wf, splits[0], fold_idx=0, metrics=None, save_pred=False
    )
    assert err is None, f"Unexpected error: {err}"


# ---------------------------------------------------------------------------
# Test 3 — _fit_single_config_fold accepts n_folds and completes without error
# ---------------------------------------------------------------------------


def test_fit_single_config_fold_accepts_n_folds_param():
    """n_folds kwarg is accepted in config-fold helper; run does not crash."""
    from py_parsnip import linear_reg
    from py_workflows.workflow import workflow

    data = _make_data()
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    splits = _make_splits(data, n=3)

    metrics_df, preds_df, err = _fit_single_config_fold(
        wf, {}, "config_001", splits[1], fold_idx=1, metrics=None, save_pred=False, n_folds=3
    )
    assert err is None, f"Unexpected error: {err}"


# ---------------------------------------------------------------------------
# Test 4 — _fit_single_config_fold backward-compat: default n_folds=1
# ---------------------------------------------------------------------------


def test_fit_single_config_fold_default_n_folds_backward_compat():
    """Calling without n_folds (original signature) still works."""
    from py_parsnip import linear_reg
    from py_workflows.workflow import workflow

    data = _make_data()
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    splits = _make_splits(data, n=3)

    metrics_df, preds_df, err = _fit_single_config_fold(
        wf, {}, "config_001", splits[0], fold_idx=0, metrics=None, save_pred=False
    )
    assert err is None, f"Unexpected error: {err}"


# ---------------------------------------------------------------------------
# Test 5 — FoldContext is passed to workflow.fit() by _fit_single_fold
# ---------------------------------------------------------------------------


def test_fit_single_fold_passes_fold_context_to_workflow_fit():
    """
    _fit_single_fold must call workflow.fit(train_data, _fold_context=...)
    with a properly constructed FoldContext.
    """
    data = _make_data()
    wf = _make_wf()
    splits = _make_splits(data, n=5)

    captured = {}
    original_fit = wf.__class__.fit

    def spy_fit(self, train_data, **kwargs):
        captured["fold_context"] = kwargs.get("_fold_context")
        return original_fit(self, train_data, **kwargs)

    with mock.patch.object(wf.__class__, "fit", spy_fit):
        _fit_single_fold(wf, splits[2], fold_idx=2, metrics=None, save_pred=False, n_folds=5)

    ctx = captured.get("fold_context")
    assert ctx is not None, "FoldContext was not passed to workflow.fit()"
    assert isinstance(ctx, FoldContext)
    assert ctx.fold_index == 2
    assert ctx.n_folds == 5


# ---------------------------------------------------------------------------
# Test 6 — FoldContext is passed to workflow.fit() by _fit_single_config_fold
# ---------------------------------------------------------------------------


def test_fit_single_config_fold_passes_fold_context():
    """
    _fit_single_config_fold must call workflow.fit(train_data, _fold_context=...)
    with a properly constructed FoldContext.
    """
    from py_parsnip import linear_reg
    from py_workflows.workflow import workflow

    data = _make_data()
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg())
    splits = _make_splits(data, n=4)

    captured = {}
    original_fit = wf.__class__.fit

    def spy_fit(self, train_data, **kwargs):
        captured["fold_context"] = kwargs.get("_fold_context")
        return original_fit(self, train_data, **kwargs)

    with mock.patch.object(wf.__class__, "fit", spy_fit):
        _fit_single_config_fold(
            wf, {}, "config_001", splits[3], fold_idx=3, metrics=None, save_pred=False, n_folds=4
        )

    ctx = captured.get("fold_context")
    assert ctx is not None, "FoldContext was not passed to workflow.fit()"
    assert isinstance(ctx, FoldContext)
    assert ctx.fold_index == 3
    assert ctx.n_folds == 4


# ---------------------------------------------------------------------------
# Test 7 — fit_resamples with mock splits: all 3 folds get FoldContext
# ---------------------------------------------------------------------------


def test_fit_resamples_passes_fold_context_all_folds():
    """
    fit_resamples with 3 mock splits: workflow.fit() must be called with
    FoldContexts carrying fold_index 0, 1, 2 and n_folds=3.
    """
    from py_tune import fit_resamples

    data = _make_data(n=120)
    wf = _make_wf()
    splits = _make_splits(data, n=3)  # list of 3 MockSplit objects

    collected = []
    original_fit = wf.__class__.fit

    def spy_fit(self, train_data, **kwargs):
        ctx = kwargs.get("_fold_context")
        if ctx is not None:
            collected.append(ctx)
        return original_fit(self, train_data, **kwargs)

    with mock.patch.object(wf.__class__, "fit", spy_fit):
        fit_resamples(wf, splits)

    assert len(collected) == 3, f"Expected 3 FoldContext captures, got {len(collected)}"
    fold_indices = sorted(ctx.fold_index for ctx in collected)
    assert fold_indices == [0, 1, 2]
    for ctx in collected:
        assert ctx.n_folds == 3
        assert isinstance(ctx, FoldContext)


# ---------------------------------------------------------------------------
# Test 8 — tune_grid with mock splits: all folds see n_folds correctly
# ---------------------------------------------------------------------------


def test_tune_grid_passes_correct_n_folds():
    """
    tune_grid with 4 mock splits: every FoldContext passed to workflow.fit()
    should have n_folds=4 and fold_index in {0, 1, 2, 3}.
    """
    from py_tune import tune_grid, tune
    from py_workflows.workflow import workflow
    from py_parsnip import linear_reg

    data = _make_data(n=150)
    wf = workflow().add_formula("y ~ x1").add_model(linear_reg(penalty=tune()))
    splits = _make_splits(data, n=4)
    param_info = {"penalty": {"range": (0.0, 0.1)}}

    collected = []
    original_fit = wf.__class__.fit

    def spy_fit(self, train_data, **kwargs):
        ctx = kwargs.get("_fold_context")
        if ctx is not None:
            collected.append(ctx)
        return original_fit(self, train_data, **kwargs)

    with mock.patch.object(wf.__class__, "fit", spy_fit):
        tune_grid(wf, splits, param_info=param_info, grid=2)

    assert len(collected) > 0, "No FoldContext objects were captured"
    for ctx in collected:
        assert ctx.n_folds == 4, f"Expected n_folds=4, got {ctx.n_folds}"
        assert isinstance(ctx, FoldContext)

    seen_fold_indices = {ctx.fold_index for ctx in collected}
    assert seen_fold_indices == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# Test 9 — recipe-based workflow: fold_context stamped on pre after fit
# ---------------------------------------------------------------------------


def test_recipe_workflow_fold_context_stamped_on_pre():
    """
    After _fit_single_fold with a recipe workflow, the spy confirms
    that _fold_context was passed with correct fold_index and n_folds.
    """
    data = _make_data()
    wf = _make_recipe_wf(data)
    splits = _make_splits(data, n=3)

    captured = {}
    original_fit = wf.__class__.fit

    def spy_fit(self, train_data, **kwargs):
        captured["fold_context"] = kwargs.get("_fold_context")
        return original_fit(self, train_data, **kwargs)

    with mock.patch.object(wf.__class__, "fit", spy_fit):
        _fit_single_fold(wf, splits[0], fold_idx=0, metrics=None, save_pred=False, n_folds=3)

    ctx = captured.get("fold_context")
    assert ctx is not None, "FoldContext was not passed to workflow.fit()"
    assert isinstance(ctx, FoldContext)
    assert ctx.fold_index == 0
    assert ctx.n_folds == 3
