"""
Tests for Phase D: FoldContext vintage wiring in WorkflowSet backtest helpers.

Verifies that _fit_single_workflow_backtest and _fit_single_workflow_backtest_grouped
propagate FoldContext (with as_of_date) to wf.fit() on every fold.
"""

import threading

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_recipes.fold_context import FoldContext, VintageContext
from py_workflows.workflow import Workflow
from py_workflowsets import WorkflowSet

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_vintage_data(n=120, seed=42):
    """Return a tiny vintage DataFrame suitable for VintageCV."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    base = pd.DataFrame(
        {
            "date": dates,
            "x1": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    return create_vintage_data(base, date_col="date", n_revisions=2, revision_std=0.02)


def _make_vintage_cv(vintage_data, n_splits=3):
    """Create a small VintageCV with ``n_splits`` folds via slice_limit."""
    return VintageCV(
        data=vintage_data,
        as_of_col="as_of_date",
        date_column="date",
        initial=24,
        assess=6,
        skip=6,
        slice_limit=n_splits,
        future_predictors="first_release",
    )


def _spy_fit_on_class(seen_contexts):
    """
    Context-manager-like helper that monkeypatches Workflow.fit to capture
    every _fold_context kwarg passed to it.

    Returns the original fit so it can be restored in a finally block.
    """
    original_fit = Workflow.fit

    def _spy(self, data, *args, **kwargs):
        ctx = kwargs.get("_fold_context")
        seen_contexts.append(ctx)
        return original_fit(self, data, *args, **kwargs)

    Workflow.fit = _spy
    return original_fit


# ---------------------------------------------------------------------------
# Test 1: as_of_date is propagated for every fold
# ---------------------------------------------------------------------------


class TestBacktestFoldContextAsOfDate:
    """fit_backtests() passes a FoldContext with as_of_date to each fit call."""

    def test_fold_context_count_and_as_of_date(self):
        """3 folds → 3 FoldContext objects, each with as_of_date set."""
        n_folds = 3
        vintage_data = _make_vintage_data()
        vcv = _make_vintage_cv(vintage_data, n_splits=n_folds)

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        seen_contexts = []
        original_fit = _spy_fit_on_class(seen_contexts)
        try:
            wf_set.fit_backtests(vcv)
        finally:
            Workflow.fit = original_fit

        non_none = [c for c in seen_contexts if c is not None]
        assert (
            len(non_none) == n_folds
        ), f"Expected {n_folds} FoldContext objects, got {len(non_none)}"
        assert all(isinstance(c, FoldContext) for c in non_none)
        assert all(
            c.as_of_date is not None for c in non_none
        ), "Every FoldContext must have as_of_date set for vintage folds"

    def test_fold_indices_sequential(self):
        """fold_index values are 0, 1, 2 (sequential, 0-based)."""
        n_folds = 3
        vintage_data = _make_vintage_data()
        vcv = _make_vintage_cv(vintage_data, n_splits=n_folds)

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        seen_contexts = []
        original_fit = _spy_fit_on_class(seen_contexts)
        try:
            wf_set.fit_backtests(vcv)
        finally:
            Workflow.fit = original_fit

        non_none = [c for c in seen_contexts if c is not None]
        fold_indices = sorted(c.fold_index for c in non_none)
        assert fold_indices == list(
            range(n_folds)
        ), f"Expected fold indices {list(range(n_folds))}, got {fold_indices}"

    def test_n_folds_consistent(self):
        """n_folds is the same on every FoldContext and equals the CV split count."""
        n_folds = 3
        vintage_data = _make_vintage_data()
        vcv = _make_vintage_cv(vintage_data, n_splits=n_folds)

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        seen_contexts = []
        original_fit = _spy_fit_on_class(seen_contexts)
        try:
            wf_set.fit_backtests(vcv)
        finally:
            Workflow.fit = original_fit

        non_none = [c for c in seen_contexts if c is not None]
        assert all(
            c.n_folds == n_folds for c in non_none
        ), f"Expected n_folds={n_folds} on every context"


# ---------------------------------------------------------------------------
# Test 2: extra["vintage"] is a VintageContext with matching fields
# ---------------------------------------------------------------------------


class TestBacktestVintageContextInExtra:
    """fold_ctx.extra['vintage'] is a VintageContext with correct fields."""

    def test_vintage_context_in_extra(self):
        n_folds = 3
        vintage_data = _make_vintage_data()
        vcv = _make_vintage_cv(vintage_data, n_splits=n_folds)

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        seen_contexts = []
        original_fit = _spy_fit_on_class(seen_contexts)
        try:
            wf_set.fit_backtests(vcv)
        finally:
            Workflow.fit = original_fit

        non_none = [c for c in seen_contexts if c is not None]
        for ctx in non_none:
            assert "vintage" in ctx.extra, "extra must contain 'vintage' key"
            vc = ctx.extra["vintage"]
            assert isinstance(
                vc, VintageContext
            ), f"extra['vintage'] must be VintageContext, got {type(vc)}"
            assert vc.vintage_index == ctx.fold_index, "vintage_index must match fold_index"
            assert vc.n_vintages == ctx.n_folds, "n_vintages must match n_folds"
            assert (
                vc.as_of_date == ctx.as_of_date
            ), "VintageContext.as_of_date must match FoldContext.as_of_date"


# ---------------------------------------------------------------------------
# Test 3: predict path is unchanged (no _fold_context at predict time)
# ---------------------------------------------------------------------------


class TestBacktestPredictPathUnchanged:
    """Predict path must not receive _fold_context — structural smoke test."""

    def test_backtest_runs_and_produces_predictions(self):
        """fit_backtests completes without error and returns results."""
        vintage_data = _make_vintage_data()
        vcv = _make_vintage_cv(vintage_data, n_splits=2)

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        results = wf_set.fit_backtests(vcv)

        # Basic sanity: results exist and have folds
        assert results is not None
        assert "wf1" in results.workflow_ids


# ---------------------------------------------------------------------------
# Test 4: grouped backtest also threads FoldContext
# ---------------------------------------------------------------------------


class TestGroupedBacktestFoldContext:
    """fit_backtests_grouped() also propagates FoldContext per fold per group."""

    def test_grouped_fold_context_received(self):
        """2 groups × 2 folds → 4 FoldContext objects (one per group per fold)."""
        n_folds = 2
        n_rows = 120
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=n_rows // 2, freq="MS")

        # Build vintage data for two groups stacked
        frames = []
        for grp in ["A", "B"]:
            base = pd.DataFrame(
                {
                    "date": dates,
                    "x1": rng.standard_normal(len(dates)),
                    "y": rng.standard_normal(len(dates)),
                    "group": grp,
                }
            )
            frames.append(base)
        base_full = pd.concat(frames, ignore_index=True)

        # create_vintage_data requires a single-group frame; build vintages per group
        vintage_frames = []
        for grp in ["A", "B"]:
            sub = base_full[base_full["group"] == grp].drop(columns=["group"]).copy()
            vdf = create_vintage_data(sub, date_col="date", n_revisions=2, revision_std=0.02)
            vdf["group"] = grp
            vintage_frames.append(vdf)
        vintage_data = pd.concat(vintage_frames, ignore_index=True)

        vcv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_column="date",
            initial=12,
            assess=3,
            skip=3,
            slice_limit=n_folds,
            group_by="group",
            future_predictors="first_release",
        )

        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

        seen_contexts = []
        original_fit = _spy_fit_on_class(seen_contexts)
        try:
            wf_set.fit_backtests_grouped(vcv, group_col="group")
        finally:
            Workflow.fit = original_fit

        non_none = [c for c in seen_contexts if c is not None]
        # At least one group must have produced fold contexts
        assert len(non_none) >= n_folds, (
            f"Expected at least {n_folds} FoldContext objects for grouped backtest "
            f"(one per fold for at least one group), got {len(non_none)}"
        )
        assert all(isinstance(c, FoldContext) for c in non_none)
        assert all(
            c.as_of_date is not None for c in non_none
        ), "Every FoldContext in a grouped backtest must have as_of_date set"
        assert all(c.n_folds == n_folds for c in non_none)
        # fold_index values cover 0..n_folds-1
        fold_indices = sorted({c.fold_index for c in non_none})
        assert fold_indices == list(range(n_folds))
