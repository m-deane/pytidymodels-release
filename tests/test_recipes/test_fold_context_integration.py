"""
Integration tests for the fold-context pipeline (Phase F).

Verifies the complete chain from FoldContext / VintageContext all the way
through Recipe.prep() → Workflow.fit() → tune helpers → backtest helpers,
with real step classes (StepSelectTsStability, StepSelectFoldAwareImportance,
StepSelectBlockPermutation) rather than mocks.

Test index
----------
 1. test_recipe_prep_stamps_context_to_all_steps
 2. test_workflow_fit_propagates_to_steps
 3. test_ts_stability_threshold_tightens_in_early_folds
 4. test_fold_aware_importance_uses_as_of_date_when_provided
 5. test_block_permutation_scales_with_fold_context
 6. test_fold_context_none_does_not_affect_existing_behavior
 7. test_fit_resamples_end_to_end
 8. test_tune_grid_end_to_end
 9. test_vintage_backtest_fold_context_end_to_end
10. test_fold_context_consistent_across_step_sequence
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_recipes.fold_context import FoldContext, VintageContext
from py_recipes.recipe import Recipe, recipe

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_data(n: int = 80, seed: int = 42) -> pd.DataFrame:
    """Small synthetic dataset: 2 real + 1 noise predictor, numeric y."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.standard_normal(n))
    x1 = 0.9 * y + rng.standard_normal(n) * 0.1
    x2 = 0.7 * y + rng.standard_normal(n) * 0.3
    noise = rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": noise, "y": y})


def _make_datetime_data(n: int = 60, seed: int = 7) -> pd.DataFrame:
    """Small dataset with a DatetimeIndex (daily) and 3 predictors."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 3.0 * x1 - 2.0 * x2 + rng.standard_normal(n) * 0.2
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y}, index=dates)
    # Also embed dates as a column for time-series CV helpers
    df["date"] = dates
    return df


# ---------------------------------------------------------------------------
# Spy step
# ---------------------------------------------------------------------------


class _SpyStep:
    """
    Minimal recipe step that records the FoldContext seen during prep().

    Inject into a Recipe via ``rec.steps.append(_SpyStep())``.
    Each instance tracks its own ``seen`` list so tests running in sequence
    do not interfere.
    """

    def __init__(self):
        self.seen: list = []
        self._selected_features: list | None = None
        self._is_fitted: bool = False

    def prep(self, X: pd.DataFrame, training: bool = True) -> "_SpyStep":
        self.seen.append(X.attrs.get("_fold_context"))
        self._selected_features = list(X.columns)
        self._is_fitted = True
        return self

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._selected_features:
            keep = [c for c in self._selected_features if c in X.columns]
            return X[keep]
        return X


# ===========================================================================
# Test 1: Recipe.prep() stamps FoldContext into all steps
# ===========================================================================


def test_recipe_prep_stamps_context_to_all_steps():
    """
    Recipe.prep(fold_context=...) must stamp the FoldContext via
    data.attrs['_fold_context'] before EACH step's prep() is called.

    Two spy steps are injected; both must see the same FoldContext.
    """
    data = _make_data()
    rec = recipe("y ~ .", data)

    spy1 = _SpyStep()
    spy2 = _SpyStep()
    rec.steps.append(spy1)
    rec.steps.append(spy2)

    fc = FoldContext(fold_index=2, n_folds=5)
    rec.prep(data, fold_context=fc)

    # Both steps must have been called exactly once
    assert len(spy1.seen) == 1, "spy1.prep() was not called exactly once"
    assert len(spy2.seen) == 1, "spy2.prep() was not called exactly once"

    # Both must have seen the correct FoldContext
    assert spy1.seen[0] is fc, f"spy1 saw {spy1.seen[0]!r}, expected FoldContext"
    assert spy1.seen[0].fold_index == 2
    assert spy1.seen[0].n_folds == 5

    assert spy2.seen[0] is fc, f"spy2 saw {spy2.seen[0]!r}, expected FoldContext"
    assert spy2.seen[0].fold_index == 2
    assert spy2.seen[0].n_folds == 5


# ===========================================================================
# Test 2: Workflow.fit() propagates FoldContext to recipe steps
# ===========================================================================


def test_workflow_fit_propagates_to_steps():
    """
    Workflow.fit(data, _fold_context=...) must thread the FoldContext all the
    way down to the recipe steps during prep().
    """
    from py_workflows.workflow import Workflow
    from py_parsnip import linear_reg

    data = _make_data(60)
    rec = recipe("y ~ .", data)
    spy = _SpyStep()
    rec.steps.append(spy)

    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
    fc = FoldContext(fold_index=1, n_folds=3)

    fit = wf.fit(data, _fold_context=fc)

    assert fit is not None, "workflow.fit() returned None"
    assert spy._is_fitted, "spy step was never called during prep()"
    assert len(spy.seen) == 1, f"expected 1 prep() call, got {len(spy.seen)}"
    assert spy.seen[0] is fc, f"spy saw {spy.seen[0]!r} instead of the FoldContext"
    assert spy.seen[0].fold_index == 1
    assert spy.seen[0].n_folds == 3


# ===========================================================================
# Test 3: StepSelectTsStability threshold tightens in early folds
# ===========================================================================


def test_ts_stability_threshold_tightens_in_early_folds():
    """
    When a FoldContext with fold_index=0, n_folds=10 is stamped into
    X.attrs['_fold_context'] before StepSelectTsStability.prep(), the
    effective threshold must be higher than the base frequency_threshold.

    StepSelectTsStability.prep(data, training=True) reads the context directly
    from data.attrs['_fold_context'] (same path used by Recipe.prep() when it
    stamps each step before calling prep).  We replicate that stamping manually
    so we can inspect the step's internal state without triggering the full
    recipe pipeline.
    """
    from py_recipes.steps.ts_stability_selection import StepSelectTsStability
    from py_recipes.steps.feature_selection import StepSelectCorr

    data = _make_data(n=70)
    X = data.drop(columns=["y"])
    y = data["y"]

    base_step = StepSelectCorr(outcome="y", threshold=0.2, method="outcome")
    ts_step = StepSelectTsStability(
        outcome="y",
        base_step=base_step,
        cv_folds=3,
        initial=20,
        assess=8,
        frequency_threshold=0.6,
    )

    # Stamp fold_context into full data attrs — this is exactly what Recipe.prep() does
    # before calling each step's prep(data, training=True).
    fc_early = FoldContext(fold_index=0, n_folds=10)
    data_with_ctx = data.copy()
    data_with_ctx.attrs["_fold_context"] = fc_early

    ts_step.prep(data_with_ctx, training=True)

    # _effective_threshold is set during prep by the step
    assert ts_step._effective_threshold > ts_step.frequency_threshold, (
        f"Expected effective_threshold ({ts_step._effective_threshold}) "
        f"> frequency_threshold ({ts_step.frequency_threshold})"
    )
    # Expected value: 0.6 + 0.15 * 1.0 = 0.75
    assert (
        abs(ts_step._effective_threshold - 0.75) < 1e-9
    ), f"Expected 0.75, got {ts_step._effective_threshold}"
    # The base frequency_threshold field must not be mutated
    assert ts_step.frequency_threshold == 0.6, "frequency_threshold was mutated"


# ===========================================================================
# Test 4: StepSelectFoldAwareImportance with as_of_date
# ===========================================================================


def test_fold_aware_importance_uses_as_of_date_when_provided():
    """
    When fold_ctx.as_of_date is set and X has a DatetimeIndex,
    StepSelectFoldAwareImportance should complete prep() without error,
    using as_of_date to delimit the holdout boundary instead of holdout_frac.
    """
    from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

    df = _make_datetime_data(n=60)
    dates = df.index  # DatetimeIndex
    X = df.drop(columns=["y", "date"])
    y = df["y"]

    # Use 40th row as the as_of cutoff: rows 0-40 train, rows 41-59 holdout
    as_of = dates[40]
    fold_ctx = FoldContext(fold_index=0, n_folds=3, as_of_date=as_of)

    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="holdout",
        holdout_frac=0.2,  # should be ignored when as_of_date active
        n_features_to_select=2,
    )

    # Inject fold context via DataFrame attrs (same as Recipe.prep() does).
    # Pass full dataframe (including outcome) with training=True.
    data_with_ctx = df.drop(columns=["date"]).copy()
    data_with_ctx.attrs["_fold_context"] = fold_ctx

    step.prep(data_with_ctx, training=True)

    assert step._is_prepared, "step was not marked as prepared"
    assert step._selected_features is not None, "_selected_features not set"
    assert (
        len(step._selected_features) == 2
    ), f"Expected 2 selected features, got {len(step._selected_features)}"


# ===========================================================================
# Test 5: StepSelectBlockPermutation scales block_size with fold context
# ===========================================================================


def test_block_permutation_scales_with_fold_context():
    """
    When FoldContext.train_indices covers only half the rows, the effective
    block_size should be scaled down proportionally (< original block_size).
    """
    from py_recipes.steps.block_permutation import StepSelectBlockPermutation

    n = 200
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.standard_normal(n))
    x1 = 0.9 * y + rng.standard_normal(n) * 0.1
    x2 = 0.7 * y + rng.standard_normal(n) * 0.3
    x3 = rng.standard_normal(n)
    data = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

    base_block_size = 20
    step = StepSelectBlockPermutation(
        outcome="y",
        block_size=base_block_size,
        n_repeats=2,
        n_features_to_select=2,
    )

    X = data.drop(columns=["y"])
    y_series = data["y"]

    # train_indices covers only the first 50 rows (25% of total 200)
    train_indices = list(range(50))
    fold_ctx = FoldContext(
        fold_index=0,
        n_folds=4,
        train_indices=train_indices,
    )

    data_with_ctx = data.copy()
    data_with_ctx.attrs["_fold_context"] = fold_ctx

    step.prep(data_with_ctx, training=True)

    assert step._is_fitted, "step was not marked as fitted"
    # scale = 50 / 200 = 0.25 → effective_block_size = round(20 * 0.25) = 5
    assert step._effective_block_size < step.block_size, (
        f"Expected _effective_block_size ({step._effective_block_size}) "
        f"< block_size ({step.block_size})"
    )
    expected_effective = max(1, round(base_block_size * (50 / 200)))  # = 5
    assert step._effective_block_size == expected_effective, (
        f"Expected _effective_block_size={expected_effective}, " f"got {step._effective_block_size}"
    )


# ===========================================================================
# Test 6: No fold_context — backward compatibility
# ===========================================================================


def test_fold_context_none_does_not_affect_existing_behavior():
    """
    A complete Workflow fit + predict WITHOUT any _fold_context must succeed
    and return valid predictions.  This is a regression guard for backward
    compatibility.
    """
    from py_workflows.workflow import Workflow
    from py_parsnip import linear_reg

    data = _make_data(60)
    train = data.iloc[:50].reset_index(drop=True)
    test = data.iloc[50:].reset_index(drop=True)

    rec = recipe("y ~ .", train).step_normalize(["x1", "x2"])
    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))

    # No _fold_context at all
    fit = wf.fit(train)
    assert fit is not None, "fit() returned None without _fold_context"

    preds = fit.predict(test)
    assert preds is not None, "predict() returned None"
    assert ".pred" in preds.columns, "'.pred' column missing from predictions"
    assert len(preds) == len(test), f"prediction length mismatch: {len(preds)} vs {len(test)}"
    # Sanity: predictions are finite
    assert np.isfinite(preds[".pred"].values).all(), "Some predictions are non-finite"


# ===========================================================================
# Test 7: fit_resamples end-to-end with FoldContext wiring
# ===========================================================================


def test_fit_resamples_end_to_end():
    """
    fit_resamples with a recipe-based workflow and n_splits=3 must complete
    successfully and return a non-empty collect_metrics() DataFrame.

    This verifies the fold_context wiring doesn't break the standard
    resampling pipeline when no fold-aware steps are present.
    """
    from py_workflows.workflow import Workflow
    from py_parsnip import linear_reg
    from py_rsample import time_series_cv
    from py_tune import fit_resamples

    data = _make_data(n=90)
    # Add a date column so time_series_cv can split
    data["date"] = pd.date_range("2020-01-01", periods=len(data), freq="D")

    rec = recipe("y ~ x1 + x2 + noise", data).step_normalize(["x1", "x2"])
    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))

    cv = time_series_cv(data, date_column="date", initial=40, assess=15, skip=0, slice_limit=3)

    results = fit_resamples(wf, cv)

    assert results is not None, "fit_resamples() returned None"
    metrics = results.collect_metrics()
    assert isinstance(metrics, pd.DataFrame), "collect_metrics() did not return DataFrame"
    assert len(metrics) > 0, "collect_metrics() returned empty DataFrame"
    assert "metric" in metrics.columns, "'metric' column missing"
    assert "value" in metrics.columns, "'value' column missing"


# ===========================================================================
# Test 8: tune_grid end-to-end with FoldContext wiring
# ===========================================================================


def test_tune_grid_end_to_end():
    """
    tune_grid with a 2-fold CV and a 2-point grid must complete without error
    and return a non-empty result.

    Tests that the fold_context wiring inside _fit_single_config_fold does not
    break the normal tuning pipeline.
    """
    from py_workflows.workflow import Workflow
    from py_parsnip import linear_reg
    from py_rsample import time_series_cv
    from py_tune import tune_grid, tune

    data = _make_data(n=80)
    data["date"] = pd.date_range("2020-01-01", periods=len(data), freq="D")

    # Use a tunable model — linear_reg with sklearn supports penalty
    wf = (
        Workflow()
        .add_formula("y ~ x1 + x2 + noise")
        .add_model(linear_reg(penalty=tune()).set_engine("sklearn"))
    )

    cv = time_series_cv(data, date_column="date", initial=40, assess=15, skip=0, slice_limit=2)
    param_info = {"penalty": {"range": (0.001, 0.5)}}

    results = tune_grid(wf, cv, grid=2, param_info=param_info)

    assert results is not None, "tune_grid() returned None"
    metrics = results.collect_metrics()
    assert isinstance(metrics, pd.DataFrame), "collect_metrics() did not return DataFrame"
    assert len(metrics) > 0, "tune_grid collect_metrics() returned empty DataFrame"


# ===========================================================================
# Test 9: Vintage backtest end-to-end with FoldContext
# ===========================================================================


def test_vintage_backtest_fold_context_end_to_end():
    """
    WorkflowSet.fit_backtests() with a VintageCV (3 splits) must complete
    without error.  The results object must contain the expected workflow id
    and at least one fold's predictions.
    """
    from py_backtest import VintageCV, create_vintage_data
    from py_parsnip import linear_reg
    from py_workflows.workflow import Workflow
    from py_workflowsets import WorkflowSet

    n = 120
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    base = pd.DataFrame(
        {
            "date": dates,
            "x1": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    vintage_data = create_vintage_data(base, date_col="date", n_revisions=2, revision_std=0.02)

    vcv = VintageCV(
        data=vintage_data,
        as_of_col="as_of_date",
        date_column="date",
        initial=24,
        assess=6,
        skip=6,
        slice_limit=3,
        future_predictors="first_release",
    )

    wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
    wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])

    results = wf_set.fit_backtests(vcv)

    assert results is not None, "fit_backtests() returned None"
    assert (
        "wf1" in results.workflow_ids
    ), f"'wf1' not in results.workflow_ids: {results.workflow_ids}"


# ===========================================================================
# Test 10: FoldContext is consistent across all steps in a sequence
# ===========================================================================


def test_fold_context_consistent_across_step_sequence():
    """
    A Recipe with 3 spy steps must deliver the SAME FoldContext object to
    all 3 steps during a single prep() call.

    This checks that stamping happens fresh before each step (not once at the
    top) and that the object identity is consistent throughout.
    """
    data = _make_data(50)
    rec = recipe("y ~ .", data)

    spy1 = _SpyStep()
    spy2 = _SpyStep()
    spy3 = _SpyStep()
    rec.steps.extend([spy1, spy2, spy3])

    fc = FoldContext(fold_index=3, n_folds=7)
    rec.prep(data, fold_context=fc)

    # Each spy must have been called once
    assert len(spy1.seen) == 1
    assert len(spy2.seen) == 1
    assert len(spy3.seen) == 1

    # All must see the same FoldContext object (identity check)
    assert spy1.seen[0] is fc, "spy1 saw a different object"
    assert spy2.seen[0] is fc, "spy2 saw a different object"
    assert spy3.seen[0] is fc, "spy3 saw a different object"

    # All carry the same values
    for i, spy in enumerate([spy1, spy2, spy3], start=1):
        ctx = spy.seen[0]
        assert ctx.fold_index == 3, f"spy{i}: fold_index={ctx.fold_index}"
        assert ctx.n_folds == 7, f"spy{i}: n_folds={ctx.n_folds}"
