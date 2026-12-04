"""Backtest truth/estimate alignment helpers for WorkflowSet evaluate paths.

LIB-GOD-WFSET slice 3: extracted from ``workflowset.py``. The public
``WorkflowSet`` / ``WorkflowSetResults`` API is unchanged;
``workflowset.py`` re-exports the names so in-tree imports
(``from py_workflowsets.workflowset import _align_backtest_truth``,
etc.) stay valid.

This module owns the module-level backtest alignment cluster:

* ``_compute_metrics_with_train`` — thread ``train=`` only when the
  metric callable accepts it
* ``_align_backtest_truth`` — slice truth to rows that survived recipe
  baking
* ``_trim_to_common_length`` — prefix-trim mismatched truth/estimate
  vectors (warns when it trims)
* ``_fallback_outcome_col`` — pick the outcome column when it cannot be
  parsed from the fitted preprocessor

``WorkflowSetResults.desirability()`` / ``pareto()`` method bodies and
the ``_tune_workflows_parallel`` results-constructing orchestrator stay
in ``workflowset.py`` (circular-import risk if moved). Tune fan-out
helpers that do not construct results live in ``tune_fanout.py``
(slice 4). Ranking helpers live in ``ranking.py`` (slice 1); the
Derringer ramp lives in ``derringer.py`` (slice 2).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .parallel_utils import align_truth_to_baked


def _compute_metrics_with_train(metrics, truth, estimate, train=None):
    """Call ``metrics(truth, estimate)`` threading ``train`` when supported.

    Scale-free TS metrics (mase/rmsse) and metric_set results accept a ``train``
    keyword carrying the fold's training-outcome series; plain metrics
    (rmse, mae, ...) do not. We only pass ``train`` when the callable can accept
    it so a mixed metric set never raises ``TypeError``.
    """
    if train is not None:
        import inspect

        try:
            sig = inspect.signature(metrics)
            accepts_train = "train" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_train = False
        if accepts_train:
            return metrics(truth, estimate, train=train)
    return metrics(truth, estimate)


def _align_backtest_truth(fit, test, predictions, outcome_col):
    """Align backtest truth to the rows that survived recipe baking.

    Mirrors the ``fit_resamples`` CV path: when a recipe drops rows (e.g.
    ``step_lag`` + ``step_naomit``) the prediction vector is shorter than the
    raw ``test`` split, so comparing ``test[outcome].values`` to
    ``predictions['.pred'].values`` would silently misalign (or crash on a
    shape mismatch). We re-bake the test predictors (without the outcome) to
    recover the surviving index and slice the matching truth values.

    Returns ``(truth_series, aligned_test_df)`` where ``aligned_test_df`` is
    the subset of ``test`` whose rows survived baking (or the full ``test``
    when no alignment was needed/possible), so callers can also recover the
    aligned ``actual`` column.
    """
    from py_recipes.recipe import PreparedRecipe

    if len(predictions) < len(test) and hasattr(fit, "pre") and isinstance(fit.pre, PreparedRecipe):
        test_pred_only = test.drop(columns=[outcome_col], errors="ignore")
        try:
            baked_test = fit.pre.bake(test_pred_only)
        except Exception:
            baked_test = None
        if baked_test is not None and baked_test.index.isin(test.index).all():
            truth = align_truth_to_baked(test, baked_test, outcome_col)
            truth = pd.Series(np.asarray(truth), name="truth")
            aligned_test = test.loc[baked_test.index]
            return truth, aligned_test

    # Non-recipe preprocessors (formula / forge) can also drop rows, and not
    # only trailing ones. When the predictions carry an index that is a unique
    # subset of the test index, pair truth with predictions by that index; a
    # prefix trim would mispair rows when a leading row was dropped.
    if len(predictions) < len(test):
        pred_index = predictions.index
        if (
            pred_index.is_unique
            and test.index.is_unique
            and pred_index.isin(test.index).all()
            and outcome_col in test.columns
        ):
            aligned_test = test.loc[pred_index]
            truth = pd.Series(aligned_test[outcome_col].values, name="truth")
            return truth, aligned_test

    truth = pd.Series(test[outcome_col].values, name="truth")
    return truth, test


def _fallback_outcome_col(test, predictions, resamples, group_col=None):
    """Choose the outcome column when it cannot be parsed from the fitted preprocessor.

    Preference order: the resamples' declared ``outcome_col`` (``VintageCV``
    stores it) when it is a column of ``test``; otherwise the first numeric,
    non-datetime column that is not a prediction column (warning when several
    candidates exist). Returns ``None`` when nothing qualifies.
    """
    declared = getattr(resamples, "outcome_col", None)
    if isinstance(declared, str) and declared in test.columns:
        return declared

    candidate_cols = [
        col
        for col in test.columns
        if (
            col not in predictions.columns
            and not col.startswith(".pred")
            and col != group_col
            and not pd.api.types.is_datetime64_any_dtype(test[col])
            and pd.api.types.is_numeric_dtype(test[col])
        )
    ]
    if len(candidate_cols) > 1:
        warnings.warn(
            f"Multiple numeric columns found as potential outcomes: {candidate_cols}. "
            f"Using '{candidate_cols[0]}' as the outcome column. "
            f"To avoid ambiguity, specify the outcome column explicitly in the formula "
            f"or pass outcome_col= to VintageCV.",
            UserWarning,
            stacklevel=3,
        )
    return candidate_cols[0] if candidate_cols else None


def _trim_to_common_length(truth, estimate):
    """Trim ``truth``/``estimate`` to their common leading length when they differ.

    Index-based alignment handles the row-dropping (shorter-prediction) case.
    A raw-path TS model may instead forecast MORE steps than there are test
    rows, leaving the two vectors with different lengths. The backtest test
    rows are contiguous and time-ordered, so their leading ``min(len)`` rows
    correspond one-to-one; we align by truncating both to that common prefix
    rather than passing mismatched vectors to yardstick (which crashes the
    fold). No-op when lengths already match.
    """
    n_truth = len(truth)
    n_est = len(estimate)
    if n_truth == n_est:
        return truth, estimate
    n = min(n_truth, n_est)
    warnings.warn(
        f"Backtest truth ({n_truth} rows) and predictions ({n_est} rows) differ in "
        f"length and could not be aligned by index; pairing the first {n} rows of "
        "each by position. Metrics are only valid if the dropped/extra rows are "
        "trailing.",
        UserWarning,
        stacklevel=2,
    )
    truth_aligned = truth.iloc[:n] if hasattr(truth, "iloc") else truth[:n]
    estimate_aligned = estimate.iloc[:n] if hasattr(estimate, "iloc") else estimate[:n]
    return truth_aligned, estimate_aligned
