"""
Regression tests for W2/W4 (ultra-review 2026-06-12): WorkflowSet.fit_nested_resamples(
flatten_folds=True) was broken end-to-end.

W2 had two failure modes:
  (a) The default ``metric_set(...)`` is a single callable, not an iterable. The
      flatten_folds fold loop did ``for metric_fn in metrics:`` → every fold raised
      ``'function' object is not iterable`` (caught, printed as warnings) → 0 folds
      succeeded → empty results.
  (b) Even when an explicit metric LIST was passed, per-fold metrics were emitted in
      WIDE format ({metric_name: value}), so the downstream
      ``WorkflowSetNestedResamples.collect_metrics()`` (which groups on a 'metric'
      column) raised ``KeyError: 'metric'``.

W4: the flatten_folds fold loop passed no ``_fold_context`` to ``Workflow.fit()``, so
fold-aware recipe steps saw ``None`` instead of a ``FoldContext(fold_index, n_folds)``.

The fix routes the flatten_folds path through the shared ``_compute_metrics_with_train``
helper (long-format output) and threads a ``FoldContext`` like the non-flatten path.
"""

import unittest.mock as mock

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes.fold_context import FoldContext
from py_rsample import time_series_cv
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse


def _create_panel_data(n_per_group=60, groups=("USA", "Germany")):
    """Small multi-group panel for nested CV."""
    rng = np.random.default_rng(42)
    frames = []
    for country in groups:
        frames.append(
            pd.DataFrame(
                {
                    "country": [country] * n_per_group,
                    "date": pd.date_range("2020-01-01", periods=n_per_group, freq="D"),
                    "x1": rng.standard_normal(n_per_group) * 10 + 50,
                    "y": rng.standard_normal(n_per_group) * 100 + 500,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _cv_by_group(data, groups=("USA", "Germany")):
    cv = {}
    for country in groups:
        country_data = data[data["country"] == country]
        cv[country] = time_series_cv(
            country_data,
            date_column="date",
            initial="40 days",
            assess="10 days",
        )
    return cv


# ---------------------------------------------------------------------------
# W2 (a) — DEFAULT metric_set: non-empty results + collect_metrics() long format
# ---------------------------------------------------------------------------


def test_flatten_folds_default_metric_set_non_empty():
    """flatten_folds=True with the DEFAULT metric_set must not return empty results."""
    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])
    cv = _cv_by_group(data)

    results = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        flatten_folds=True,
        n_jobs=2,
    )

    # The bug returned 0 results (every fold raised "'function' object is not iterable").
    assert len(results.results) == 2  # 1 workflow x 2 groups

    cm = results.collect_metrics()
    # collect_metrics must succeed and return LONG-format rows with a 'metric' column.
    assert isinstance(cm, pd.DataFrame)
    assert not cm.empty
    assert "metric" in cm.columns
    assert "mean" in cm.columns
    # Default metric_set is metric_set(rmse, mae, r_squared).
    assert {"rmse", "mae", "r_squared"}.issubset(set(cm["metric"].unique()))


def test_flatten_folds_fold_metrics_are_long_format():
    """Per-(workflow, group) fold_metrics must be long format with metric/value columns."""
    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])
    cv = _cv_by_group(data)

    results = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        flatten_folds=True,
        n_jobs=2,
    )

    assert results.results, "flatten_folds returned no results"
    for result in results.results:
        fm = result["fold_metrics"]
        assert "metric" in fm.columns
        assert "value" in fm.columns
        assert "fold" in fm.columns


# ---------------------------------------------------------------------------
# W2 (b) — explicit metric LIST: collect_metrics() must NOT raise KeyError('metric')
# ---------------------------------------------------------------------------


def test_flatten_folds_explicit_metric_list_collect_metrics_ok():
    """Explicit metric LIST must produce long format (no KeyError: 'metric')."""
    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])
    cv = _cv_by_group(data)

    results = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        metrics=[rmse, mae],  # bare list, not metric_set(...)
        flatten_folds=True,
        n_jobs=2,
    )

    assert len(results.results) == 2

    # The bug raised KeyError('metric') here because fold_metrics were wide.
    cm = results.collect_metrics()
    assert isinstance(cm, pd.DataFrame)
    assert not cm.empty
    assert "metric" in cm.columns
    assert set(cm["metric"].unique()) == {"rmse", "mae"}


def test_flatten_folds_explicit_metric_set_callable_ok():
    """An explicit metric_set(...) callable also works end-to-end."""
    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])
    cv = _cv_by_group(data)

    results = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        metrics=metric_set(rmse, mae),
        flatten_folds=True,
        n_jobs=2,
    )

    cm = results.collect_metrics()
    assert "metric" in cm.columns
    assert set(cm["metric"].unique()) == {"rmse", "mae"}


# ---------------------------------------------------------------------------
# W2 — flatten vs non-flatten parity: same metrics, same shape of collect_metrics
# ---------------------------------------------------------------------------


def test_flatten_and_nonflatten_collect_metrics_parity():
    """flatten_folds and non-flatten paths produce the same long-format metric set."""
    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])
    cv = _cv_by_group(data)

    flat = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        metrics=metric_set(rmse, mae),
        flatten_folds=True,
        n_jobs=2,
    ).collect_metrics()

    nonflat = wf_set.fit_nested_resamples(
        resamples=cv,
        group_col="country",
        metrics=metric_set(rmse, mae),
        flatten_folds=False,
        n_jobs=1,
    ).collect_metrics()

    assert set(flat["metric"].unique()) == set(nonflat["metric"].unique())
    assert set(flat["group"].unique()) == set(nonflat["group"].unique())


# ---------------------------------------------------------------------------
# W4 — FoldContext is threaded through Workflow.fit() on the flatten_folds path
# ---------------------------------------------------------------------------


def test_flatten_folds_threads_fold_context():
    """The flatten_folds fold helper must pass a FoldContext(fold_index, n_folds)
    to Workflow.fit().

    The fold helper ``_fit_single_fold_for_group`` is the unit the flatten_folds
    path parallelizes over (one call per workflow x group x fold). It is invoked
    in-process here so an in-process spy on ``Workflow.fit`` observes the call —
    running through ``fit_nested_resamples(n_jobs=2)`` would dispatch the worker
    to a separate process where the monkeypatch does not apply.
    """
    from py_workflows.workflow import Workflow

    data = _create_panel_data()
    wf_set = WorkflowSet.from_cross(formulas=["y ~ x1"], models=[linear_reg()])

    # Build one (group's) fold's train/test exactly as the flatten path does.
    usa = data[data["country"] == "USA"]
    cv = time_series_cv(usa, date_column="date", initial="40 days", assess="10 days")
    n_folds = len(cv)
    assert n_folds >= 1
    rsplit = list(cv)[0]
    train_data = rsplit.training().drop(columns=["country"], errors="ignore")
    test_data = rsplit.testing().drop(columns=["country"], errors="ignore")

    wf_id, wf = next(iter(wf_set.workflows.items()))

    captured = {}
    original_fit = Workflow.fit

    def spy_fit(self, train, *args, **kwargs):
        captured["fold_context"] = kwargs.get("_fold_context")
        return original_fit(self, train, *args, **kwargs)

    with mock.patch.object(Workflow, "fit", spy_fit):
        result, err = wf_set._fit_single_fold_for_group(
            wf_id,
            wf,
            "USA",
            fold_idx=0,
            train_data=train_data,
            test_data=test_data,
            metrics=metric_set(rmse, mae),
            prepared_recipe=None,
            n_folds=n_folds,
        )

    assert err is None, f"Fold helper raised: {err}"
    ctx = captured.get("fold_context")
    assert ctx is not None, "FoldContext was not threaded through Workflow.fit()"
    assert isinstance(ctx, FoldContext)
    assert ctx.fold_index == 0
    assert ctx.n_folds == n_folds
