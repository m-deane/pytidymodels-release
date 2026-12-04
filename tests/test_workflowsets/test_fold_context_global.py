"""FoldContext plumbing on the fit_global / fit_global_resamples / cached-recipe paths.

ultra_review_2026-06-12 W4: ``Workflow.fit_global`` accepted no ``_fold_context``,
so ``WorkflowSet.fit_global_resamples`` fitted every fold with fold-aware recipe
steps seeing ``None``. A cached (pre-prepped) recipe also kept whatever
``fold_context`` it was prepped with, and ``pre_prep_recipes=True`` prepped once
on the LAST fold's training data and reused that recipe for every earlier fold
(temporal leak on expanding windows). Fix: thread ``FoldContext`` through all of
them and prep each fold's recipe on that fold's own training rows.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.fold_context import FoldContext
from py_rsample import time_series_cv, time_series_global_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse


class _SpyStep:
    """Recipe step recording the FoldContext and row count seen in prep()."""

    def __init__(self):
        self.seen = []  # (fold_context, n_rows)
        self._cols = None

    def prep(self, X, training=True):
        self.seen.append((X.attrs.get("_fold_context"), len(X)))
        self._cols = list(X.columns)
        return self

    def bake(self, X):
        return X[[c for c in self._cols if c in X.columns]] if self._cols else X


def _panel(n=80, groups=("a", "b"), seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for g in groups:
        x = rng.uniform(1, 5, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                    "grp": g,
                    "x": x,
                    "y": 3 + 2 * x + rng.normal(0, 0.2, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _spy_workflow(df):
    rec = recipe("y ~ x + grp", df)
    spy = _SpyStep()
    rec.steps.append(spy)
    return workflow().add_recipe(rec).add_model(linear_reg()), spy


def test_fit_global_threads_fold_context():
    df = _panel()
    wf, spy = _spy_workflow(df)
    fc = FoldContext(fold_index=2, n_folds=5)
    wf.fit_global(df, group_col="grp", _fold_context=fc)
    assert len(spy.seen) == 1
    assert spy.seen[0][0] is fc


def test_fit_global_threads_fold_context_formula_path_signature():
    """Formula workflows accept the keyword too (no-op, but must not raise)."""
    df = _panel()
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    fit = wf.fit_global(df, group_col="grp", _fold_context=FoldContext(0, 1))
    assert fit.is_global_fit


def test_fit_global_resamples_threads_per_fold_context():
    df = _panel()
    wf, spy = _spy_workflow(df)
    ws = WorkflowSet.from_workflows([("w", wf)])
    cv = time_series_global_cv(
        df, date_column="date", group_col="grp", initial="40 days", assess="10 days"
    )
    n_folds = len(cv["a"])
    assert n_folds >= 2
    ws.fit_global_resamples(
        data=df,
        resamples=cv,
        group_col="grp",
        metrics=metric_set(rmse),
        n_jobs=1,
    )
    ctxs = [c for c, _ in spy.seen]
    assert all(isinstance(c, FoldContext) for c in ctxs), ctxs
    assert {c.fold_index for c in ctxs} == set(range(n_folds))
    assert all(c.n_folds == n_folds for c in ctxs)


def _nested_cv(df, groups=("a", "b")):
    return {
        g: time_series_cv(
            df[df["grp"] == g], date_column="date", initial="40 days", assess="10 days"
        )
        for g in groups
    }


def test_pre_prep_is_per_fold_not_last_fold():
    df = _panel()
    wf, spy = _spy_workflow(df.drop(columns=["grp"]))
    ws = WorkflowSet.from_workflows([("w", wf)])
    cv = _nested_cv(df)
    prepped = ws._pre_prep_recipes_per_fold(cv, group_col="grp")
    assert spy.seen == []  # the caller's recipe is never prepped in place
    folds = prepped["a"]["w"]
    assert len(folds) == len(cv["a"]) >= 2
    for i, p in enumerate(folds):
        assert isinstance(p.fold_context, FoldContext)
        assert p.fold_context.fold_index == i
        assert p.fold_context.n_folds == len(folds)
    # each fold prepped on its own (expanding) training rows; the recipe is
    # deep-copied per fold, so read each fold's own copy of the spy step
    rows = [p.prepared_steps[-1].seen[-1][1] for p in folds]
    n_train = [len(s.training()) for s in cv["a"]]
    assert rows == n_train
    assert len(set(n_train)) > 1


def test_cached_recipe_gets_current_fold_context():
    df = _panel()
    wf, _ = _spy_workflow(df.drop(columns=["grp"]))
    ws = WorkflowSet.from_workflows([("w", wf)])
    cv = _nested_cv(df)
    train = cv["a"][0].training().drop(columns=["grp"])
    test = cv["a"][0].testing().drop(columns=["grp"])
    stale = wf.preprocessor.prep(train, fold_context=FoldContext(fold_index=9, n_folds=10))
    res, err = ws._fit_single_fold_for_group(
        "w", wf, "a", 0, train, test, metric_set(rmse), prepared_recipe=stale, n_folds=4
    )
    assert err is None, err
    assert stale.fold_context.fold_index == 9  # caller's object untouched
    # the fit baked with the current fold's context
    captured = {}
    orig = type(wf).fit

    def spy_fit(self, data, *a, **k):
        out = orig(self, data, *a, **k)
        captured["ctx"] = out.pre.fold_context if hasattr(out, "pre") else None
        return out

    type(wf).fit = spy_fit
    try:
        ws._fit_single_fold_for_group(
            "w", wf, "a", 0, train, test, metric_set(rmse), prepared_recipe=stale, n_folds=4
        )
    finally:
        type(wf).fit = orig
    assert captured["ctx"] is not None
    assert (captured["ctx"].fold_index, captured["ctx"].n_folds) == (0, 4)


class _SelfMutatingStep:
    """A step whose prep() stores fitted state on itself and returns self."""

    def prep(self, X, training=True):
        self.n_rows_ = len(X)
        return self

    def bake(self, X):
        return X


def test_per_fold_prep_keeps_each_folds_own_fitted_state():
    # A step that mutates itself in prep() must not leave every cached fold
    # holding the last fold's fit (expanding windows would leak later rows).
    df = _panel()
    rec = recipe("y ~ x + grp", df.drop(columns=["grp"]))
    rec.steps.append(_SelfMutatingStep())
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    ws = WorkflowSet.from_workflows([("w", wf)])
    cv = _nested_cv(df)
    folds = ws._pre_prep_recipes_per_fold(cv, group_col="grp")["a"]["w"]
    seen = [p.prepared_steps[-1].n_rows_ for p in folds]
    expected = [len(s.training()) for s in cv["a"]]
    assert seen == expected
    assert len(set(seen)) > 1
