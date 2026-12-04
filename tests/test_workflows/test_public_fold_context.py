"""Workflow.fit / fit_global take a public fold_context=; _fold_context stays an alias."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.fold_context import FoldContext
from py_workflows import workflow


class _Spy:
    def __init__(self):
        self.seen = []
        self._cols = None

    def prep(self, X, training=True):
        self.seen.append(X.attrs.get("_fold_context"))
        self._cols = list(X.columns)
        return self

    def bake(self, X):
        return X[[c for c in self._cols if c in X.columns]] if self._cols else X


def _data():
    rng = np.random.default_rng(0)
    frames = []
    for g in ("a", "b"):
        x = rng.uniform(1, 5, 60)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=60),
                    "grp": g,
                    "x": x,
                    "y": 3 + 2 * x + rng.normal(0, 0.2, 60),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _wf(df):
    rec = recipe("y ~ x + grp", df)
    spy = _Spy()
    rec.steps.append(spy)
    return workflow().add_recipe(rec).add_model(linear_reg()), spy


@pytest.mark.parametrize("kw", ["fold_context", "_fold_context"])
def test_fit_threads_fold_context(kw):
    df = _data()
    fc = FoldContext(fold_index=1, n_folds=3)
    wf, spy = _wf(df)
    wf.fit(df[df.grp == "a"], **{kw: fc})
    assert spy.seen[0] is fc


@pytest.mark.parametrize("kw", ["fold_context", "_fold_context"])
def test_fit_global_threads_fold_context(kw):
    df = _data()
    fc = FoldContext(fold_index=2, n_folds=3)
    wf, spy = _wf(df)
    wf.fit_global(df, group_col="grp", **{kw: fc})
    assert spy.seen[0] is fc


def test_both_given_raises_type_error():
    df = _data()
    wf, _ = _wf(df)
    with pytest.raises(TypeError, match="fold_context"):
        wf.fit(df, fold_context=FoldContext(0, 2), _fold_context=FoldContext(1, 2))
    with pytest.raises(TypeError, match="fold_context"):
        wf.fit_global(
            df, group_col="grp", fold_context=FoldContext(0, 2), _fold_context=FoldContext(1, 2)
        )


def test_no_fold_context_is_unchanged():
    df = _data()
    wf, spy = _wf(df)
    wf.fit(df)
    assert spy.seen == [None]
