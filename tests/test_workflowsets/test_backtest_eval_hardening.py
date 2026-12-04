"""Backtest evaluation hardening: docstring examples, partial-failure warning,
outcome_col tie-break, and index-based truth alignment for non-recipe fits."""

from __future__ import annotations

import contextlib
import doctest
import io
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_workflows.workflow import WorkflowFit
from py_workflowsets import WorkflowSet
from py_workflowsets.backtest_align import (
    _align_backtest_truth,
    _fallback_outcome_col,
    _trim_to_common_length,
)
from py_yardstick import metric_set, rmse


def _panel(regions=("north", "south"), n_months=48):
    rng = np.random.default_rng(3)
    dates = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    rows = []
    for g in regions:
        for d in dates:
            x = rng.normal()
            for r in range(2):
                rows.append(
                    {
                        "date": d,
                        "as_of_date": d + pd.DateOffset(months=1 + r),
                        "region": g,
                        "x1": x + 0.01 * r,
                        "x2": rng.normal(),
                        "y": 2 * x + rng.normal(0, 0.1),
                    }
                )
    return pd.DataFrame(rows)


def _cv(df, **kw):
    return VintageCV(
        df,
        as_of_col="as_of_date",
        date_column="date",
        initial=24,
        assess=3,
        outcome_col="y",
        future_predictors="persistence",
        **kw,
    )


# --------------------------------------------------------------------------- #
# A2-10: docstring examples run
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "method,grouped", [("fit_backtests_grouped", True), ("fit_backtests", False)]
)
def test_docstring_example_runs(method, grouped):
    examples = doctest.DocTestParser().get_examples(getattr(WorkflowSet, method).__doc__)
    assert len(examples) >= 8
    df = _panel()
    if not grouped:
        df = df[df.region == "north"].drop(columns="region")
    g = {"vintage_df": df, "linear_reg": linear_reg, "rand_forest": rand_forest}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for e in examples:
            exec(compile(e.source, "<docstring>", "exec"), g)
    assert not g["results"].errors


# --------------------------------------------------------------------------- #
# A2-14: partial failure -> one aggregated UserWarning, no stdout
# --------------------------------------------------------------------------- #
def _two_wf_set():
    return WorkflowSet.from_cross(preproc=["y ~ x1", "y ~ no_such_col"], models=[linear_reg()])


def _run_partial(grouped, **kw):
    df = _panel()
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        if grouped:
            res = _two_wf_set().fit_backtests_grouped(
                _cv(df, group_col="region"), group_col="region", metrics=metric_set(rmse), **kw
            )
        else:
            res = _two_wf_set().fit_backtests(
                _cv(df[df.region == "north"]), metrics=metric_set(rmse), **kw
            )
    hits = [w for w in caught if issubclass(w.category, UserWarning) and "failed" in str(w.message)]
    return res, hits, buf.getvalue()


@pytest.mark.parametrize("grouped", [False, True])
def test_partial_failure_warns_once(grouped):
    res, hits, out = _run_partial(grouped)
    assert res.errors and res.results
    assert len(hits) == 1
    assert "of" in str(hits[0].message) and "no_such_col" in str(hits[0].message)
    assert "Warning:" not in out


@pytest.mark.parametrize("grouped", [False, True])
def test_partial_failure_silent_when_suppressed(grouped):
    res, hits, out = _run_partial(grouped, suppress_warnings=True)
    assert res.errors and res.results
    assert hits == []
    assert "Warning:" not in out


# --------------------------------------------------------------------------- #
# A2-15: declared outcome_col beats first-numeric fallback
# --------------------------------------------------------------------------- #
class _PerfectFit(WorkflowFit):
    def __init__(self):
        pass

    def extract_preprocessor(self):
        return None

    def predict(self, test):
        return pd.DataFrame({".pred": test["y"].values})


class _PerfectWf:
    def fit(self, train, _fold_context=None):
        return _PerfectFit()


def test_backtest_uses_declared_outcome_col():
    df = _panel(regions=("north",))
    df.insert(0, "a", np.random.default_rng(0).normal(size=len(df)) * 100)
    cv = _cv(df)
    wfs = WorkflowSet(workflows={"w": _PerfectWf()}, info=pd.DataFrame({"wflow_id": ["w"]}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res, err = wfs._fit_single_workflow_backtest("w", wfs.workflows["w"], cv, metric_set(rmse))
    assert err is None and res["folds"]
    for f in res["folds"]:
        m = f["metrics"]
        assert float(m.loc[m["metric"] == "rmse", "value"].iloc[0]) < 1e-9
    assert not [w for w in caught if "Multiple numeric columns" in str(w.message)]


def test_fallback_outcome_col_precedence_and_ambiguity_warning():
    test = pd.DataFrame({"a": [1.0, 2.0], "y": [3.0, 4.0], "g": ["u", "v"]})
    preds = pd.DataFrame({".pred": [1.0, 2.0]})
    assert _fallback_outcome_col(test, preds, SimpleNamespace(outcome_col="y")) == "y"
    # declared column absent from test -> first-numeric fallback, with warning
    with pytest.warns(UserWarning, match="Multiple numeric columns"):
        assert _fallback_outcome_col(test, preds, SimpleNamespace(outcome_col="zzz")) == "a"
    # group column is never a candidate when group_col is given
    t2 = pd.DataFrame({"gid": [1, 2], "y": [3.0, 4.0]})
    assert _fallback_outcome_col(t2, preds, SimpleNamespace(), group_col="gid") == "y"
    assert _fallback_outcome_col(pd.DataFrame({"s": ["a", "b"]}), preds, SimpleNamespace()) is None


# --------------------------------------------------------------------------- #
# A2-20: index-based truth alignment for non-recipe preprocessors
# --------------------------------------------------------------------------- #
def test_align_truth_by_prediction_index_for_formula_fit():
    test = pd.DataFrame(
        {"y": np.arange(10.0, 15.0), "x": [np.nan, 1, 2, 3, 4]}, index=pd.RangeIndex(100, 105)
    )
    preds = pd.DataFrame({".pred": [1.0, 2.0, 3.0, 4.0]}, index=test.index[1:])
    truth, aligned = _align_backtest_truth(SimpleNamespace(pre="formula"), test, preds, "y")
    assert list(truth.values) == [11.0, 12.0, 13.0, 14.0]
    assert list(aligned.index) == [101, 102, 103, 104]


def test_align_truth_with_real_formula_fit_dropping_leading_row():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame({"x": rng.normal(size=30)})
    tr["y"] = 2 * tr["x"]
    te = pd.DataFrame({"x": [np.nan, 1, 2, 3, 4.0]}, index=range(30, 35))
    te["y"] = [10, 11, 12, 13, 14.0]
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(tr)
    preds = fit.predict(te)
    truth, aligned = _align_backtest_truth(fit, te, preds, "y")
    assert len(preds) == 4
    assert list(truth.values) == [11.0, 12.0, 13.0, 14.0]


def test_align_truth_unrelated_index_falls_back_to_positional():
    test = pd.DataFrame({"y": [1.0, 2.0, 3.0]}, index=[5, 6, 7])
    preds = pd.DataFrame({".pred": [1.0, 2.0]})  # RangeIndex 0..1, not a subset of test.index
    truth, aligned = _align_backtest_truth(SimpleNamespace(pre="x"), test, preds, "y")
    assert len(truth) == 3 and aligned is test


def test_align_truth_duplicate_prediction_index_not_used():
    test = pd.DataFrame({"y": [1.0, 2.0, 3.0]}, index=[0, 1, 2])
    preds = pd.DataFrame({".pred": [1.0, 2.0]}, index=[1, 1])
    truth, aligned = _align_backtest_truth(SimpleNamespace(pre="x"), test, preds, "y")
    assert len(truth) == 3 and aligned is test


def test_trim_warns_only_when_trimming():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t, e = _trim_to_common_length(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]))
    assert len(t) == len(e) == 2
    with pytest.warns(UserWarning, match="first 2 rows"):
        t, e = _trim_to_common_length(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0]))
    assert len(t) == len(e) == 2
