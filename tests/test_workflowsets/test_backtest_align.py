"""LIB-GOD-WFSET slice 3: backtest alignment helpers live in backtest_align.py.

``workflowset.py`` re-exports ``_compute_metrics_with_train``,
``_align_backtest_truth``, and ``_trim_to_common_length`` so
``from py_workflowsets.workflowset import _align_backtest_truth``
(and the other in-tree private helper imports) stay valid.

``WorkflowSet.fit_backtests`` stays the public API. End-to-end coverage
stays in ``test_w7w9_alignment_autoplot.py`` and
``test_metrics_train_threading_r02.py``. These tests lock the extracted
helpers themselves and do not require a fitted WorkflowSet.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import py_workflowsets.workflowset as workflowset_mod
from py_workflowsets.backtest_align import (
    _align_backtest_truth as _align_backtest_truth_mod,
    _compute_metrics_with_train as _compute_metrics_with_train_mod,
    _trim_to_common_length as _trim_to_common_length_mod,
)
from py_workflowsets.workflowset import (
    _align_backtest_truth,
    _compute_metrics_with_train,
    _trim_to_common_length,
)


# --------------------------------------------------------------------------- #
# LIB-GOD-WFSET slice 3: helpers live in backtest_align.py, re-exported
# --------------------------------------------------------------------------- #
class TestBacktestAlignModuleReexport:
    def test_workflowset_reexports_helpers(self):
        """Source-level lock: import stays in workflowset.py."""
        src = (
            Path(__file__).resolve().parents[2] / "py_workflowsets" / "workflowset.py"
        ).read_text(encoding="utf-8")
        assert "from .backtest_align import" in src
        assert "_align_backtest_truth" in src
        assert "_compute_metrics_with_train" in src
        assert "_trim_to_common_length" in src

    def test_functions_are_same_objects(self):
        assert _align_backtest_truth is _align_backtest_truth_mod
        assert _compute_metrics_with_train is _compute_metrics_with_train_mod
        assert _trim_to_common_length is _trim_to_common_length_mod

    def test_names_remain_on_workflowset_module(self):
        assert hasattr(workflowset_mod, "_align_backtest_truth")
        assert hasattr(workflowset_mod, "_compute_metrics_with_train")
        assert hasattr(workflowset_mod, "_trim_to_common_length")
        assert workflowset_mod._align_backtest_truth is _align_backtest_truth_mod
        assert workflowset_mod._compute_metrics_with_train is _compute_metrics_with_train_mod
        assert workflowset_mod._trim_to_common_length is _trim_to_common_length_mod


# --------------------------------------------------------------------------- #
# _compute_metrics_with_train
# --------------------------------------------------------------------------- #
class TestComputeMetricsWithTrain:
    def test_omits_train_when_callable_has_no_train_param(self):
        seen = {}

        def metric(truth, estimate):
            seen["called"] = (list(truth), list(estimate))
            return "ok"

        out = _compute_metrics_with_train(metric, [1, 2], [1.1, 2.1], train=[0, 1])
        assert out == "ok"
        assert "train" not in seen

    def test_threads_train_when_param_is_present(self):
        seen = {}

        def metric(truth, estimate, train=None):
            seen["train"] = train
            return "ok"

        out = _compute_metrics_with_train(metric, [1], [1], train=[9, 8])
        assert out == "ok"
        assert seen["train"] == [9, 8]

    def test_threads_train_when_callable_accepts_var_keyword(self):
        seen = {}

        def metric(truth, estimate, **kwargs):
            seen["kwargs"] = kwargs
            return "ok"

        out = _compute_metrics_with_train(metric, [1], [1], train=[7])
        assert out == "ok"
        assert seen["kwargs"] == {"train": [7]}

    def test_train_none_calls_without_train_kwarg(self):
        # When train is None the helper must call metrics(truth, estimate)
        # even if the callable *could* accept train.
        called = {}

        def metric_ok(truth, estimate):
            called["ok"] = True
            return truth

        out = _compute_metrics_with_train(metric_ok, [1, 2], [1, 2], train=None)
        assert called["ok"] is True
        assert out == [1, 2]

    def test_uninspectable_callable_falls_back_without_train(self):
        """inspect.signature TypeError/ValueError must not forward train=."""
        seen = {}

        class Uninspectable:
            def __call__(self, truth, estimate, **kwargs):
                seen["kwargs"] = kwargs
                return (truth, estimate)

            @property
            def __signature__(self):
                raise ValueError("no signature")

        out = _compute_metrics_with_train(Uninspectable(), [1], [2], train=[9])
        assert out == ([1], [2])
        assert seen["kwargs"] == {}


# --------------------------------------------------------------------------- #
# _align_backtest_truth
# --------------------------------------------------------------------------- #
class TestAlignBacktestTruth:
    def _frame(self, n=5, start=0):
        idx = pd.RangeIndex(start, start + n)
        return pd.DataFrame(
            {"y": np.arange(n, dtype=float) + 10.0, "x": np.arange(n, dtype=float)},
            index=idx,
        )

    def test_equal_length_returns_raw_truth_and_full_test(self):
        test = self._frame(4)
        preds = pd.DataFrame({".pred": [1.0, 2.0, 3.0, 4.0]})
        fit = SimpleNamespace()  # no PreparedRecipe
        truth, aligned = _align_backtest_truth(fit, test, preds, "y")
        pd.testing.assert_series_equal(truth, pd.Series(test["y"].values, name="truth"))
        assert aligned is test

    def test_shorter_preds_without_prepared_recipe_falls_back(self):
        test = self._frame(4)
        preds = pd.DataFrame({".pred": [1.0, 2.0]})
        fit = SimpleNamespace(pre="not-a-recipe")
        truth, aligned = _align_backtest_truth(fit, test, preds, "y")
        # predictions' index (0, 1) is a subset of test's, so truth is aligned by
        # index rather than returned as the full split
        assert list(truth.values) == pytest.approx([10.0, 11.0])
        assert list(aligned.index) == [0, 1]

    def test_bake_success_slices_surviving_rows(self):
        from py_recipes.recipe import PreparedRecipe

        test = self._frame(5)
        preds = pd.DataFrame({".pred": [1.0, 2.0, 3.0]})
        baked = test.iloc[2:].drop(columns=["y"])
        rec = PreparedRecipe(recipe=object(), prepared_steps=[], template=test)
        rec.bake = lambda data: baked
        fit = SimpleNamespace(pre=rec)

        truth, aligned = _align_backtest_truth(fit, test, preds, "y")
        assert list(truth.values) == pytest.approx([12.0, 13.0, 14.0])
        assert list(aligned.index) == [2, 3, 4]
        assert list(aligned["y"]) == pytest.approx([12.0, 13.0, 14.0])

    def test_bake_exception_falls_back_to_raw_test(self):
        from py_recipes.recipe import PreparedRecipe

        test = self._frame(4)
        preds = pd.DataFrame({".pred": [1.0]})
        rec = PreparedRecipe(recipe=object(), prepared_steps=[], template=test)

        def _boom(data):
            raise RuntimeError("bake failed")

        rec.bake = _boom
        fit = SimpleNamespace(pre=rec)
        truth, aligned = _align_backtest_truth(fit, test, preds, "y")
        # bake failed; the prediction index (0) is a subset of test's, so truth
        # is aligned by that index instead of returning the full split
        assert list(truth.values) == pytest.approx([10.0])
        assert list(aligned.index) == [0]

    def test_baked_index_outside_test_falls_back(self):
        from py_recipes.recipe import PreparedRecipe

        test = self._frame(4)
        preds = pd.DataFrame({".pred": [1.0, 2.0]})
        baked = pd.DataFrame({"x": [0.0, 1.0]}, index=pd.Index([100, 101]))
        rec = PreparedRecipe(recipe=object(), prepared_steps=[], template=test)
        rec.bake = lambda data: baked
        fit = SimpleNamespace(pre=rec)
        truth, aligned = _align_backtest_truth(fit, test, preds, "y")
        # baked index is outside test, so it is ignored; the prediction index
        # (0, 1) is a subset of test's and aligns truth instead
        assert list(truth.values) == pytest.approx([10.0, 11.0])
        assert list(aligned.index) == [0, 1]


# --------------------------------------------------------------------------- #
# _trim_to_common_length
# --------------------------------------------------------------------------- #
class TestTrimToCommonLength:
    def test_noop_when_lengths_match(self):
        truth = pd.Series([1.0, 2.0])
        estimate = pd.Series([1.0, 2.0])
        t, e = _trim_to_common_length(truth, estimate)
        assert t is truth and e is estimate

    def test_trims_longer_estimate_series(self):
        truth = pd.Series([1.0, 2.0, 3.0])
        estimate = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        t, e = _trim_to_common_length(truth, estimate)
        assert list(t) == [1.0, 2.0, 3.0]
        assert list(e) == [1.0, 2.0, 3.0]

    def test_trims_longer_truth_series(self):
        truth = pd.Series([1.0, 2.0, 3.0, 4.0])
        estimate = pd.Series([1.0, 2.0])
        t, e = _trim_to_common_length(truth, estimate)
        assert list(t) == [1.0, 2.0]
        assert list(e) == [1.0, 2.0]

    def test_trims_plain_lists_without_iloc(self):
        t, e = _trim_to_common_length([1, 2, 3, 4], [10, 20])
        assert t == [1, 2]
        assert e == [10, 20]

    def test_trims_numpy_arrays(self):
        truth = np.array([1.0, 2.0, 3.0])
        estimate = np.array([9.0, 8.0])
        t, e = _trim_to_common_length(truth, estimate)
        np.testing.assert_array_equal(t, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(e, np.array([9.0, 8.0]))
