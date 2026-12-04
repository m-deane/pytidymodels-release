"""Interval metrics (interval_coverage / winkler_score) as real tuning metrics.

The fold loop must request ``pred_int`` predictions when the metric set holds an
interval metric, merge ``.pred_lower`` / ``.pred_upper`` into the fold
predictions, and fail loudly when the primary metric needs intervals the model
cannot produce.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, rand_forest
from py_rsample import vfold_cv
from py_tune import fit_resamples, tune_grid
from py_workflows import workflow
from py_yardstick import interval_coverage, metric_set, rmse, winkler_score


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=n)})


def _folds(df):
    return vfold_cv(df, v=3, seed=1)


def _rf_wf():
    spec = rand_forest(trees=20, min_n=tune_placeholder()).set_mode("regression")
    return workflow().add_formula("y ~ x").add_model(spec)


def tune_placeholder():
    from py_tune import tune

    return tune()


class TestIntervalMetricsTunable:
    @pytest.mark.parametrize("metric", [interval_coverage, winkler_score])
    def test_tune_grid_primary_interval_metric_is_finite(self, metric):
        df = _data()
        grid = pd.DataFrame({"min_n": [2, 10]})
        res = tune_grid(_rf_wf(), _folds(df), grid=grid, metrics=[metric, rmse])
        m = res.collect_metrics()
        sub = m[m["metric"] == metric.__name__]
        assert len(sub) > 0
        assert np.isfinite(sub["value"]).all()
        assert sub["value"].nunique() >= 1
        if metric is interval_coverage:
            assert ((sub["value"] >= 0) & (sub["value"] <= 1)).all()

    def test_point_only_metrics_do_not_request_intervals(self):
        df = _data()
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        res = fit_resamples(wf, _folds(df), metrics=[rmse], control={"save_pred": True})
        assert ".pred_lower" not in res.collect_predictions().columns

    def test_save_pred_contains_bounds_when_interval_metric_requested(self):
        df = _data()
        wf = workflow().add_formula("y ~ x").add_model(rand_forest(trees=20).set_mode("regression"))
        res = fit_resamples(
            wf, _folds(df), metrics=[interval_coverage], control={"save_pred": True}
        )
        preds = res.collect_predictions()
        assert {".pred_lower", ".pred_upper"} <= set(preds.columns)


class TestModelWithoutIntervals:
    def test_primary_interval_metric_raises_naming_metric_and_model(self):
        df = _data()
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        with pytest.raises(RuntimeError, match=r"interval_coverage.*linear_reg"):
            fit_resamples(wf, _folds(df), metrics=[interval_coverage, rmse])

    def test_non_primary_interval_metric_is_skipped_with_warning(self):
        df = _data()
        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            res = fit_resamples(wf, _folds(df), metrics=[rmse, interval_coverage])
        names = set(res.collect_metrics()["metric"])
        assert "rmse" in names and "interval_coverage" not in names
        assert any("interval_coverage" in str(x.message) for x in w)
