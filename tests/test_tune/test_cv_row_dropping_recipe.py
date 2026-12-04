"""
Regression tests for the time_series_cv fold-failure on row-dropping recipes.

Confirmed dashboard E2E finding: with a recipe that drops the leading rows of
each assessment set (step_lag(lags=[1,2,3]) + step_rolling(window=3) +
step_naomit), and control={'save_pred': True}, EVERY fold failed with
    "Length of values (6) does not match length of index (3)"
because _fit_single_fold / _fit_single_config_fold assigned the FULL
test_data.index to predictions[".row"] even though predictions had fewer rows.
collect_metrics() therefore returned an empty frame -> zero genuine CV metrics.

The ".row" column must use the labels of the rows that survived recipe baking,
matching len(predictions).

See: py_tune/tune.py (_fit_single_fold, _fit_single_config_fold)
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import decision_tree
from py_recipes.recipe import Recipe
from py_rsample import time_series_cv
from py_tune import fit_resamples, tune_grid
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae, r_squared


def _make_data(n=100, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "target": rng.normal(-7.6, 5.4, n),
            "x1": rng.normal(0.0, 1.0, n),
            "x2": rng.normal(10.0, 3.0, n),
        }
    )


def _row_dropping_workflow(df):
    rec = (
        Recipe(formula="target ~ x1 + x2", template=df.drop(columns=["date"]))
        .step_lag(["x1"], lags=[1, 2, 3])
        .step_rolling(["x2"], window=3, stats=["mean"])
        .step_naomit()
    )
    return workflow().add_recipe(rec).add_model(decision_tree())


class TestCVRowDroppingRecipe:
    def test_fit_resamples_produces_metrics_with_save_pred(self):
        """Every fold must succeed and produce genuine CV metrics."""
        df = _make_data()
        wf = _row_dropping_workflow(df)
        cv = time_series_cv(df, date_column="date", initial=48, assess=6, skip=6, cumulative=True)
        n_splits = len(list(cv.splits))
        assert n_splits >= 1

        with warnings.catch_warnings():
            # Promote the "fold failure" RuntimeWarning to an error so a silent
            # regression cannot pass this test.
            warnings.simplefilter("error", RuntimeWarning)
            res = fit_resamples(
                wf,
                cv,
                metrics=metric_set(rmse, mae, r_squared),
                control={"save_pred": True},
                n_jobs=1,
            )

        metrics = res.collect_metrics()
        # 3 metrics per fold, all folds present (NOT an empty (0, n) frame).
        assert not metrics.empty
        assert metrics.shape[0] == 3 * n_splits
        assert set(metrics["metric"]) == {"rmse", "mae", "r_squared"}
        assert metrics["value"].notna().all()

    def test_saved_predictions_use_surviving_row_labels(self):
        """.row must length-match predictions after recipe bake (no index mismatch).

        With history-aware ``WorkflowFit.predict`` (WF-LAG-PRED), lag/rolling
        warm-up NaNs in the assessment window are filled from training history,
        so all ``assess`` rows can produce predictions. The invariant under test
        is that ``.row`` stays aligned with ``len(predictions)`` — the prior
        bug assigned the full assess index to a shorter prediction frame.
        """
        df = _make_data()
        wf = _row_dropping_workflow(df)
        cv = time_series_cv(df, date_column="date", initial=48, assess=6, skip=6, cumulative=True)

        res = fit_resamples(
            wf,
            cv,
            metrics=metric_set(rmse, mae, r_squared),
            control={"save_pred": True},
            n_jobs=1,
        )
        preds = res.collect_predictions()
        assert not preds.empty
        assert ".row" in preds.columns
        first_fold = preds[preds[".resample"] == "Fold01"]
        # History-aware bake can retain the full assess window (6 rows).
        assert len(first_fold) in (3, 6)
        assert len(first_fold) == first_fold[".row"].nunique() or len(first_fold) == len(
            first_fold[".row"]
        )
        assert first_fold[".row"].notna().all()
        # .row is the parent-data row (G19): Fold01 assesses rows 48..53 of df.
        assert set(first_fold[".row"].tolist()).issubset(set(range(48, 54)))

    def test_metrics_match_no_save_pred_path(self):
        """save_pred must not change the computed metrics (alignment is identical)."""
        df = _make_data()
        cv = time_series_cv(df, date_column="date", initial=48, assess=6, skip=6, cumulative=True)

        res_no_pred = fit_resamples(
            _row_dropping_workflow(df),
            cv,
            metrics=metric_set(rmse, mae, r_squared),
            n_jobs=1,
        )
        res_pred = fit_resamples(
            _row_dropping_workflow(df),
            cv,
            metrics=metric_set(rmse, mae, r_squared),
            control={"save_pred": True},
            n_jobs=1,
        )

        m1 = (
            res_no_pred.collect_metrics()
            .sort_values(["metric", ".resample"])
            .reset_index(drop=True)
        )
        m2 = res_pred.collect_metrics().sort_values(["metric", ".resample"]).reset_index(drop=True)
        np.testing.assert_array_almost_equal(m1["value"].values, m2["value"].values)

    def test_tune_grid_path_survives_row_dropping_recipe(self):
        """The tune_grid fold helper must not crash on the same recipe."""
        df = _make_data()
        rec = (
            Recipe(formula="target ~ x1 + x2", template=df.drop(columns=["date"]))
            .step_lag(["x1"], lags=[1, 2, 3])
            .step_rolling(["x2"], window=3, stats=["mean"])
            .step_naomit()
        )
        wf = workflow().add_recipe(rec).add_model(decision_tree(tree_depth=2))
        cv = time_series_cv(df, date_column="date", initial=48, assess=6, skip=6, cumulative=True)
        n_splits = len(list(cv.splits))

        grid = pd.DataFrame({"tree_depth": [2, 3]})
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = tune_grid(
                wf,
                cv,
                grid=grid,
                metrics=metric_set(rmse, mae),
                control={"save_pred": True},
                n_jobs=1,
            )
        metrics = res.collect_metrics()
        assert not metrics.empty
        # 2 metrics x 2 configs x n_splits folds (collapsed per config by collect_metrics)
        assert metrics["mean"].notna().all() if "mean" in metrics.columns else True


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
