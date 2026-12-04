"""
Tests for tune_random() in py-tune.

Uses real py-parsnip models (boost_tree/xgboost), py-workflows, and
py-rsample objects so that no mock data or workarounds are required.
"""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from py_tune import (
    TuneResults,
    grid_random,
    tune,
    tune_grid,
    tune_random,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def regression_data():
    """Reproducible synthetic regression dataset (200 rows)."""
    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 3.0 * x1 - 1.5 * x2 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture(scope="module")
def cv_folds(regression_data):
    """3-fold cross-validation splits (kept small for speed)."""
    from py_rsample import vfold_cv

    return vfold_cv(regression_data, v=3, seed=0)


@pytest.fixture(scope="module")
def boosted_workflow():
    """Workflow: XGBoost with trees + learn_rate tunable."""
    from py_parsnip import boost_tree
    from py_workflows import workflow

    spec = boost_tree(trees=tune(), learn_rate=tune(), engine="xgboost")
    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    return wf


@pytest.fixture
def param_info():
    """Parameter space for trees and learn_rate."""
    return {
        "trees": {"range": (10, 200), "type": "int"},
        "learn_rate": {"range": (0.01, 0.3), "trans": "log"},
    }


# ---------------------------------------------------------------------------
# Basic contract tests
# ---------------------------------------------------------------------------


class TestTuneRandomContract:
    def test_returns_tune_results(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(
            boosted_workflow,
            cv_folds,
            param_info,
            size=4,
            seed=0,
        )
        assert isinstance(results, TuneResults)

    def test_has_metrics_attribute(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert hasattr(results, "metrics")
        assert isinstance(results.metrics, pd.DataFrame)

    def test_has_predictions_attribute(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert hasattr(results, "predictions")
        assert isinstance(results.predictions, pd.DataFrame)

    def test_has_grid_attribute(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert hasattr(results, "grid")
        assert isinstance(results.grid, pd.DataFrame)

    def test_method_tagged_as_random(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert results.method == "random"

    def test_workflow_stored(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert results.workflow is boosted_workflow

    def test_resamples_stored(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert results.resamples is cv_folds


# ---------------------------------------------------------------------------
# size parameter controls number of candidates
# ---------------------------------------------------------------------------


class TestSizeParameter:
    def test_size_4_produces_4_configs(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert len(results.grid) == 4

    def test_size_6_produces_6_configs(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=6, seed=0)
        assert len(results.grid) == 6

    def test_size_default_is_20(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, seed=0)
        assert len(results.grid) == 20

    def test_size_controls_unique_configs_in_metrics(self, boosted_workflow, cv_folds, param_info):
        """Number of unique configs in metrics matches size."""
        size = 4
        results = tune_random(boosted_workflow, cv_folds, param_info, size=size, seed=0)
        assert len(results.metrics) > 0
        n_configs = results.metrics[".config"].nunique()
        assert n_configs == size


# ---------------------------------------------------------------------------
# Grid shape and content
# ---------------------------------------------------------------------------


class TestGridContent:
    def test_grid_has_config_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert ".config" in results.grid.columns

    def test_grid_has_trees_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert "trees" in results.grid.columns

    def test_grid_has_learn_rate_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert "learn_rate" in results.grid.columns

    def test_trees_values_are_integers_in_range(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=8, seed=0)
        trees = results.grid["trees"].values
        assert all(isinstance(int(t), int) for t in trees)
        assert np.all(trees >= 10)
        assert np.all(trees <= 200)

    def test_learn_rate_values_in_range(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=8, seed=0)
        lr = results.grid["learn_rate"].values
        assert np.all(lr >= 0.01)
        assert np.all(lr <= 0.3)


# ---------------------------------------------------------------------------
# Metrics are populated and contain expected columns
# ---------------------------------------------------------------------------


class TestMetricsContent:
    def test_metrics_not_empty(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert len(results.metrics) > 0

    def test_metrics_has_metric_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert "metric" in results.metrics.columns

    def test_metrics_has_value_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert "value" in results.metrics.columns

    def test_metrics_has_config_column(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert ".config" in results.metrics.columns

    def test_metrics_contains_rmse(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        assert "rmse" in results.metrics["metric"].values


# ---------------------------------------------------------------------------
# Reproducibility via seed
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_same_seed_same_grid(self, boosted_workflow, cv_folds, param_info):
        r1 = tune_random(boosted_workflow, cv_folds, param_info, size=5, seed=99)
        r2 = tune_random(boosted_workflow, cv_folds, param_info, size=5, seed=99)
        pd.testing.assert_frame_equal(
            r1.grid.reset_index(drop=True),
            r2.grid.reset_index(drop=True),
        )

    def test_different_seeds_different_grids(self, boosted_workflow, cv_folds, param_info):
        r1 = tune_random(boosted_workflow, cv_folds, param_info, size=5, seed=1)
        r2 = tune_random(boosted_workflow, cv_folds, param_info, size=5, seed=2)
        # Very unlikely to be identical
        assert not r1.grid["trees"].equals(r2.grid["trees"])

    def test_no_seed_still_works(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4)
        assert isinstance(results, TuneResults)
        assert len(results.grid) == 4


# ---------------------------------------------------------------------------
# show_best() and select_best() compatibility
# ---------------------------------------------------------------------------


class TestResultsMethods:
    def test_show_best_returns_dataframe(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        best = results.show_best("rmse", maximize=False)
        assert isinstance(best, pd.DataFrame)

    def test_show_best_n_limits_rows(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=6, seed=0)
        best = results.show_best("rmse", n=3, maximize=False)
        assert len(best) <= 3

    def test_select_best_returns_dict(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        best_params = results.select_best("rmse", maximize=False)
        assert isinstance(best_params, dict)

    def test_select_best_contains_tuned_params(self, boosted_workflow, cv_folds, param_info):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        best_params = results.select_best("rmse", maximize=False)
        assert "trees" in best_params
        assert "learn_rate" in best_params

    def test_collect_metrics_returns_nonempty_dataframe(
        self, boosted_workflow, cv_folds, param_info
    ):
        results = tune_random(boosted_workflow, cv_folds, param_info, size=4, seed=0)
        metrics = results.collect_metrics()
        assert isinstance(metrics, pd.DataFrame)
        assert len(metrics) > 0


# ---------------------------------------------------------------------------
# Equivalence with grid_random() + tune_grid()
# ---------------------------------------------------------------------------


class TestEquivalenceWithManualApproach:
    def test_same_grid_when_seeded(self, boosted_workflow, cv_folds, param_info):
        """tune_random with seed should produce the same grid as grid_random with same seed."""
        size = 4
        seed = 7

        # Manual approach: build the random grid independently
        manual_grid = grid_random(param_info, size=size, seed=seed)

        # tune_random approach
        results = tune_random(boosted_workflow, cv_folds, param_info, size=size, seed=seed)

        pd.testing.assert_frame_equal(
            manual_grid.reset_index(drop=True),
            results.grid.reset_index(drop=True),
        )


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_empty_param_info_raises(self, boosted_workflow, cv_folds):
        with pytest.raises(ValueError, match="param_info must not be empty"):
            tune_random(boosted_workflow, cv_folds, {}, size=4)

    def test_missing_range_key_raises(self, boosted_workflow, cv_folds):
        bad_param_info = {"trees": {"values": [10, 50, 100]}}
        with pytest.raises(ValueError, match="must have 'range' key"):
            tune_random(boosted_workflow, cv_folds, bad_param_info, size=4)


# ---------------------------------------------------------------------------
# Custom metrics
# ---------------------------------------------------------------------------


class TestCustomMetrics:
    def test_with_metric_set(self, boosted_workflow, cv_folds, param_info):
        from py_yardstick import mae, metric_set, rmse

        ms = metric_set(rmse, mae)
        results = tune_random(
            boosted_workflow,
            cv_folds,
            param_info,
            size=4,
            metrics=ms,
            seed=0,
        )
        assert isinstance(results, TuneResults)
        assert len(results.metrics) > 0
        metric_names = set(results.metrics["metric"].unique())
        assert "rmse" in metric_names
        assert "mae" in metric_names
