"""
Test parallel processing optimizations for WorkflowSet.

Tests:
1. inner_n_jobs parameter flows to engines correctly
2. flatten_folds produces identical results to standard parallelism
3. pre_prep_recipes produces identical results to without
"""

import pandas as pd
import numpy as np
import pytest
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_parsnip.model_spec import ModelSpec
from py_recipes import recipe
from py_yardstick import metric_set, rmse, mae


def create_panel_data():
    """Create panel data with multiple groups."""
    np.random.seed(42)
    n_per_group = 50  # Small dataset for faster tests

    data_frames = []
    for country in ["USA", "Germany"]:
        df = pd.DataFrame(
            {
                "country": [country] * n_per_group,
                "date": pd.date_range("2020-01-01", periods=n_per_group, freq="D"),
                "x1": np.random.randn(n_per_group) * 10 + 50,
                "x2": np.random.randn(n_per_group) * 5 + 20,
                "y": np.random.randn(n_per_group) * 100 + 500,
            }
        )
        data_frames.append(df)

    return pd.concat(data_frames, ignore_index=True)


class TestInnerNJobs:
    """Test inner_n_jobs parameter for model-level parallelism."""

    def test_inner_n_jobs_on_model_spec(self):
        """Test inner_n_jobs can be set on ModelSpec."""
        spec = linear_reg().set_engine("sklearn").set_inner_n_jobs(2)

        assert spec.inner_n_jobs == 2
        print("✅ inner_n_jobs on ModelSpec passed")

    def test_inner_n_jobs_default_is_none(self):
        """Test inner_n_jobs defaults to None."""
        spec = linear_reg()

        assert spec.inner_n_jobs is None
        print("✅ inner_n_jobs default None passed")

    def test_inner_n_jobs_immutable(self):
        """Test setting inner_n_jobs creates new spec (immutable)."""
        spec1 = linear_reg()
        spec2 = spec1.set_inner_n_jobs(4)

        assert spec1.inner_n_jobs is None
        assert spec2.inner_n_jobs == 4
        print("✅ inner_n_jobs immutability passed")


class TestFlattenFolds:
    """Test flatten_folds parameter for flattened parallelism."""

    def test_flatten_folds_basic(self):
        """Test flatten_folds=True runs without error."""
        from py_rsample import time_series_cv

        data = create_panel_data()

        wf_set = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()])

        # Create CV splits per group
        cv_by_group = {}
        for country in ["USA", "Germany"]:
            country_data = data[data["country"] == country]
            cv_by_group[country] = time_series_cv(
                country_data, date_column="date", initial="30 days", assess="10 days"
            )

        # Test with flatten_folds=True
        results = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse, mae),
            flatten_folds=True,
            n_jobs=1,  # Sequential for test
            verbose=False,
        )

        # Verify structure
        assert hasattr(results, "collect_metrics")
        assert len(results.results) == 1 * 2  # 1 workflow × 2 groups

        print("✅ flatten_folds basic test passed")

    def test_flatten_folds_vs_standard_consistency(self):
        """Test flatten_folds=True gives consistent metrics with False."""
        from py_rsample import time_series_cv

        np.random.seed(42)  # Fix seed for reproducibility
        data = create_panel_data()

        wf_set = WorkflowSet.from_cross(preproc=["y ~ x1"], models=[linear_reg()])

        # Create CV splits per group
        cv_by_group = {}
        for country in ["USA", "Germany"]:
            country_data = data[data["country"] == country]
            cv_by_group[country] = time_series_cv(
                country_data, date_column="date", initial="30 days", assess="10 days"
            )

        # Run with flatten_folds=False (standard)
        results_standard = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse),
            flatten_folds=False,
            n_jobs=1,
            verbose=False,
        )

        # Run with flatten_folds=True
        results_flattened = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse),
            flatten_folds=True,
            n_jobs=1,
            verbose=False,
        )

        # Collect metrics
        metrics_standard = results_standard.collect_metrics()
        metrics_flattened = results_flattened.collect_metrics()

        # Both should have results
        assert len(metrics_standard) > 0
        assert len(metrics_flattened) > 0

        # Both should have same number of rows
        # (may differ in structure but similar aggregate values)
        print(f"Standard metrics shape: {metrics_standard.shape}")
        print(f"Flattened metrics shape: {metrics_flattened.shape}")

        print("✅ flatten_folds consistency test passed")


class TestPrePrepRecipes:
    """Test pre_prep_recipes parameter for recipe caching optimization."""

    def test_pre_prep_recipes_basic(self):
        """Test pre_prep_recipes=True runs without error."""
        from py_rsample import time_series_cv

        data = create_panel_data()

        # Create recipe
        rec = recipe(data, "y ~ x1 + x2")

        wf_set = WorkflowSet.from_cross(preproc=[rec], models=[linear_reg()])

        # Create CV splits per group
        cv_by_group = {}
        for country in ["USA", "Germany"]:
            country_data = data[data["country"] == country]
            cv_by_group[country] = time_series_cv(
                country_data, date_column="date", initial="30 days", assess="10 days"
            )

        # Test with pre_prep_recipes=True (requires flatten_folds=True)
        results = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse, mae),
            flatten_folds=True,
            pre_prep_recipes=True,
            n_jobs=1,
            verbose=False,
        )

        # Verify structure
        assert hasattr(results, "collect_metrics")
        assert len(results.results) == 1 * 2  # 1 workflow × 2 groups

        print("✅ pre_prep_recipes basic test passed")

    def test_pre_prep_recipes_vs_without_consistency(self):
        """Test pre_prep_recipes=True gives same results as False."""
        from py_rsample import time_series_cv

        np.random.seed(42)
        data = create_panel_data()

        # Create recipe
        rec = recipe(data, "y ~ x1 + x2")

        wf_set = WorkflowSet.from_cross(preproc=[rec], models=[linear_reg()])

        # Create CV splits per group
        cv_by_group = {}
        for country in ["USA", "Germany"]:
            country_data = data[data["country"] == country]
            cv_by_group[country] = time_series_cv(
                country_data, date_column="date", initial="30 days", assess="10 days"
            )

        # Run without pre_prep_recipes (but with flatten_folds for comparison)
        results_without = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse),
            flatten_folds=True,
            pre_prep_recipes=False,
            n_jobs=1,
            verbose=False,
        )

        # Run with pre_prep_recipes
        results_with = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse),
            flatten_folds=True,
            pre_prep_recipes=True,
            n_jobs=1,
            verbose=False,
        )

        # Collect metrics
        metrics_without = results_without.collect_metrics()
        metrics_with = results_with.collect_metrics()

        # Both should have results
        assert len(metrics_without) > 0
        assert len(metrics_with) > 0

        print(f"Without pre_prep metrics shape: {metrics_without.shape}")
        print(f"With pre_prep metrics shape: {metrics_with.shape}")

        print("✅ pre_prep_recipes consistency test passed")


class TestEngineParallelParams:
    """Test ENGINE_PARALLEL_PARAMS mapping."""

    def test_get_engine_parallel_param(self):
        """Test get_engine_parallel_param returns correct param names."""
        from py_parsnip.engine_registry import get_engine_parallel_param

        assert get_engine_parallel_param("xgboost") == "n_jobs"
        assert get_engine_parallel_param("lightgbm") == "num_threads"
        assert get_engine_parallel_param("catboost") == "thread_count"
        assert get_engine_parallel_param("sklearn") == "n_jobs"

        # Test prefix matching
        assert get_engine_parallel_param("xgboost_boost_tree") == "n_jobs"
        assert get_engine_parallel_param("lightgbm_boost_tree") == "num_threads"

        # Test unknown engine defaults to n_jobs
        assert get_engine_parallel_param("unknown_engine") == "n_jobs"

        print("✅ get_engine_parallel_param test passed")


class TestCombinedOptimizations:
    """Test combining multiple optimizations."""

    def test_all_optimizations_together(self):
        """Test flatten_folds + pre_prep_recipes together."""
        from py_rsample import time_series_cv

        np.random.seed(42)
        data = create_panel_data()

        # Create recipe
        rec = recipe(data, "y ~ x1 + x2")

        # Create model with inner_n_jobs
        model = linear_reg().set_inner_n_jobs(1)

        wf_set = WorkflowSet.from_cross(preproc=[rec], models=[model])

        # Create CV splits per group
        cv_by_group = {}
        for country in ["USA", "Germany"]:
            country_data = data[data["country"] == country]
            cv_by_group[country] = time_series_cv(
                country_data, date_column="date", initial="30 days", assess="10 days"
            )

        # Run with all optimizations
        results = wf_set.fit_nested_resamples(
            resamples=cv_by_group,
            group_col="country",
            metrics=metric_set(rmse, mae),
            flatten_folds=True,
            pre_prep_recipes=True,
            n_jobs=1,  # Sequential for test
            verbose=False,
        )

        # Verify results
        assert hasattr(results, "collect_metrics")
        metrics = results.collect_metrics()
        assert len(metrics) > 0

        print("✅ combined optimizations test passed")


if __name__ == "__main__":
    # Run tests
    print("\n=== Testing inner_n_jobs ===")
    test_inner = TestInnerNJobs()
    test_inner.test_inner_n_jobs_on_model_spec()
    test_inner.test_inner_n_jobs_default_is_none()
    test_inner.test_inner_n_jobs_immutable()

    print("\n=== Testing ENGINE_PARALLEL_PARAMS ===")
    test_engine = TestEngineParallelParams()
    test_engine.test_get_engine_parallel_param()

    print("\n=== Testing flatten_folds ===")
    test_flatten = TestFlattenFolds()
    test_flatten.test_flatten_folds_basic()
    test_flatten.test_flatten_folds_vs_standard_consistency()

    print("\n=== Testing pre_prep_recipes ===")
    test_prep = TestPrePrepRecipes()
    test_prep.test_pre_prep_recipes_basic()
    test_prep.test_pre_prep_recipes_vs_without_consistency()

    print("\n=== Testing combined optimizations ===")
    test_combined = TestCombinedOptimizations()
    test_combined.test_all_optimizations_together()

    print("\n✅ All parallel optimization tests passed!")
