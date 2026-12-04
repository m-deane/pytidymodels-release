"""
Comprehensive test suite for supervised feature selection and filtering steps.
Tests all supervised selection methods with real data to ensure production readiness.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_parsnip import linear_reg
from py_workflows import workflow
from py_yardstick import rmse, r_squared, metric_set
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflowsets import WorkflowSet


def _get_metric(stats, metric_name, split="test"):
    """Extract a metric value from the stats DataFrame.

    Stats has columns: split, metric, value (not direct metric name columns).
    """
    mask = (stats["metric"] == metric_name) & (stats["split"] == split)
    rows = stats[mask]
    if len(rows) == 0:
        # Try r_squared for rsq alias
        if metric_name == "rsq":
            return _get_metric(stats, "r_squared", split)
        raise KeyError(f"Metric '{metric_name}' not found in stats for split '{split}'")
    return rows["value"].iloc[0]


def generate_realistic_dataset(
    n_samples=500, n_features=20, n_informative=5, n_redundant=5, n_noise=5, random_state=42
):
    """
    Generate realistic regression dataset with known feature importance structure.

    Returns:
        train_df, test_df, important_feature_names
    """
    # Generate base regression data
    X, y, true_coef = make_regression(
        n_samples=n_samples,
        n_features=n_informative,
        n_informative=n_informative,
        noise=10.0,
        coef=True,
        random_state=random_state,
    )

    # Create DataFrame with informative features
    feature_names = [f"important_{i}" for i in range(n_informative)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    # Add redundant features (highly correlated with important features)
    np.random.seed(random_state)
    for i in range(n_redundant):
        base_feature = df[f"important_{i % n_informative}"]
        noise = np.random.normal(0, 0.1 * base_feature.std(), n_samples)
        df[f"redundant_{i}"] = base_feature + noise

    # Add low variance features
    for i in range(n_noise):
        df[f"noise_{i}"] = np.random.normal(0, 0.01, n_samples)

    # Add pure noise features
    for i in range(n_features - n_informative - n_redundant - n_noise):
        df[f"random_{i}"] = np.random.normal(0, 1, n_samples)

    # Split into train and test
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=random_state)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    important_features = feature_names

    return train_df, test_df, important_features


class TestSupervisedSelectionBasic:
    """Test each supervised selection step individually with real data."""

    def setup_method(self):
        """Setup test data for each test."""
        self.train_df, self.test_df, self.important_features = generate_realistic_dataset()
        self.outcome = "target"
        self.formula = "target ~ ."

    def test_step_select_permutation(self):
        """Test permutation-based feature selection."""
        rec = recipe().step_select_permutation(
            outcome=self.outcome,
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=10,
            n_repeats=5,
            random_state=42,
        )

        # Prep and bake
        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)
        test_baked = prepped.bake(self.test_df)

        # Verify results
        assert self.outcome in train_baked.columns, "Outcome should be preserved"
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        # Check that some important features were selected
        selected_features = [c for c in train_baked.columns if c != self.outcome]
        important_selected = [f for f in selected_features if f in self.important_features]
        assert len(important_selected) > 0, "Should select at least some important features"

        print(f"\nPermutation selected {n_features} features: {selected_features[:5]}...")
        print(
            f"  Important features selected: {len(important_selected)}/{len(self.important_features)}"
        )

    def test_step_select_shap(self):
        """Test SHAP value-based feature selection."""
        pytest.importorskip("shap")
        rec = recipe().step_select_shap(
            outcome=self.outcome, model=LinearRegression(), top_n=10, random_state=42
        )

        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)
        test_baked = prepped.bake(self.test_df)

        assert self.outcome in train_baked.columns
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        selected_features = [c for c in train_baked.columns if c != self.outcome]
        important_selected = [f for f in selected_features if f in self.important_features]
        assert len(important_selected) > 0, "Should select at least some important features"

        print(f"\nSHAP selected {n_features} features: {selected_features[:5]}...")
        print(
            f"  Important features selected: {len(important_selected)}/{len(self.important_features)}"
        )

    def test_step_select_genetic_algorithm(self):
        """Test genetic algorithm feature selection."""
        rec = recipe().step_select_genetic_algorithm(
            outcome=self.outcome,
            model=linear_reg(),
            metric="rmse",
            top_n=10,
            generations=20,
            population_size=30,
            random_state=42,
        )

        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)
        test_baked = prepped.bake(self.test_df)

        assert self.outcome in train_baked.columns
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        selected_features = [c for c in train_baked.columns if c != self.outcome]
        important_selected = [f for f in selected_features if f in self.important_features]
        assert len(important_selected) > 0, "Should select at least some important features"

        print(f"\nGenetic Algorithm selected {n_features} features: {selected_features[:5]}...")
        print(
            f"  Important features selected: {len(important_selected)}/{len(self.important_features)}"
        )

    def test_step_select_lasso(self):
        """Test LASSO-based feature selection."""
        rec = recipe().step_select_lasso(outcome=self.outcome, top_n=10, alpha=0.01)

        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)

        assert self.outcome in train_baked.columns
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        selected_features = [c for c in train_baked.columns if c != self.outcome]
        print(f"\nLASSO selected {n_features} features: {selected_features[:5]}...")

    def test_step_select_elastic_net(self):
        """Test Elastic Net-based feature selection."""
        rec = recipe().step_select_elastic_net(
            outcome=self.outcome, top_n=10, alpha=0.01, l1_ratio=0.5
        )

        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)

        assert self.outcome in train_baked.columns
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        selected_features = [c for c in train_baked.columns if c != self.outcome]
        print(f"\nElastic Net selected {n_features} features: {selected_features[:5]}...")

    def test_step_select_univariate(self):
        """Test univariate statistical feature selection."""
        rec = recipe().step_select_univariate(
            outcome=self.outcome, top_n=10, score_func="f_regression"
        )

        prepped = rec.prep(self.train_df)
        train_baked = prepped.bake(self.train_df)

        assert self.outcome in train_baked.columns
        n_features = len([c for c in train_baked.columns if c != self.outcome])
        assert 0 < n_features <= 10, f"Should select 1-10 features, got {n_features}"

        selected_features = [c for c in train_baked.columns if c != self.outcome]
        print(f"\nUnivariate selected {n_features} features: {selected_features[:5]}...")


class TestSupervisedSelectionWorkflow:
    """Test supervised selection in full workflow context."""

    def setup_method(self):
        """Setup test data."""
        self.train_df, self.test_df, self.important_features = generate_realistic_dataset()

    def test_permutation_in_workflow(self):
        """Test permutation selection in full workflow."""
        rec = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=8,
            n_repeats=3,
            random_state=42,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg())

        # Fit workflow
        fit = wf.fit(self.train_df)

        # Make predictions
        preds = fit.predict(self.test_df)
        assert ".pred" in preds.columns
        assert len(preds) == len(self.test_df)

        # Evaluate
        fit_eval = fit.evaluate(self.test_df)
        outputs, coefs, stats = fit_eval.extract_outputs()

        # Verify metrics (stats has metric/value columns)
        assert "metric" in stats.columns
        assert "value" in stats.columns
        test_rmse = _get_metric(stats, "rmse", "test")
        test_rsq = _get_metric(stats, "rsq", "test")

        print(f"\nPermutation workflow - Test RMSE: {test_rmse:.4f}, R²: {test_rsq:.4f}")
        assert test_rmse > 0, "RMSE should be positive"
        assert 0 <= test_rsq <= 1, "R² should be between 0 and 1"

    def test_shap_in_workflow(self):
        """Test SHAP selection in full workflow."""
        pytest.importorskip("shap")
        rec = recipe().step_select_shap(
            outcome="target", model=LinearRegression(), top_n=8, random_state=42
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit(self.train_df)
        preds = fit.predict(self.test_df)

        fit_eval = fit.evaluate(self.test_df)
        outputs, coefs, stats = fit_eval.extract_outputs()

        test_rmse = _get_metric(stats, "rmse", "test")
        test_rsq = _get_metric(stats, "rsq", "test")
        print(f"\nSHAP workflow - Test RMSE: {test_rmse:.4f}, R²: {test_rsq:.4f}")
        assert test_rmse > 0
        assert 0 <= test_rsq <= 1

    def test_genetic_in_workflow(self):
        """Test genetic algorithm selection in full workflow."""
        rec = recipe().step_select_genetic_algorithm(
            outcome="target",
            model=linear_reg(),
            metric="rmse",
            top_n=8,
            generations=15,
            population_size=20,
            random_state=42,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit(self.train_df)
        preds = fit.predict(self.test_df)

        fit_eval = fit.evaluate(self.test_df)
        outputs, coefs, stats = fit_eval.extract_outputs()

        test_rmse = _get_metric(stats, "rmse", "test")
        test_rsq = _get_metric(stats, "rsq", "test")
        print(f"\nGenetic workflow - Test RMSE: {test_rmse:.4f}, R²: {test_rsq:.4f}")
        assert test_rmse > 0
        assert 0 <= test_rsq <= 1


class TestSupervisedSelectionEdgeCases:
    """Test edge cases for supervised selection."""

    def test_small_feature_set(self):
        """Test with very small feature set (5 features)."""
        # Generate small dataset
        X, y = make_regression(
            n_samples=200, n_features=5, n_informative=3, noise=5.0, random_state=42
        )
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
        df["target"] = y

        rec = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=3,
            n_repeats=3,
            random_state=42,
        )

        prepped = rec.prep(df)
        baked = prepped.bake(df)

        n_features = len([c for c in baked.columns if c != "target"])
        assert 0 < n_features <= 3, f"Should select 1-3 features from 5, got {n_features}"
        print(f"\nSmall feature set: Selected {n_features}/5 features")

    def test_large_feature_set(self):
        """Test with large feature set (100 features)."""
        # Generate large dataset
        X, y = make_regression(
            n_samples=300, n_features=100, n_informative=10, noise=10.0, random_state=42
        )
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(100)])
        df["target"] = y

        rec = recipe().step_select_lasso(outcome="target", top_n=15, alpha=0.1)

        prepped = rec.prep(df)
        baked = prepped.bake(df)

        n_features = len([c for c in baked.columns if c != "target"])
        assert 0 < n_features <= 15, f"Should select 1-15 features from 100, got {n_features}"
        print(f"\nLarge feature set: Selected {n_features}/100 features")

    def test_all_features_equally_important(self):
        """Test when all features have similar importance."""
        np.random.seed(42)
        n_samples = 200
        n_features = 10

        # Create features with equal importance
        X = np.random.randn(n_samples, n_features)
        y = X.sum(axis=1) + np.random.randn(n_samples) * 0.5

        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(n_features)])
        df["target"] = y

        rec = recipe().step_select_univariate(outcome="target", top_n=5, score_func="f_regression")

        prepped = rec.prep(df)
        baked = prepped.bake(df)

        n_features_selected = len([c for c in baked.columns if c != "target"])
        assert 0 < n_features_selected <= 5, f"Should select features even when equally important"
        print(f"\nEqual importance: Selected {n_features_selected}/10 features")

    def test_single_highly_important_feature(self):
        """Test with single dominant feature."""
        np.random.seed(42)
        n_samples = 200

        # Create one highly important feature
        X1 = np.random.randn(n_samples)
        X_noise = np.random.randn(n_samples, 9) * 0.1
        X = np.column_stack([X1, X_noise])
        y = 10 * X1 + np.random.randn(n_samples) * 0.5

        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(10)])
        df["target"] = y

        rec = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=3,
            n_repeats=5,
            random_state=42,
        )

        prepped = rec.prep(df)
        baked = prepped.bake(df)

        selected_features = [c for c in baked.columns if c != "target"]
        assert "x0" in selected_features, "Should select the highly important feature x0"
        print(f"\nSingle important feature: Selected {selected_features} (x0 should be included)")


class TestSupervisedSelectionIntegration:
    """Test integration scenarios."""

    def setup_method(self):
        """Setup test data."""
        self.train_df, self.test_df, self.important_features = generate_realistic_dataset()

    def test_multiple_selection_steps_in_sequence(self):
        """Test combining multiple filtering steps."""
        rec = (
            recipe()
            .step_select_variance_threshold(threshold=0.01)
            .step_select_lasso(outcome="target", top_n=12, alpha=0.01)
            .step_select_permutation(
                outcome="target",
                model=LinearRegression(),
                scoring="neg_mean_squared_error",
                top_n=8,
                n_repeats=3,
                random_state=42,
            )
        )

        prepped = rec.prep(self.train_df)
        baked = prepped.bake(self.train_df)

        n_features = len([c for c in baked.columns if c != "target"])
        assert (
            0 < n_features <= 8
        ), f"Sequential filtering should result in ≤8 features, got {n_features}"
        print(f"\nSequential filtering: {n_features} features remaining after 3 steps")

    def test_workflowset_comparison(self):
        """Test comparing different selection strategies with WorkflowSet."""
        # Create different selection strategies
        rec_permutation = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=10,
            n_repeats=3,
            random_state=42,
        )

        rec_lasso = recipe().step_select_lasso(outcome="target", top_n=10, alpha=0.01)

        rec_univariate = recipe().step_select_univariate(
            outcome="target", top_n=10, score_func="f_regression"
        )

        # Create WorkflowSet
        wf_set = WorkflowSet.from_cross(
            preproc=[rec_permutation, rec_lasso, rec_univariate], models=[linear_reg()]
        )

        # Fit all workflows
        results = {}
        for wf_id in wf_set.workflow_ids:
            wf = wf_set[wf_id]
            fit = wf.fit(self.train_df)
            fit_eval = fit.evaluate(self.test_df)
            outputs, coefs, stats = fit_eval.extract_outputs()
            results[wf_id] = {
                "rmse": _get_metric(stats, "rmse", "test"),
                "rsq": _get_metric(stats, "rsq", "test"),
            }

        print("\nWorkflowSet comparison:")
        for wf_id, metrics in results.items():
            print(f"  {wf_id}: RMSE={metrics['rmse']:.4f}, R²={metrics['rsq']:.4f}")

        # All should have valid results
        for wf_id, metrics in results.items():
            assert metrics["rmse"] > 0, f"{wf_id} should have positive RMSE"
            assert 0 <= metrics["rsq"] <= 1, f"{wf_id} should have R² in [0,1]"

    def test_deterministic_results(self):
        """Test that results are deterministic with same random seed."""
        rec1 = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=10,
            n_repeats=3,
            random_state=42,
        )

        rec2 = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=10,
            n_repeats=3,
            random_state=42,
        )

        prepped1 = rec1.prep(self.train_df)
        prepped2 = rec2.prep(self.train_df)

        baked1 = prepped1.bake(self.train_df)
        baked2 = prepped2.bake(self.train_df)

        # Should have same columns
        assert list(baked1.columns) == list(
            baked2.columns
        ), "Same seed should produce same features"
        print(
            f"\nDeterministic: Both runs selected {len(baked1.columns)-1} features with same names"
        )


class TestSupervisedSelectionPerformance:
    """Test that feature selection improves or maintains model performance."""

    def setup_method(self):
        """Setup test data."""
        self.train_df, self.test_df, self.important_features = generate_realistic_dataset()

    def test_performance_comparison(self):
        """Compare model performance before and after feature selection."""
        # Baseline: all features
        wf_baseline = workflow().add_formula("target ~ .").add_model(linear_reg())

        fit_baseline = wf_baseline.fit(self.train_df)
        fit_baseline_eval = fit_baseline.evaluate(self.test_df)
        _, _, stats_baseline = fit_baseline_eval.extract_outputs()
        baseline_rmse = _get_metric(stats_baseline, "rmse", "test")
        baseline_rsq = _get_metric(stats_baseline, "rsq", "test")

        # With feature selection
        rec_selected = recipe().step_select_permutation(
            outcome="target",
            model=LinearRegression(),
            scoring="neg_mean_squared_error",
            top_n=10,
            n_repeats=5,
            random_state=42,
        )

        wf_selected = workflow().add_recipe(rec_selected).add_model(linear_reg())

        fit_selected = wf_selected.fit(self.train_df)
        fit_selected_eval = fit_selected.evaluate(self.test_df)
        _, _, stats_selected = fit_selected_eval.extract_outputs()
        selected_rmse = _get_metric(stats_selected, "rmse", "test")
        selected_rsq = _get_metric(stats_selected, "rsq", "test")

        print(f"\nPerformance comparison:")
        print(f"  Baseline (all features): RMSE={baseline_rmse:.4f}, R²={baseline_rsq:.4f}")
        print(f"  Selected (10 features):  RMSE={selected_rmse:.4f}, R²={selected_rsq:.4f}")
        print(f"  RMSE change: {((selected_rmse - baseline_rmse) / baseline_rmse * 100):.1f}%")
        print(f"  R² change:   {((selected_rsq - baseline_rsq) / baseline_rsq * 100):.1f}%")

        # Selected features should have comparable or better performance
        # (allowing up to 20% worse RMSE since we're using fewer features)
        assert (
            selected_rmse < baseline_rmse * 1.2
        ), "Feature selection shouldn't drastically worsen RMSE"


if __name__ == "__main__":
    # Run tests with verbose output
    import sys

    pytest.main([__file__, "-v", "-s"] + sys.argv[1:])
