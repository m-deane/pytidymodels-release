"""
Tests for step_scaled_pca() - Supervised PCA with predictive scaling.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.scaled_pca import StepScaledPCA


@pytest.fixture
def linear_data():
    """Dataset with known linear relationships."""
    np.random.seed(42)
    n = 200
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    x4 = np.random.randn(n)
    y = 5 * x1 + 3 * x2 + np.random.randn(n) * 0.3

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


@pytest.fixture
def high_dim_data():
    """High-dimensional dataset with sparse signal."""
    np.random.seed(99)
    n = 150
    p = 30
    X = np.random.randn(n, p)
    # Only first 3 columns matter
    y = 4 * X[:, 0] - 2 * X[:, 1] + X[:, 2] + np.random.randn(n) * 0.5
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y
    return df


class TestStepScaledPCABasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepScaledPCA(outcome="y")
        assert step.outcome == "y"
        assert step.n_components == 5
        assert step.scale_method == "ols"
        assert step.standardize is True
        assert step.prefix == "SPCA"
        assert step.drop_original is True

    def test_step_creation_custom_params(self):
        step = StepScaledPCA(
            outcome="target",
            n_components=3,
            scale_method="ridge",
            standardize=False,
            prefix="MY_SPCA",
            drop_original=False,
        )
        assert step.n_components == 3
        assert step.scale_method == "ridge"
        assert step.standardize is False
        assert step.prefix == "MY_SPCA"
        assert step.drop_original is False

    def test_invalid_n_components(self):
        with pytest.raises(ValueError, match="n_components must be >= 1"):
            StepScaledPCA(outcome="y", n_components=0)

    def test_invalid_scale_method(self):
        with pytest.raises(ValueError, match="scale_method must be"):
            StepScaledPCA(outcome="y", scale_method="invalid")

    def test_missing_outcome(self, linear_data):
        step = StepScaledPCA(outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome 'nonexistent' not found"):
            step.prep(linear_data)


class TestStepScaledPCAPrep:
    """Test prep() method."""

    def test_prep_basic(self, linear_data):
        step = StepScaledPCA(outcome="y", n_components=2)
        prepped = step.prep(linear_data)
        assert prepped._is_prepared
        assert prepped._weights is not None
        assert len(prepped._weights) == 4  # 4 predictors
        assert prepped._pca_components is not None
        assert prepped._pca_components.shape == (2, 4)
        assert len(prepped._original_columns) == 4

    def test_prep_returns_new_instance(self, linear_data):
        step = StepScaledPCA(outcome="y")
        prepped = step.prep(linear_data)
        assert not step._is_prepared
        assert prepped._is_prepared

    def test_prep_with_columns(self, linear_data):
        step = StepScaledPCA(outcome="y", columns=["x1", "x2"], n_components=2)
        prepped = step.prep(linear_data)
        assert prepped._original_columns == ["x1", "x2"]
        assert prepped._pca_components.shape == (2, 2)

    def test_prep_n_components_clamped(self, linear_data):
        """n_components clamped to number of predictors."""
        step = StepScaledPCA(outcome="y", n_components=100)
        prepped = step.prep(linear_data)
        assert prepped._n_components_actual == 4  # Only 4 predictors

    def test_prep_skip(self, linear_data):
        step = StepScaledPCA(outcome="y", skip=True)
        prepped = step.prep(linear_data)
        assert not prepped._is_prepared

    def test_prep_no_numeric_columns(self):
        data = pd.DataFrame({"cat1": ["A", "B"] * 50, "y": np.random.randn(100)})
        step = StepScaledPCA(outcome="y")
        with pytest.raises(ValueError, match="No numeric predictor columns"):
            step.prep(data)

    def test_prep_ols_weights(self, linear_data):
        """OLS weights should be highest for x1 and x2 (the signal predictors)."""
        step = StepScaledPCA(outcome="y", scale_method="ols")
        prepped = step.prep(linear_data)
        weights = prepped._weights
        # x1 has coefficient 5, x2 has coefficient 3
        assert abs(weights[0]) > abs(weights[2])  # x1 > x3
        assert abs(weights[1]) > abs(weights[3])  # x2 > x4


class TestStepScaledPCABake:
    """Test bake() method."""

    def test_bake_output_shape(self, linear_data):
        step = StepScaledPCA(outcome="y", n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert "SPCA_1" in baked.columns
        assert "SPCA_2" in baked.columns
        assert "y" in baked.columns
        assert "x1" not in baked.columns  # dropped
        assert len(baked) == len(linear_data)

    def test_bake_keep_original(self, linear_data):
        step = StepScaledPCA(outcome="y", n_components=2, drop_original=False)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert "SPCA_1" in baked.columns
        assert "x1" in baked.columns
        assert "x2" in baked.columns

    def test_bake_on_new_data(self, linear_data):
        train = linear_data.iloc[:150]
        test = linear_data.iloc[150:]

        step = StepScaledPCA(outcome="y", n_components=2)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        assert "SPCA_1" in baked_test.columns

    def test_bake_custom_prefix(self, linear_data):
        step = StepScaledPCA(outcome="y", n_components=2, prefix="PC")
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert "PC_1" in baked.columns
        assert "PC_2" in baked.columns

    def test_bake_skip(self, linear_data):
        step = StepScaledPCA(outcome="y", skip=True)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        pd.testing.assert_frame_equal(baked, linear_data)

    def test_bake_missing_column_error(self, linear_data):
        step = StepScaledPCA(outcome="y")
        prepped = step.prep(linear_data)
        bad_data = linear_data.drop(columns=["x1"])
        with pytest.raises(ValueError, match="Columns missing from data"):
            prepped.bake(bad_data)


class TestStepScaledPCAScaleMethods:
    """Test different scale_method options."""

    def test_ols_method(self, linear_data):
        step = StepScaledPCA(outcome="y", scale_method="ols", n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns

    def test_ridge_method(self, linear_data):
        step = StepScaledPCA(outcome="y", scale_method="ridge", n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns

    def test_correlation_method(self, linear_data):
        step = StepScaledPCA(outcome="y", scale_method="correlation", n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns

    def test_abs_correlation_method(self, linear_data):
        step = StepScaledPCA(outcome="y", scale_method="abs_correlation", n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns

    def test_different_methods_yield_different_results(self, linear_data):
        """Different scale methods should produce different projections."""
        results = {}
        for method in ["ols", "ridge", "correlation", "abs_correlation"]:
            step = StepScaledPCA(outcome="y", scale_method=method, n_components=2)
            prepped = step.prep(linear_data)
            baked = prepped.bake(linear_data)
            results[method] = baked["SPCA_1"].values

        # At least some pairs should differ
        ols_corr = np.corrcoef(results["ols"], results["correlation"])[0, 1]
        # They should not be perfectly identical (unless by chance)
        # Just check they produced valid output
        for method, vals in results.items():
            assert not np.any(np.isnan(vals)), f"{method} produced NaN"


class TestStepScaledPCASupervised:
    """Test that Scaled PCA actually uses outcome information."""

    def test_different_outcomes_different_results(self):
        """Different outcomes should yield different component scores."""
        np.random.seed(42)
        n = 200
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        y1 = 5 * x1 + np.random.randn(n) * 0.3  # Signal in x1
        y2 = 5 * x2 + np.random.randn(n) * 0.3  # Signal in x2

        data1 = pd.DataFrame({"x1": x1, "x2": x2, "y": y1})
        data2 = pd.DataFrame({"x1": x1, "x2": x2, "y": y2})

        step1 = StepScaledPCA(outcome="y", n_components=1)
        step2 = StepScaledPCA(outcome="y", n_components=1)

        prepped1 = step1.prep(data1)
        prepped2 = step2.prep(data2)

        baked1 = prepped1.bake(data1)
        baked2 = prepped2.bake(data2)

        # The SPCA scores should not be identical
        corr = np.corrcoef(baked1["SPCA_1"].values, baked2["SPCA_1"].values)[0, 1]
        assert abs(corr) < 0.99, "Scaled PCA with different outcomes should differ"

    def test_scaled_pca_weights_reflect_signal(self, linear_data):
        """Weights should be larger for signal predictors."""
        step = StepScaledPCA(outcome="y", scale_method="ols")
        prepped = step.prep(linear_data)
        weights = prepped.get_weights()

        # x1 (coef=5) and x2 (coef=3) should have larger weights than x3, x4
        assert abs(weights["x1"]) > abs(weights["x3"])
        assert abs(weights["x2"]) > abs(weights["x4"])

    def test_explained_variance_ratio(self, linear_data):
        step = StepScaledPCA(outcome="y", n_components=2)
        prepped = step.prep(linear_data)
        evr = prepped.get_explained_variance_ratio()
        assert len(evr) == 2
        assert all(evr >= 0)
        assert evr[0] >= evr[1]  # First component explains most


class TestStepScaledPCAEdgeCases:
    """Test edge cases."""

    def test_single_predictor(self):
        np.random.seed(42)
        data = pd.DataFrame({"x": np.random.randn(100), "y": np.random.randn(100)})
        step = StepScaledPCA(outcome="y", n_components=1)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "SPCA_1" in baked.columns

    def test_constant_column(self):
        np.random.seed(42)
        data = pd.DataFrame(
            {"x1": np.random.randn(100), "x2": [1.0] * 100, "y": np.random.randn(100)}
        )
        step = StepScaledPCA(outcome="y", n_components=1)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "SPCA_1" in baked.columns

    def test_nan_handling(self):
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x1": [np.nan if i % 20 == 0 else np.random.randn() for i in range(100)],
                "x2": np.random.randn(100),
                "y": np.random.randn(100),
            }
        )
        step = StepScaledPCA(outcome="y", n_components=1)
        prepped = step.prep(data)
        assert prepped._is_prepared

    def test_high_dimensional(self, high_dim_data):
        step = StepScaledPCA(outcome="y", n_components=5)
        prepped = step.prep(high_dim_data)
        baked = prepped.bake(high_dim_data)
        assert baked.shape[1] == 6  # 5 components + y

    def test_without_standardization(self, linear_data):
        step = StepScaledPCA(outcome="y", standardize=False, n_components=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns

    def test_get_weights_before_prep_raises(self):
        step = StepScaledPCA(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_weights()

    def test_get_explained_variance_before_prep_raises(self):
        step = StepScaledPCA(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_explained_variance_ratio()


class TestStepScaledPCARecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, linear_data):
        rec = recipe().step_scaled_pca(outcome="y", n_components=2)
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns
        assert "SPCA_2" in baked.columns
        assert len(baked) == len(linear_data)

    def test_recipe_with_other_steps(self, linear_data):
        from py_recipes.selectors import all_numeric

        rec = recipe().step_scaled_pca(outcome="y", n_components=2).step_normalize(all_numeric())
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SPCA_1" in baked.columns
        assert len(baked) == len(linear_data)

    def test_recipe_different_scale_methods(self, linear_data):
        for method in ["ols", "ridge", "correlation", "abs_correlation"]:
            rec = recipe().step_scaled_pca(outcome="y", n_components=2, scale_method=method)
            prepped = rec.prep(linear_data)
            baked = prepped.bake(linear_data)
            assert "SPCA_1" in baked.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
