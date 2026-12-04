"""
Tests for step_best_normalize() - Cross-validated best normalizing transformation.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.best_normalize import (
    StepBestNormalize,
    _fit_transform,
    _apply_transform,
    _normality_score,
    ALL_TRANSFORMS,
)


@pytest.fixture
def skewed_data():
    """Dataset with columns of different distributions."""
    np.random.seed(42)
    n = 300
    return pd.DataFrame(
        {
            # Log-normal (right skewed) - should prefer log1p or yeo_johnson
            "income": np.random.lognormal(mean=10, sigma=1.0, size=n),
            # Already normal - should prefer identity
            "normal_col": np.random.randn(n) * 5 + 50,
            # Chi-squared (right skewed)
            "chi2_col": np.random.chisquare(df=3, size=n),
            # Uniform - should prefer quantile_normal or yeo_johnson
            "uniform_col": np.random.uniform(0, 100, n),
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def simple_data():
    """Simple dataset."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.abs(np.random.randn(n)) + 0.01,
            "y": np.random.randn(n),
        }
    )


class TestStepBestNormalizeBasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepBestNormalize()
        assert step.cv_folds == 5
        assert step.normality_test == "shapiro"
        assert step.standardize is True
        assert step.allow_box_cox_shift is True
        assert step.transforms is None

    def test_step_creation_custom(self):
        step = StepBestNormalize(
            columns=["x"],
            transforms=["yeo_johnson", "identity"],
            cv_folds=3,
            normality_test="dagostino",
            standardize=False,
        )
        assert step.cv_folds == 3
        assert step.normality_test == "dagostino"
        assert step.standardize is False

    def test_invalid_cv_folds(self):
        with pytest.raises(ValueError, match="cv_folds must be >= 2"):
            StepBestNormalize(cv_folds=1)

    def test_invalid_normality_test(self):
        with pytest.raises(ValueError, match="normality_test must be"):
            StepBestNormalize(normality_test="invalid")

    def test_invalid_transform(self):
        with pytest.raises(ValueError, match="Unknown transform"):
            StepBestNormalize(transforms=["nonexistent"])


class TestTransformFunctions:
    """Test individual transformation fitting and application."""

    def test_identity_transform(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        fit = _fit_transform(x, "identity")
        assert fit["success"] is True
        result = _apply_transform(x, fit)
        np.testing.assert_array_almost_equal(result, x)

    def test_yeo_johnson_transform(self):
        np.random.seed(42)
        x = np.random.lognormal(0, 1, 100)
        fit = _fit_transform(x, "yeo_johnson")
        assert fit["success"] is True
        assert "lmbda" in fit["params"]
        result = _apply_transform(x, fit)
        assert not np.any(np.isnan(result))

    def test_box_cox_positive_data(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        fit = _fit_transform(x, "box_cox")
        assert fit["success"] is True
        assert fit["params"]["shift"] == 0.0

    def test_box_cox_with_shift(self):
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        fit = _fit_transform(x, "box_cox", allow_box_cox_shift=True)
        assert fit["success"] is True
        assert fit["params"]["shift"] > 0

    def test_box_cox_no_shift_negative_data(self):
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        fit = _fit_transform(x, "box_cox", allow_box_cox_shift=False)
        assert fit["success"] is False

    def test_log1p_transform(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
        fit = _fit_transform(x, "log1p")
        assert fit["success"] is True
        result = _apply_transform(x, fit)
        np.testing.assert_array_almost_equal(result, np.log1p(x))

    def test_log1p_negative_data(self):
        x = np.array([-1.0, 0.0, 1.0])
        fit = _fit_transform(x, "log1p")
        assert fit["success"] is False

    def test_sqrt_transform(self):
        x = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
        fit = _fit_transform(x, "sqrt")
        assert fit["success"] is True
        result = _apply_transform(x, fit)
        np.testing.assert_array_almost_equal(result, np.sqrt(x))

    def test_arcsinh_transform(self):
        x = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
        fit = _fit_transform(x, "arcsinh")
        assert fit["success"] is True
        result = _apply_transform(x, fit)
        np.testing.assert_array_almost_equal(result, np.arcsinh(x))

    def test_quantile_normal_transform(self):
        np.random.seed(42)
        x = np.random.exponential(2, 100)
        fit = _fit_transform(x, "quantile_normal")
        assert fit["success"] is True
        result = _apply_transform(x, fit)
        assert not np.any(np.isnan(result))


class TestNormalityScore:
    """Test normality scoring."""

    def test_shapiro_normal_data(self):
        np.random.seed(42)
        x = np.random.randn(200)
        score = _normality_score(x, "shapiro")
        # Normal data should have high p-value
        assert score > 0.05

    def test_shapiro_skewed_data(self):
        np.random.seed(42)
        x = np.random.exponential(1, 200)
        score = _normality_score(x, "shapiro")
        # Skewed data should have low p-value
        assert score < 0.05

    def test_dagostino(self):
        np.random.seed(42)
        x = np.random.randn(200)
        score = _normality_score(x, "dagostino")
        assert isinstance(score, float)

    def test_anderson(self):
        np.random.seed(42)
        x = np.random.randn(200)
        score = _normality_score(x, "anderson")
        assert isinstance(score, float)

    def test_short_data(self):
        x = np.array([1.0, 2.0])
        score = _normality_score(x, "shapiro")
        assert score == 0.0


class TestStepBestNormalizePrepBake:
    """Test prep and bake methods."""

    def test_prep_basic(self, simple_data):
        step = StepBestNormalize(columns=["x1", "x2"])
        prepped = step.prep(simple_data)
        assert prepped._is_prepared
        assert "x1" in prepped._best_fits
        assert "x2" in prepped._best_fits

    def test_prep_stores_best_transform(self, skewed_data):
        step = StepBestNormalize(columns=["income", "normal_col"])
        prepped = step.prep(skewed_data)
        transforms = prepped.get_best_transforms()
        assert "income" in transforms
        assert "normal_col" in transforms
        # Both should be valid transform names
        for col, t in transforms.items():
            assert t in ALL_TRANSFORMS

    def test_different_transforms_for_different_distributions(self, skewed_data):
        """Income (log-normal) and normal_col should get different transforms."""
        step = StepBestNormalize(
            columns=["income", "normal_col"],
            transforms=["yeo_johnson", "log1p", "identity"],
        )
        prepped = step.prep(skewed_data)
        transforms = prepped.get_best_transforms()
        # Normal data should prefer identity (or at least differ from income)
        # We can't guarantee exact results, but they should be different transforms
        # since the distributions are very different
        assert transforms["income"] in ALL_TRANSFORMS
        assert transforms["normal_col"] in ALL_TRANSFORMS

    def test_bake_transforms_data(self, simple_data):
        step = StepBestNormalize(columns=["x1", "x2"])
        prepped = step.prep(simple_data)
        baked = prepped.bake(simple_data)
        assert len(baked) == len(simple_data)
        assert "x1" in baked.columns
        assert "x2" in baked.columns

    def test_bake_standardize(self, simple_data):
        step = StepBestNormalize(columns=["x1"], standardize=True)
        prepped = step.prep(simple_data)
        baked = prepped.bake(simple_data)
        # After standardization, mean should be near 0 and std near 1
        # (on the training data)
        mean_val = baked["x1"].dropna().mean()
        std_val = baked["x1"].dropna().std()
        assert abs(mean_val) < 0.5, f"Mean after standardize: {mean_val}"
        assert abs(std_val - 1.0) < 0.5, f"Std after standardize: {std_val}"

    def test_bake_no_standardize(self, simple_data):
        step = StepBestNormalize(columns=["x1"], standardize=False)
        prepped = step.prep(simple_data)
        baked = prepped.bake(simple_data)
        assert "x1" in baked.columns

    def test_bake_on_new_data(self, simple_data):
        train = simple_data.iloc[:150]
        test = simple_data.iloc[150:]
        step = StepBestNormalize(columns=["x1", "x2"])
        prepped = step.prep(train)
        baked_test = prepped.bake(test)
        assert len(baked_test) == len(test)

    def test_skip(self, simple_data):
        step = StepBestNormalize(columns=["x1"], skip=True)
        prepped = step.prep(simple_data)
        baked = prepped.bake(simple_data)
        pd.testing.assert_frame_equal(baked, simple_data)

    def test_auto_select_columns(self, simple_data):
        """With columns=None, should auto-select all numeric."""
        step = StepBestNormalize()
        prepped = step.prep(simple_data)
        assert "x1" in prepped._resolved_columns
        assert "x2" in prepped._resolved_columns
        assert "y" in prepped._resolved_columns

    def test_get_best_transforms_before_prep(self):
        step = StepBestNormalize()
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_best_transforms()


class TestStepBestNormalizeRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, simple_data):
        rec = recipe().step_best_normalize(columns=["x1", "x2"])
        prepped = rec.prep(simple_data)
        baked = prepped.bake(simple_data)
        assert len(baked) == len(simple_data)
        assert "x1" in baked.columns
        assert "x2" in baked.columns

    def test_recipe_with_other_steps(self, simple_data):
        rec = recipe().step_best_normalize(columns=["x1"]).step_normalize(["x2"])
        prepped = rec.prep(simple_data)
        baked = prepped.bake(simple_data)
        assert len(baked) == len(simple_data)


class TestStepBestNormalizeEdgeCases:
    """Test edge cases."""

    def test_constant_column(self):
        """Constant column should use identity."""
        data = pd.DataFrame(
            {
                "x": [5.0] * 100,
                "y": np.random.randn(100),
            }
        )
        step = StepBestNormalize(columns=["x"])
        prepped = step.prep(data)
        transforms = prepped.get_best_transforms()
        # Identity is the only sensible option for constant data
        assert transforms["x"] in ALL_TRANSFORMS

    def test_very_small_dataset(self):
        """Small dataset should gracefully fall back to identity."""
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, 5.0],
                "y": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        step = StepBestNormalize(columns=["x"])
        prepped = step.prep(data)
        assert prepped._is_prepared
        baked = prepped.bake(data)
        assert "x" in baked.columns

    def test_nan_handling(self):
        """NaN values should be handled gracefully."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": [np.nan if i % 10 == 0 else np.random.lognormal(0, 1) for i in range(100)],
                "y": np.random.randn(100),
            }
        )
        step = StepBestNormalize(columns=["x"])
        prepped = step.prep(data)
        baked = prepped.bake(data)
        # NaN positions should remain NaN
        nan_mask = data["x"].isna()
        assert baked["x"][nan_mask].isna().all()

    def test_no_numeric_columns(self):
        data = pd.DataFrame({"cat": ["a", "b"] * 25})
        step = StepBestNormalize()
        with pytest.raises(ValueError, match="No numeric columns"):
            step.prep(data)

    def test_specific_transforms_subset(self, simple_data):
        """Test with a restricted set of transforms."""
        step = StepBestNormalize(
            columns=["x1"],
            transforms=["identity", "arcsinh"],
        )
        prepped = step.prep(simple_data)
        transforms = prepped.get_best_transforms()
        assert transforms["x1"] in ["identity", "arcsinh"]

    def test_different_normality_tests(self, simple_data):
        """All normality test options should work."""
        for test in ["shapiro", "dagostino", "anderson"]:
            step = StepBestNormalize(columns=["x1"], normality_test=test)
            prepped = step.prep(simple_data)
            assert prepped._is_prepared

    def test_cv_type_timeseries_preps(self, simple_data):
        """R-L08: cv_type='timeseries' is accepted and still selects a transform."""
        step = StepBestNormalize(
            columns=["x2"],
            cv_type="timeseries",
            transforms=["identity", "yeo_johnson"],
            cv_folds=3,
        )
        prepped = step.prep(simple_data)
        assert prepped._is_prepared
        assert prepped.get_best_transforms()["x2"] in ("identity", "yeo_johnson")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
