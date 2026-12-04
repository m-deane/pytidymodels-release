"""
Tests for step_dt_pred_features() - Decision tree prediction features.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.dt_pred_features import StepDtPredFeatures


@pytest.fixture
def regression_data():
    """Dataset with nonlinear relationship for regression."""
    np.random.seed(42)
    n = 200
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    y = x1**2 + x2 * x3 + np.random.randn(n) * 0.5
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "target": y,
        }
    )


@pytest.fixture
def classification_data():
    """Dataset for classification task."""
    np.random.seed(42)
    n = 200
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = (x1 + x2 > 0).astype(int)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "target": y,
        }
    )


@pytest.fixture
def data_with_nan():
    """Dataset containing NaN values."""
    np.random.seed(42)
    n = 100
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = x1 + x2
    # Inject some NaN
    x1[5] = np.nan
    x2[10] = np.nan
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


# ── Creation and validation ────────────────────────────────────────


class TestStepDtPredFeaturesCreation:

    def test_basic_creation(self):
        step = StepDtPredFeatures(outcome="target")
        assert step.outcome == "target"
        assert step.variables_per_tree == "all"
        assert step.max_depth == 3
        assert step.min_samples_leaf == 20
        assert step.task == "regression"
        assert step.n_trees == 1

    def test_custom_params(self):
        step = StepDtPredFeatures(
            outcome="y",
            variables_per_tree=2,
            max_depth=5,
            min_samples_leaf=10,
            task="classification",
            n_trees=3,
            random_state=123,
        )
        assert step.variables_per_tree == 2
        assert step.max_depth == 5
        assert step.n_trees == 3

    def test_invalid_task(self):
        with pytest.raises(ValueError, match="task must be"):
            StepDtPredFeatures(outcome="y", task="bad")

    def test_invalid_max_depth(self):
        with pytest.raises(ValueError, match="max_depth must be >= 1"):
            StepDtPredFeatures(outcome="y", max_depth=0)

    def test_invalid_min_samples_leaf(self):
        with pytest.raises(ValueError, match="min_samples_leaf must be >= 1"):
            StepDtPredFeatures(outcome="y", min_samples_leaf=0)

    def test_invalid_n_trees(self):
        with pytest.raises(ValueError, match="n_trees must be >= 1"):
            StepDtPredFeatures(outcome="y", n_trees=0)

    def test_invalid_variables_per_tree(self):
        with pytest.raises(ValueError, match="variables_per_tree must be >= 1"):
            StepDtPredFeatures(outcome="y", variables_per_tree=0)


# ── Prep ────────────────────────────────────────────────────────────


class TestStepDtPredFeaturesPrep:

    def test_prep_basic(self, regression_data):
        step = StepDtPredFeatures(outcome="target", random_state=42)
        prepped = step.prep(regression_data)
        assert prepped._is_prepared
        assert len(prepped._trees) == 1
        assert len(prepped._feature_names) == 1

    def test_prep_missing_outcome(self, regression_data):
        step = StepDtPredFeatures(outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome 'nonexistent' not found"):
            step.prep(regression_data)

    def test_prep_excludes_outcome(self, regression_data):
        step = StepDtPredFeatures(outcome="target", random_state=42)
        prepped = step.prep(regression_data)
        assert "target" not in prepped._resolved_columns

    def test_prep_explicit_columns(self, regression_data):
        step = StepDtPredFeatures(
            outcome="target",
            columns=["x1", "x2"],
            random_state=42,
        )
        prepped = step.prep(regression_data)
        assert prepped._resolved_columns == ["x1", "x2"]

    def test_prep_selector_callable(self, regression_data):
        from py_recipes.selectors import all_numeric

        step = StepDtPredFeatures(
            outcome="target",
            columns=all_numeric(),
            random_state=42,
        )
        prepped = step.prep(regression_data)
        assert prepped._is_prepared
        assert "target" not in prepped._resolved_columns

    def test_prep_skip(self, regression_data):
        step = StepDtPredFeatures(outcome="target", skip=True)
        prepped = step.prep(regression_data)
        assert not prepped._is_prepared

    def test_prep_no_numeric_columns(self):
        data = pd.DataFrame(
            {
                "cat": ["a", "b", "c"] * 20,
                "target": np.random.randn(60),
            }
        )
        step = StepDtPredFeatures(outcome="target")
        with pytest.raises(ValueError, match="No numeric predictor columns"):
            step.prep(data)


# ── Bake ────────────────────────────────────────────────────────────


class TestStepDtPredFeaturesBake:

    def test_bake_single_tree(self, regression_data):
        step = StepDtPredFeatures(outcome="target", random_state=42)
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert "dt_pred_1" in baked.columns
        assert len(baked) == len(regression_data)
        # Predictions should be numeric, not all the same
        assert baked["dt_pred_1"].nunique() > 1

    def test_bake_multiple_trees(self, regression_data):
        step = StepDtPredFeatures(
            outcome="target",
            n_trees=3,
            random_state=42,
        )
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert "dt_pred_1" in baked.columns
        assert "dt_pred_2" in baked.columns
        assert "dt_pred_3" in baked.columns

    def test_bake_variables_per_tree(self, regression_data):
        step = StepDtPredFeatures(
            outcome="target",
            variables_per_tree=2,
            random_state=42,
        )
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        # With 3 columns and window size 2: 2 trees
        new_cols = [c for c in baked.columns if c.startswith("dt_pred_")]
        assert len(new_cols) == 2

    def test_bake_classification(self, classification_data):
        step = StepDtPredFeatures(
            outcome="target",
            task="classification",
            random_state=42,
        )
        prepped = step.prep(classification_data)
        baked = prepped.bake(classification_data)

        assert "dt_pred_1" in baked.columns
        # Classification predictions should be 0 or 1
        assert set(baked["dt_pred_1"].unique()).issubset({0, 1})

    def test_bake_drop_original(self, regression_data):
        step = StepDtPredFeatures(
            outcome="target",
            drop_original=True,
            random_state=42,
        )
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert "x1" not in baked.columns
        assert "x2" not in baked.columns
        assert "x3" not in baked.columns
        assert "dt_pred_1" in baked.columns

    def test_bake_preserves_other_columns(self, regression_data):
        step = StepDtPredFeatures(outcome="target", random_state=42)
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        for col in regression_data.columns:
            assert col in baked.columns

    def test_bake_with_nan(self, data_with_nan):
        step = StepDtPredFeatures(
            outcome="target",
            random_state=42,
            min_samples_leaf=5,
        )
        prepped = step.prep(data_with_nan)
        baked = prepped.bake(data_with_nan)

        assert "dt_pred_1" in baked.columns
        # Should not have NaN in predictions (filled with 0 internally)
        assert not baked["dt_pred_1"].isna().any()

    def test_bake_new_data(self, regression_data):
        """Test bake on unseen data (like a test set)."""
        train = regression_data.iloc[:150]
        test = regression_data.iloc[150:]

        step = StepDtPredFeatures(outcome="target", random_state=42)
        prepped = step.prep(train)
        baked = prepped.bake(test)

        assert "dt_pred_1" in baked.columns
        assert len(baked) == len(test)

    def test_bake_max_depth_effect(self, regression_data):
        """Deeper trees should produce more diverse predictions."""
        step_shallow = StepDtPredFeatures(outcome="target", max_depth=1, random_state=42)
        step_deep = StepDtPredFeatures(outcome="target", max_depth=5, random_state=42)
        baked_shallow = step_shallow.prep(regression_data).bake(regression_data)
        baked_deep = step_deep.prep(regression_data).bake(regression_data)

        # Deeper tree should produce more unique predictions
        assert baked_deep["dt_pred_1"].nunique() >= baked_shallow["dt_pred_1"].nunique()


# ── Recipe integration ──────────────────────────────────────────────


class TestStepDtPredFeaturesRecipe:

    def test_recipe_integration(self, regression_data):
        rec = recipe().step_dt_pred_features(
            outcome="target",
            max_depth=2,
            random_state=42,
        )
        prepped = rec.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert "dt_pred_1" in baked.columns
        assert len(baked) == len(regression_data)

    def test_recipe_with_other_steps(self, regression_data):
        rec = (
            recipe()
            .step_dt_pred_features(
                outcome="target",
                max_depth=2,
                random_state=42,
            )
            .step_normalize(["x1", "x2", "x3"])
        )
        prepped = rec.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert "dt_pred_1" in baked.columns
        assert abs(baked["x1"].mean()) < 0.01

    def test_recipe_multiple_trees(self, regression_data):
        rec = recipe().step_dt_pred_features(
            outcome="target",
            n_trees=3,
            random_state=42,
        )
        prepped = rec.prep(regression_data)
        baked = prepped.bake(regression_data)

        dt_cols = [c for c in baked.columns if c.startswith("dt_pred_")]
        assert len(dt_cols) == 3


# ── Edge cases ──────────────────────────────────────────────────────


class TestStepDtPredFeaturesEdgeCases:

    def test_skip_bake(self, regression_data):
        step = StepDtPredFeatures(outcome="target", skip=True)
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)
        assert set(baked.columns) == set(regression_data.columns)

    def test_single_column(self):
        """Single predictor column should work."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": np.random.randn(100),
                "y": np.random.randn(100),
            }
        )
        step = StepDtPredFeatures(
            outcome="y",
            columns=["x"],
            random_state=42,
            min_samples_leaf=5,
        )
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "dt_pred_1" in baked.columns

    def test_n_trees_with_random_subsets(self, regression_data):
        """Multiple trees with variables_per_tree should create diverse features."""
        step = StepDtPredFeatures(
            outcome="target",
            variables_per_tree=2,
            n_trees=3,
            random_state=42,
        )
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        dt_cols = [c for c in baked.columns if c.startswith("dt_pred_")]
        assert len(dt_cols) == 3

    def test_small_dataset(self):
        """Small dataset should handle gracefully (may skip trees)."""
        data = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, 5.0],
                "y": [2.0, 4.0, 6.0, 8.0, 10.0],
            }
        )
        step = StepDtPredFeatures(
            outcome="y",
            min_samples_leaf=2,
            random_state=42,
        )
        prepped = step.prep(data)
        assert prepped._is_prepared

    def test_constant_predictor(self):
        """Constant predictor should still produce a tree (predicting mean)."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": [5.0] * 50,
                "y": np.random.randn(50),
            }
        )
        step = StepDtPredFeatures(
            outcome="y",
            columns=["x"],
            min_samples_leaf=5,
            random_state=42,
        )
        prepped = step.prep(data)
        baked = prepped.bake(data)
        # All predictions should be the same (constant input)
        assert baked["dt_pred_1"].nunique() == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
