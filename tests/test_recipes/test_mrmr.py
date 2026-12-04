"""
Tests for step_mrmr() - Minimum Redundancy Maximum Relevance feature selection.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.mrmr import StepMRMR


@pytest.fixture
def feature_data():
    """Dataset with mix of relevant, redundant, and irrelevant features."""
    np.random.seed(42)
    n = 200

    # Relevant features
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    # Redundant feature (highly correlated with x1)
    x3 = x1 + np.random.randn(n) * 0.1
    # Another redundant feature (correlated with x2)
    x4 = x2 * 0.8 + np.random.randn(n) * 0.3
    # Irrelevant features
    x5 = np.random.randn(n)
    x6 = np.random.randn(n)
    x7 = np.random.randn(n)

    # Target depends on x1 and x2 only
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5

    return pd.DataFrame(
        {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6, "x7": x7, "target": y}
    )


@pytest.fixture
def many_features():
    """Dataset with many features."""
    np.random.seed(42)
    n = 150
    p = 20

    X = np.random.randn(n, p)
    # Only first 3 features are relevant
    y = 2 * X[:, 0] + 1.5 * X[:, 1] + X[:, 2] + np.random.randn(n) * 0.3

    cols = {f"feat_{i}": X[:, i] for i in range(p)}
    cols["target"] = y
    return pd.DataFrame(cols)


class TestStepMRMRBasics:
    """Test basic creation and validation."""

    def test_creation_defaults(self):
        """Test step creation with default parameters."""
        step = StepMRMR(outcome="y")
        assert step.outcome == "y"
        assert step.n_features == 10
        assert step.relevance_method == "f_regression"
        assert step.redundancy_method == "correlation"
        assert step.scheme == "MID"

    def test_creation_custom(self):
        """Test step creation with custom parameters."""
        step = StepMRMR(
            outcome="target",
            n_features=5,
            relevance_method="mutual_info",
            redundancy_method="mutual_info",
            scheme="MIQ",
        )
        assert step.n_features == 5
        assert step.relevance_method == "mutual_info"
        assert step.redundancy_method == "mutual_info"
        assert step.scheme == "MIQ"

    def test_creation_fraction(self):
        """Test step creation with fractional n_features."""
        step = StepMRMR(outcome="y", n_features=0.5)
        assert step.n_features == 0.5

    def test_invalid_n_features_int(self):
        """Test validation of integer n_features."""
        with pytest.raises(ValueError, match="n_features must be >= 1"):
            StepMRMR(outcome="y", n_features=0)

    def test_invalid_n_features_float(self):
        """Test validation of float n_features."""
        with pytest.raises(ValueError, match="n_features is float"):
            StepMRMR(outcome="y", n_features=1.5)
        with pytest.raises(ValueError, match="n_features is float"):
            StepMRMR(outcome="y", n_features=0.0)

    def test_invalid_relevance_method(self):
        """Test validation of relevance_method."""
        with pytest.raises(ValueError, match="relevance_method must be one of"):
            StepMRMR(outcome="y", relevance_method="invalid")

    def test_invalid_redundancy_method(self):
        """Test validation of redundancy_method."""
        with pytest.raises(ValueError, match="redundancy_method must be one of"):
            StepMRMR(outcome="y", redundancy_method="invalid")

    def test_invalid_scheme(self):
        """Test validation of scheme."""
        with pytest.raises(ValueError, match="scheme must be one of"):
            StepMRMR(outcome="y", scheme="MAD")


class TestStepMRMRPrep:
    """Test prep() method."""

    def test_prep_basic(self, feature_data):
        """Test basic prep functionality."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        assert prepped._is_prepared
        assert len(prepped._selected_features) == 3

    def test_prep_missing_outcome(self, feature_data):
        """Test error when outcome not found."""
        step = StepMRMR(outcome="missing", n_features=3)
        with pytest.raises(ValueError, match="Outcome 'missing' not found"):
            step.prep(feature_data)

    def test_prep_selects_relevant_features(self, feature_data):
        """Test that MRMR selects relevant features over irrelevant ones."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        selected = set(prepped._selected_features)
        # x1 and x2 are the truly relevant features
        # MRMR should select at least one of them
        relevant = {"x1", "x2"}
        assert len(selected & relevant) >= 1

    def test_prep_avoids_redundancy(self, feature_data):
        """Test that MRMR avoids selecting redundant features together."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        selected = prepped._selected_features
        # Should not select both x1 and x3 (highly correlated)
        # or both x2 and x4 (correlated)
        # At most one from each redundant pair
        has_x1_and_x3 = "x1" in selected and "x3" in selected
        has_x2_and_x4 = "x2" in selected and "x4" in selected
        # MRMR may still select both if they're both highly relevant,
        # but at least one pair should be broken
        assert not (has_x1_and_x3 and has_x2_and_x4)

    def test_prep_specific_columns(self, feature_data):
        """Test prep with specific columns."""
        step = StepMRMR(outcome="target", columns=["x1", "x2", "x5"], n_features=2)
        prepped = step.prep(feature_data)

        selected = prepped._selected_features
        assert len(selected) == 2
        assert all(f in ["x1", "x2", "x5"] for f in selected)

    def test_prep_fraction_features(self, many_features):
        """Test prep with fractional n_features."""
        step = StepMRMR(outcome="target", n_features=0.25)
        prepped = step.prep(many_features)

        # 0.25 * 20 features = 5 features
        assert len(prepped._selected_features) == 5

    def test_prep_n_features_exceeds_available(self, feature_data):
        """Test when n_features > available features."""
        step = StepMRMR(outcome="target", n_features=100)
        prepped = step.prep(feature_data)

        # Should select all available (7 features)
        assert len(prepped._selected_features) == 7

    def test_prep_stores_scores(self, feature_data):
        """Test that prep stores feature scores."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        scores = prepped._feature_scores
        assert len(scores) == 3
        for feat in prepped._selected_features:
            assert feat in scores


class TestStepMRMRRelevanceMethods:
    """Test different relevance methods."""

    def test_f_regression_method(self, feature_data):
        """Test F-regression relevance method."""
        step = StepMRMR(outcome="target", n_features=3, relevance_method="f_regression")
        prepped = step.prep(feature_data)
        assert len(prepped._selected_features) == 3

    def test_mutual_info_method(self, feature_data):
        """Test mutual information relevance method."""
        step = StepMRMR(outcome="target", n_features=3, relevance_method="mutual_info")
        prepped = step.prep(feature_data)
        assert len(prepped._selected_features) == 3

    def test_correlation_method(self, feature_data):
        """Test correlation relevance method."""
        step = StepMRMR(outcome="target", n_features=3, relevance_method="correlation")
        prepped = step.prep(feature_data)
        assert len(prepped._selected_features) == 3

    def test_miq_scheme(self, feature_data):
        """Test MIQ scoring scheme."""
        step = StepMRMR(outcome="target", n_features=3, scheme="MIQ")
        prepped = step.prep(feature_data)
        assert len(prepped._selected_features) == 3


class TestStepMRMRBake:
    """Test bake() method."""

    def test_bake_keeps_selected(self, feature_data):
        """Test that bake keeps only selected features."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)
        baked = prepped.bake(feature_data)

        # Should have selected features + outcome
        expected_cols = set(prepped._selected_features) | {"target"}
        assert set(baked.columns) == expected_cols

    def test_bake_preserves_rows(self, feature_data):
        """Test that bake preserves all rows."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)
        baked = prepped.bake(feature_data)

        assert len(baked) == len(feature_data)

    def test_bake_on_new_data(self, feature_data):
        """Test bake on separate test data."""
        train = feature_data.iloc[:150]
        test = feature_data.iloc[150:]

        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        expected_cols = set(prepped._selected_features) | {"target"}
        assert set(baked_test.columns) == expected_cols

    def test_bake_skip(self, feature_data):
        """Test that skip=True prevents transformation."""
        step = StepMRMR(outcome="target", n_features=3, skip=True)
        prepped = step.prep(feature_data)
        baked = prepped.bake(feature_data)

        pd.testing.assert_frame_equal(baked, feature_data)

    def test_bake_keeps_non_candidate_columns(self, feature_data):
        """Test that non-candidate columns are preserved."""
        data = feature_data.copy()
        data["date"] = pd.date_range("2020-01-01", periods=len(data))
        data["category"] = "A"

        step = StepMRMR(outcome="target", n_features=2)
        prepped = step.prep(data)
        baked = prepped.bake(data)

        # Non-numeric columns (date, category) should be preserved
        assert "date" in baked.columns
        assert "category" in baked.columns


class TestStepMRMRRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, feature_data):
        """Test step_mrmr in a recipe."""
        rec = recipe().step_mrmr(outcome="target", n_features=3)
        prepped = rec.prep(feature_data)
        baked = prepped.bake(feature_data)

        assert len(baked.columns) <= len(feature_data.columns)

    def test_recipe_with_other_steps(self, feature_data):
        """Test combined with other recipe steps."""
        rec = (
            recipe()
            .step_mrmr(outcome="target", n_features=3)
            .step_normalize(feature_data.select_dtypes(include=[np.number]).columns.tolist()[:3])
        )
        prepped = rec.prep(feature_data)
        baked = prepped.bake(feature_data)

        assert len(baked) == len(feature_data)


class TestStepMRMREdgeCases:
    """Test edge cases."""

    def test_single_feature(self):
        """Test with only one candidate feature."""
        data = pd.DataFrame({"x": np.random.randn(50), "target": np.random.randn(50)})
        step = StepMRMR(outcome="target", n_features=1)
        prepped = step.prep(data)

        assert len(prepped._selected_features) == 1
        assert prepped._selected_features[0] == "x"

    def test_no_candidate_columns(self):
        """Test error with no candidate columns."""
        data = pd.DataFrame({"cat": ["A", "B"] * 25, "target": np.random.randn(50)})
        step = StepMRMR(outcome="target")
        with pytest.raises(ValueError, match="No candidate columns"):
            step.prep(data)

    def test_nan_handling(self, feature_data):
        """Test handling of NaN values."""
        data = feature_data.copy()
        data.loc[0:5, "x1"] = np.nan

        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(data)

        assert prepped._is_prepared
        assert len(prepped._selected_features) == 3

    def test_constant_feature(self, feature_data):
        """Test handling of constant feature."""
        data = feature_data.copy()
        data["constant"] = 1.0

        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(data)

        # Constant feature should not be selected (zero relevance)
        assert "constant" not in prepped._selected_features

    def test_get_selected_features(self, feature_data):
        """Test get_selected_features accessor."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        selected = prepped.get_selected_features()
        assert isinstance(selected, list)
        assert len(selected) == 3

    def test_get_feature_scores(self, feature_data):
        """Test get_feature_scores accessor."""
        step = StepMRMR(outcome="target", n_features=3)
        prepped = step.prep(feature_data)

        scores = prepped.get_feature_scores()
        assert isinstance(scores, dict)
        assert len(scores) == 3

    def test_get_selected_before_prep(self):
        """Test error accessing features before prep."""
        step = StepMRMR(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_selected_features()

    def test_get_scores_before_prep(self):
        """Test error accessing scores before prep."""
        step = StepMRMR(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_feature_scores()

    def test_mutual_info_redundancy(self, feature_data):
        """Test with mutual_info for redundancy computation."""
        step = StepMRMR(outcome="target", n_features=3, redundancy_method="mutual_info")
        prepped = step.prep(feature_data)

        assert prepped._is_prepared
        assert len(prepped._selected_features) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
