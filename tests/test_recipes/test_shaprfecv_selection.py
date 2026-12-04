"""
Tests for step_select_shaprfecv() - SHAP-based Recursive Feature Elimination
with Cross-Validation using probatus ShapRFECV.
"""

import pytest
import pandas as pd
import numpy as np
from unittest import mock

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Regression dataset: 150 rows, 10 continuous features, continuous y."""
    np.random.seed(42)
    n = 150
    p = 10
    X = np.random.randn(n, p)
    # Only the first 3 features are truly relevant
    y = 2.0 * X[:, 0] + 1.5 * X[:, 1] + X[:, 2] + np.random.randn(n) * 0.5
    cols = {f"feat_{i}": X[:, i] for i in range(p)}
    cols["target"] = y
    return pd.DataFrame(cols)


@pytest.fixture
def classification_data():
    """Binary classification dataset: 150 rows, 10 features, binary y."""
    np.random.seed(0)
    n = 150
    p = 10
    X = np.random.randn(n, p)
    # Binary target based on first two features
    logit = X[:, 0] + X[:, 1]
    y = (logit > 0).astype(int)
    cols = {f"feat_{i}": X[:, i] for i in range(p)}
    cols["target"] = y
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Test 1: import guard — probatus not available
# ---------------------------------------------------------------------------


class TestImportGuard:
    """Verify helpful ImportError when probatus is not installed."""

    def test_import_guard_raises(self):
        """prep() should raise ImportError with install instruction when probatus absent."""
        import py_recipes.steps.shaprfecv_selection as mod

        original = mod.PROBATUS_AVAILABLE

        try:
            mod.PROBATUS_AVAILABLE = False
            from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV

            step = StepSelectShapRFECV(outcome="target")
            data = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "target": [0.0, 1.0, 0.5]})

            with pytest.raises(ImportError, match="probatus not installed"):
                step.prep(data)
        finally:
            mod.PROBATUS_AVAILABLE = original


# ---------------------------------------------------------------------------
# Tests 2-5: require probatus
# ---------------------------------------------------------------------------


class TestBasicRegression:
    """Test ShapRFECV on a regression task."""

    def test_basic_regression(self, regression_data):
        """Fits without error on a continuous regression dataset."""
        probatus = pytest.importorskip("probatus")  # noqa: F841

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
        )
        prepped = step.prep(regression_data)

        assert prepped._is_prepared
        assert isinstance(prepped.selected_features_, list)
        assert len(prepped.selected_features_) >= 1

    def test_basic_regression_auto_model(self, regression_data):
        """Auto model selection works for regression (no model provided)."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV

        step = StepSelectShapRFECV(
            outcome="target",
            step=0.5,
            cv=3,
        )
        prepped = step.prep(regression_data)

        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1


class TestBasicClassification:
    """Test ShapRFECV on a binary classification task."""

    def test_basic_classification(self, classification_data):
        """Fits without error on a binary classification dataset."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
            scoring="accuracy",
        )
        prepped = step.prep(classification_data)

        assert prepped._is_prepared
        assert isinstance(prepped.selected_features_, list)
        assert len(prepped.selected_features_) >= 1

    def test_basic_classification_auto_model(self, classification_data):
        """Auto model selection works for classification (no model provided)."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV

        step = StepSelectShapRFECV(
            outcome="target",
            step=0.5,
            cv=3,
        )
        prepped = step.prep(classification_data)

        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1


class TestSelectedFeaturesAttribute:
    """Test that selected_features_ is populated after prep."""

    def test_selected_features_set_after_prep(self, regression_data):
        """selected_features_ is a non-empty list after prep()."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
        )
        assert step.selected_features_ == []  # empty before prep
        assert not step._is_prepared

        prepped = step.prep(regression_data)
        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1
        assert all(isinstance(f, str) for f in prepped.selected_features_)

    def test_selected_features_subset_of_candidates(self, regression_data):
        """All selected features must be from the candidate columns."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestRegressor

        candidate_cols = [f"feat_{i}" for i in range(10)]
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            columns=candidate_cols,
            model=model,
            step=0.5,
            cv=3,
        )
        prepped = step.prep(regression_data)

        for feat in prepped.selected_features_:
            assert feat in candidate_cols, f"Selected feature '{feat}' not in candidate columns"

    def test_n_features_to_select(self, regression_data):
        """n_features_to_select limits the output to that exact count."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
            n_features_to_select=3,
        )
        prepped = step.prep(regression_data)

        assert len(prepped.selected_features_) == 3


class TestPipelineIntegration:
    """Test full Recipe.prep().bake() pipeline."""

    def test_full_recipe_pipeline(self, regression_data):
        """step_select_shaprfecv integrates with Recipe prep/bake."""
        pytest.importorskip("probatus")

        from py_recipes import recipe
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        rec = recipe().step_select_shaprfecv(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
        )
        prepped = rec.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert isinstance(baked, pd.DataFrame)
        # Baked data should have fewer columns than original
        assert len(baked.columns) <= len(regression_data.columns)
        # Outcome should be preserved
        assert "target" in baked.columns
        # Row count must be preserved
        assert len(baked) == len(regression_data)

    def test_bake_on_new_data(self, regression_data):
        """Bake applies selection learned on train to separate test data."""
        pytest.importorskip("probatus")

        from py_recipes import recipe
        from sklearn.ensemble import RandomForestRegressor

        train = regression_data.iloc[:120].reset_index(drop=True)
        test = regression_data.iloc[120:].reset_index(drop=True)

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        rec = recipe().step_select_shaprfecv(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
        )
        prepped = rec.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        # Columns must match what was learned on train
        baked_train = prepped.bake(train)
        assert set(baked_test.columns) == set(baked_train.columns)

    def test_non_candidate_columns_preserved(self, regression_data):
        """Non-numeric and non-candidate columns are kept after baking."""
        pytest.importorskip("probatus")

        from py_recipes import recipe
        from sklearn.ensemble import RandomForestRegressor

        data = regression_data.copy()
        data["date"] = pd.date_range("2020-01-01", periods=len(data))
        data["group"] = "A"

        candidate_cols = [f"feat_{i}" for i in range(10)]
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        rec = recipe().step_select_shaprfecv(
            outcome="target",
            columns=candidate_cols,
            model=model,
            step=0.5,
            cv=3,
        )
        prepped = rec.prep(data)
        baked = prepped.bake(data)

        # Non-candidate columns must survive
        assert "date" in baked.columns
        assert "group" in baked.columns
        assert "target" in baked.columns

    def test_bake_skip(self, regression_data):
        """skip=True returns original data unchanged."""
        pytest.importorskip("probatus")

        from py_recipes.steps.shaprfecv_selection import StepSelectShapRFECV
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        step = StepSelectShapRFECV(
            outcome="target",
            model=model,
            step=0.5,
            cv=3,
            skip=True,
        )
        # prep with skip=True returns self unchanged
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        pd.testing.assert_frame_equal(baked, regression_data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
