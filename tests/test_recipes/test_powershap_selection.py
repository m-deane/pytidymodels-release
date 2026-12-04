"""
Tests for step_select_powershap() - PowerSHAP feature selection.

Test 1 (import guard) always runs regardless of whether powershap is installed.
Tests 2-5 are skipped when powershap is not installed.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

# Import the class directly so test 1 always runs.
from py_recipes.steps.powershap_selection import StepSelectPowershap

# Detect powershap availability without skipping the whole module.
try:
    import powershap  # noqa: F401

    _POWERSHAP_INSTALLED = True
except ImportError:
    _POWERSHAP_INSTALLED = False

# Marker applied to tests 2-5.
requires_powershap = pytest.mark.skipif(
    not _POWERSHAP_INSTALLED,
    reason="powershap not installed (pip install powershap)",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Regression dataset: 100 rows, 10 numeric predictors, continuous y."""
    np.random.seed(0)
    n, p = 100, 10
    X = np.random.randn(n, p)
    y = 3 * X[:, 0] + 2 * X[:, 1] + np.random.randn(n) * 0.5
    cols = {f"x{i}": X[:, i] for i in range(p)}
    cols["target"] = y
    return pd.DataFrame(cols)


@pytest.fixture
def classification_data():
    """Classification dataset: 100 rows, 10 numeric predictors, binary y."""
    np.random.seed(1)
    n, p = 100, 10
    X = np.random.randn(n, p)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    cols = {f"x{i}": X[:, i] for i in range(p)}
    cols["target"] = y
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Test 1 — import guard (always runs, no powershap needed)
# ---------------------------------------------------------------------------


class TestImportGuard:
    """Test that a helpful ImportError is raised when powershap is missing."""

    def test_import_guard_raises_import_error(self):
        """When POWERSHAP_AVAILABLE is False, prep() must raise ImportError."""
        import py_recipes.steps.powershap_selection as ps_module

        step = StepSelectPowershap(outcome="target")
        data = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "target": [1.0, 2.0, 3.0]})

        with patch.object(ps_module, "POWERSHAP_AVAILABLE", False):
            with pytest.raises(ImportError, match="powershap not installed"):
                step.prep(data)


# ---------------------------------------------------------------------------
# Tests 2-5 — require powershap (skipped when not installed)
# ---------------------------------------------------------------------------


class TestBasicRegression:
    """Test step works on a continuous regression target."""

    @requires_powershap
    def test_basic_regression_fits_without_error(self, regression_data):
        """Prep and bake succeed on a regression problem."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(regression_data)

        assert prepped._is_prepared
        baked = prepped.bake(regression_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(regression_data)

    @requires_powershap
    def test_basic_regression_returns_columns(self, regression_data):
        """Baked data has at least 1 column."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(regression_data)
        baked = prepped.bake(regression_data)

        # outcome is preserved; there should be some feature columns
        assert "target" in baked.columns
        assert len(baked.columns) >= 1


class TestBasicClassification:
    """Test step works on a binary classification target."""

    @requires_powershap
    def test_basic_classification_fits_without_error(self, classification_data):
        """Prep and bake succeed on a classification problem."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(classification_data)

        assert prepped._is_prepared
        baked = prepped.bake(classification_data)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(classification_data)


class TestSelectedFeaturesAttribute:
    """Test that selected_features_ is populated correctly after prep."""

    @requires_powershap
    def test_selected_features_is_list(self, regression_data):
        """selected_features_ is a list after prep."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(regression_data)

        assert isinstance(prepped.selected_features_, list)

    @requires_powershap
    def test_selected_features_not_empty_or_at_least_valid(self, regression_data):
        """selected_features_ contains strings that are column names."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(regression_data)

        for feat in prepped.selected_features_:
            assert isinstance(feat, str)
            assert feat in regression_data.columns

    @requires_powershap
    def test_selected_features_excludes_outcome(self, regression_data):
        """The outcome column is never in selected_features_."""
        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(regression_data)

        assert "target" not in prepped.selected_features_


class TestPipelineIntegration:
    """Test that step works inside a full Recipe.prep().bake() pipeline."""

    @requires_powershap
    def test_pipeline_integration(self, regression_data):
        """step_select_powershap integrates correctly in a Recipe."""
        from py_recipes import recipe

        rec = recipe().step_select_powershap(outcome="target", iterations=3)
        prepped = rec.prep(regression_data)
        baked = prepped.bake(regression_data)

        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(regression_data)

    @requires_powershap
    def test_bake_on_new_data(self, regression_data):
        """Selected features from training are applied to new data."""
        train = regression_data.iloc[:80]
        test = regression_data.iloc[80:]

        step = StepSelectPowershap(outcome="target", iterations=3)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        for col in baked_test.columns:
            assert col in regression_data.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
