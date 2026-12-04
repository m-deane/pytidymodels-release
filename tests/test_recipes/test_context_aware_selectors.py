"""
Tests for context-aware selectors.

These tests verify that predictor selectors correctly exclude the outcome
column when used within a Recipe context.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.selectors import (
    all_predictors,
    all_outcomes,
    all_numeric_predictors,
    all_nominal_predictors,
    resolve_selector,
)


@pytest.fixture
def sample_data():
    """Create sample data with custom outcome column."""
    return pd.DataFrame(
        {
            "refinery_kbd": [100, 110, 120, 130, 140],
            "brent": [50.0, 55.0, 60.0, 65.0, 70.0],
            "dubai": [48.0, 52.0, 57.0, 62.0, 67.0],
            "wti": [45.0, 50.0, 55.0, 60.0, 65.0],
            "region": ["A", "B", "A", "B", "A"],
        }
    )


@pytest.fixture
def data_with_y():
    """Create sample data with standard 'y' outcome column."""
    return pd.DataFrame(
        {
            "y": [1, 2, 3, 4, 5],
            "x1": [10, 20, 30, 40, 50],
            "x2": [100, 200, 300, 400, 500],
        }
    )


class TestResolveSelector:
    """Tests for resolve_selector with outcome context."""

    def test_resolve_without_outcome(self, sample_data):
        """Without outcome context, custom outcome names are included."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, sample_data)
        # refinery_kbd is included because it's not in default exclusion list
        assert "brent" in result
        assert "dubai" in result
        assert "wti" in result
        assert "refinery_kbd" in result
        assert "region" not in result  # nominal column

    def test_resolve_with_explicit_outcome(self, sample_data):
        """With explicit outcome, it should be excluded."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert "brent" in result
        assert "dubai" in result
        assert "wti" in result
        assert "refinery_kbd" not in result

    def test_resolve_with_dataframe_attribute(self, sample_data):
        """With _recipe_outcome attribute, outcome should be excluded."""
        data = sample_data.copy()
        data._recipe_outcome = "refinery_kbd"
        selector = all_numeric_predictors()
        result = resolve_selector(selector, data)
        assert "refinery_kbd" not in result
        assert "brent" in result

    def test_standard_outcome_names_excluded(self, data_with_y):
        """Standard outcome names (y, target, outcome) are always excluded."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, data_with_y)
        assert "y" not in result
        assert "x1" in result
        assert "x2" in result


class TestAllPredictors:
    """Tests for all_predictors() selector."""

    def test_excludes_outcome_with_context(self, sample_data):
        """all_predictors should exclude outcome when context is provided."""
        selector = all_predictors()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert "refinery_kbd" not in result
        assert "brent" in result
        assert "region" in result  # includes nominal columns

    def test_has_accepts_outcome_attribute(self):
        """Selector should have accepts_outcome attribute."""
        selector = all_predictors()
        assert hasattr(selector, "accepts_outcome")
        assert selector.accepts_outcome is True


class TestAllOutcomes:
    """Tests for all_outcomes() selector."""

    def test_returns_explicit_outcome(self, sample_data):
        """all_outcomes should return the explicitly provided outcome."""
        selector = all_outcomes()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert result == ["refinery_kbd"]

    def test_returns_standard_outcome_names(self, data_with_y):
        """Without explicit outcome, returns standard outcome names."""
        selector = all_outcomes()
        result = resolve_selector(selector, data_with_y)
        assert "y" in result


class TestAllNumericPredictors:
    """Tests for all_numeric_predictors() selector."""

    def test_excludes_nominal_columns(self, sample_data):
        """Should exclude non-numeric columns."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert "region" not in result

    def test_excludes_outcome_with_context(self, sample_data):
        """Should exclude outcome when context is provided."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert "refinery_kbd" not in result


class TestAllNominalPredictors:
    """Tests for all_nominal_predictors() selector."""

    def test_returns_only_nominal(self, sample_data):
        """Should return only non-numeric columns."""
        selector = all_nominal_predictors()
        result = resolve_selector(selector, sample_data, outcome="refinery_kbd")
        assert result == ["region"]

    def test_excludes_outcome_if_nominal(self):
        """Should exclude outcome even if it's nominal."""
        data = pd.DataFrame(
            {
                "category_outcome": ["A", "B", "C"],
                "x": [1, 2, 3],
                "cat": ["X", "Y", "Z"],
            }
        )
        selector = all_nominal_predictors()
        result = resolve_selector(selector, data, outcome="category_outcome")
        assert "category_outcome" not in result
        assert "cat" in result


class TestRecipeExtractsOutcome:
    """Tests for Recipe._extract_outcome_from_formula()."""

    def test_extracts_simple_outcome(self, sample_data):
        """Should extract outcome from simple formula."""
        rec = recipe("refinery_kbd ~ brent + dubai", data=sample_data)
        assert rec._extract_outcome_from_formula() == "refinery_kbd"

    def test_extracts_dot_formula(self, sample_data):
        """Should extract outcome from dot formula."""
        rec = recipe("refinery_kbd ~ .", data=sample_data)
        assert rec._extract_outcome_from_formula() == "refinery_kbd"

    def test_returns_none_without_formula(self, sample_data):
        """Should return None if no formula."""
        rec = recipe(data=sample_data)
        assert rec._extract_outcome_from_formula() is None

    def test_returns_none_without_tilde(self, sample_data):
        """Should return None if formula has no tilde."""
        rec = recipe(data=sample_data)
        rec.formula = "no_tilde_here"
        assert rec._extract_outcome_from_formula() is None


class TestRecipeWithPCA:
    """Tests for Recipe with PCA step using context-aware selectors."""

    def test_pca_preserves_outcome(self, sample_data):
        """PCA should not transform the outcome column."""
        rec = (
            recipe("refinery_kbd ~ .", data=sample_data)
            .step_normalize(all_numeric_predictors())
            .step_pca(all_numeric_predictors(), num_comp=2)
        )
        rec_fit = rec.prep(sample_data)
        result = rec_fit.bake(sample_data)

        # Outcome should be preserved
        assert "refinery_kbd" in result.columns
        # PC columns should be created
        assert "PC1" in result.columns
        assert "PC2" in result.columns
        # Original predictors should be replaced
        assert "brent" not in result.columns
        # Outcome values should be unchanged
        assert list(result["refinery_kbd"]) == list(sample_data["refinery_kbd"])

    def test_pca_with_standard_outcome_name(self, data_with_y):
        """PCA should preserve standard outcome names too."""
        rec = (
            recipe("y ~ .", data=data_with_y)
            .step_normalize(all_numeric_predictors())
            .step_pca(all_numeric_predictors(), num_comp=1)
        )
        rec_fit = rec.prep(data_with_y)
        result = rec_fit.bake(data_with_y)

        assert "y" in result.columns
        assert "PC1" in result.columns


class TestRecipeWithPoly:
    """Tests for Recipe with polynomial step."""

    def test_poly_inplace_false_preserves_columns(self, sample_data):
        """Polynomial with inplace=False should preserve original columns."""
        rec = (
            recipe("refinery_kbd ~ brent + dubai", data=sample_data)
            .step_normalize(all_numeric_predictors())
            .step_poly(["brent", "dubai"], degree=2, inplace=False)
        )
        rec_fit = rec.prep(sample_data)
        result = rec_fit.bake(sample_data)

        # Outcome should be preserved
        assert "refinery_kbd" in result.columns
        # Original columns should be preserved (inplace=False)
        assert "brent" in result.columns
        assert "dubai" in result.columns


class TestBackwardsCompatibility:
    """Tests to ensure backwards compatibility."""

    def test_selectors_work_without_recipe(self):
        """Selectors should work without Recipe context."""
        data = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        selector = all_numeric_predictors()
        # Should still work, excluding standard names
        result = selector(data)
        assert "x" in result
        assert "y" not in result  # excluded by default

    def test_resolve_selector_no_outcome(self):
        """resolve_selector should work without outcome parameter."""
        data = pd.DataFrame({"x": [1, 2], "z": [3, 4]})
        selector = all_numeric_predictors()
        result = resolve_selector(selector, data)
        assert "x" in result
        assert "z" in result


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_dataframe(self):
        """Should handle empty DataFrame."""
        data = pd.DataFrame()
        selector = all_numeric_predictors()
        result = resolve_selector(selector, data, outcome="y")
        assert result == []

    def test_outcome_not_in_data(self, sample_data):
        """Should handle when outcome is not in data."""
        selector = all_numeric_predictors()
        result = resolve_selector(selector, sample_data, outcome="nonexistent")
        # Should still return predictors, just not exclude anything extra
        assert "brent" in result

    def test_all_columns_are_outcome(self):
        """Should handle when all columns match outcome."""
        data = pd.DataFrame({"y": [1, 2]})
        selector = all_numeric_predictors()
        result = resolve_selector(selector, data)
        assert result == []

    def test_outcome_with_spaces(self):
        """Should handle outcome names with spaces in formula."""
        data = pd.DataFrame({"my outcome": [1, 2], "x": [3, 4]})
        rec = recipe("my outcome ~ x", data=data)
        # Note: This may not work perfectly due to formula parsing limitations
        # but the basic extraction should work
        outcome = rec._extract_outcome_from_formula()
        assert outcome == "my outcome"
