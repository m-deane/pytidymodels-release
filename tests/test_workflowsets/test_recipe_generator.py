"""
Comprehensive tests for recipe_generator module.

Tests the generate_recipe_combinations() function and related utilities
for creating recipe combinations from grouped step options.
"""

import pytest
import pandas as pd
import numpy as np
from typing import List, Any

from py_workflowsets.recipe_generator import (
    generate_recipe_combinations,
    generate_recipe_grid,
    count_recipe_combinations,
    _extract_step_name,
    _get_option_name,
    _make_unique_names,
    _validate_step_groups,
)
from py_recipes import Recipe
from py_recipes.steps import (
    StepNormalize,
    StepCenter,
    StepScale,
    StepRange,
    StepPCA,
    StepVif,
    StepDummy,
    StepLog,
    StepLag,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_data():
    """Create sample data for testing recipes."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "y": np.random.randn(100),
            "x1": np.random.randn(100),
            "x2": np.random.randn(100),
            "x3": np.random.randn(100),
            "cat1": np.random.choice(["A", "B", "C"], 100),
        }
    )


@pytest.fixture
def numeric_data():
    """Create numeric-only data for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "y": np.random.randn(50),
            "x1": np.random.randn(50) * 10 + 5,
            "x2": np.random.randn(50) * 2 - 1,
        }
    )


# =============================================================================
# Test Helper Functions
# =============================================================================


class TestExtractStepName:
    """Tests for _extract_step_name helper."""

    def test_basic_step_name(self):
        """Test extracting name from basic step."""
        step = StepNormalize()
        assert _extract_step_name(step) == "normalize"

    def test_compound_step_name(self):
        """Test extracting name from compound class names."""
        step = StepPCA()
        name = _extract_step_name(step)
        # PCA becomes p_c_a due to CamelCase conversion, which is acceptable
        assert "pca" in name.replace("_", "") or name == "p_c_a"

    def test_vif_step_name(self):
        """Test VIF step name extraction."""
        step = StepVif()
        name = _extract_step_name(step)
        assert "vif" in name.lower()

    def test_none_returns_skip(self):
        """Test that None returns 'skip'."""
        assert _extract_step_name(None) == "skip"


class TestGetOptionName:
    """Tests for _get_option_name helper."""

    def test_single_step(self):
        """Test name for single step option."""
        option = StepNormalize()
        name = _get_option_name(option)
        assert "normalize" in name.lower()

    def test_step_combo(self):
        """Test name for step combo (list of steps)."""
        option = [StepNormalize(), StepCenter()]
        name = _get_option_name(option)
        assert "normalize" in name.lower()
        assert "center" in name.lower()
        assert "_" in name  # Should be joined

    def test_none_option(self):
        """Test name for None option."""
        assert _get_option_name(None) == "none"


class TestMakeUniqueNames:
    """Tests for _make_unique_names helper."""

    def test_already_unique(self):
        """Test with already unique names."""
        names = ["a", "b", "c"]
        result = _make_unique_names(names)
        assert result == names

    def test_duplicates(self):
        """Test with duplicate names."""
        names = ["a", "a", "b", "a"]
        result = _make_unique_names(names)
        assert len(result) == len(set(result))
        assert result[0] == "a"
        assert result[1] == "a_1"
        assert result[2] == "b"
        assert result[3] == "a_2"


class TestValidateStepGroups:
    """Tests for _validate_step_groups helper."""

    def test_valid_structure(self):
        """Test with valid step_groups structure."""
        step_groups = [
            [StepNormalize()],
            [StepCenter(), StepScale()],
        ]
        # Should not raise
        _validate_step_groups(step_groups)

    def test_invalid_type(self):
        """Test with invalid top-level type."""
        with pytest.raises(TypeError, match="step_groups must be a list"):
            _validate_step_groups("not a list")

    def test_invalid_group_type(self):
        """Test with invalid group type."""
        with pytest.raises(TypeError, match="Group 0 must be a list"):
            _validate_step_groups([StepNormalize()])  # Should be [[...]]

    def test_empty_group(self):
        """Test with empty group."""
        with pytest.raises(ValueError, match="Group 0 is empty"):
            _validate_step_groups([[]])

    def test_none_in_group_is_valid(self):
        """Test that None in group is valid."""
        step_groups = [[StepNormalize(), None]]
        _validate_step_groups(step_groups)  # Should not raise


# =============================================================================
# Test Main Function - Basic Cases
# =============================================================================


class TestGenerateRecipeCombinationsBasic:
    """Basic tests for generate_recipe_combinations."""

    def test_empty_step_groups(self):
        """Test with empty step_groups returns single base recipe."""
        recipes = generate_recipe_combinations("y ~ .", [])
        assert len(recipes) == 1
        assert "base" in list(recipes.keys())[0]

    def test_single_step_single_group(self):
        """Test with single step in single group."""
        step_groups = [[StepNormalize()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 1

    def test_two_steps_single_group(self):
        """Test with two steps in single group (alternatives)."""
        step_groups = [[StepNormalize(), StepCenter()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2

    def test_single_step_two_groups(self):
        """Test with single step in two groups."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 1  # 1 * 1 = 1

    def test_cross_product_two_groups(self):
        """Test cross product with two groups."""
        step_groups = [
            [StepNormalize(), StepRange()],  # 2 options
            [StepCenter(), StepScale()],  # 2 options
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 4  # 2 * 2 = 4

    def test_cross_product_three_groups(self):
        """Test cross product with three groups."""
        step_groups = [
            [StepNormalize()],  # 1 option
            [StepCenter(), StepScale()],  # 2 options
            [StepLog()],  # 1 option
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2  # 1 * 2 * 1 = 2


# =============================================================================
# Test Main Function - Step Combos
# =============================================================================


class TestGenerateRecipeCombinationsStepCombos:
    """Tests for step combos (multiple steps applied together)."""

    def test_step_combo_in_group(self):
        """Test with step combo in a group."""
        step_groups = [
            [StepNormalize()],
            [[StepCenter(), StepScale()]],  # Combo: both applied together
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 1

        # The recipe should have 3 steps total
        recipe = list(recipes.values())[0]
        assert len(recipe.steps) == 3

    def test_combo_vs_single_alternatives(self):
        """Test combo as one alternative, single step as another."""
        step_groups = [
            [StepNormalize()],
            [[StepCenter(), StepScale()], StepRange()],  # Combo option  # Single option
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2

        # Check step counts
        recipe_list = list(recipes.values())
        step_counts = sorted([len(r.steps) for r in recipe_list])
        assert step_counts == [2, 3]  # One has 2 steps, one has 3

    def test_multiple_combos_in_group(self):
        """Test multiple combos in same group."""
        step_groups = [
            [[StepNormalize(), StepCenter()], [StepScale(), StepRange()]]  # Combo 1  # Combo 2
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2

        # Both should have 2 steps
        for recipe in recipes.values():
            assert len(recipe.steps) == 2


# =============================================================================
# Test Main Function - None Options
# =============================================================================


class TestGenerateRecipeCombinationsNoneOptions:
    """Tests for None options (skipping groups)."""

    def test_explicit_none_in_group(self):
        """Test with explicit None in group."""
        step_groups = [[StepNormalize()], [StepPCA(), None]]  # PCA or skip
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2

        # One recipe should have 1 step, one should have 2
        step_counts = sorted([len(r.steps) for r in recipes.values()])
        assert step_counts == [1, 2]

    def test_include_none_options_flag(self):
        """Test include_none_options flag adds None to all groups."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups, include_none_options=True)
        # Should be 2 * 2 = 4 (each group has original + None)
        assert len(recipes) == 4

    def test_all_none_produces_base_recipe(self):
        """Test that all None options produces recipe with just formula."""
        step_groups = [[None], [None]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 1
        recipe = list(recipes.values())[0]
        assert len(recipe.steps) == 0


# =============================================================================
# Test Main Function - Naming
# =============================================================================


class TestGenerateRecipeCombinationsNaming:
    """Tests for recipe naming."""

    def test_default_prefix(self):
        """Test default recipe prefix."""
        step_groups = [[StepNormalize()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert all(name.startswith("recipe_") for name in recipes.keys())

    def test_custom_prefix(self):
        """Test custom recipe prefix."""
        step_groups = [[StepNormalize()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups, recipe_prefix="preprocess")
        assert all(name.startswith("preprocess_") for name in recipes.keys())

    def test_group_names_in_recipe_names(self):
        """Test that group_names appear in recipe names."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        recipes = generate_recipe_combinations(
            "y ~ .", step_groups, group_names=["scaling", "centering"]
        )
        name = list(recipes.keys())[0]
        assert "scaling" in name or "centering" in name

    def test_unique_names_with_duplicates(self):
        """Test that duplicate steps get unique names."""
        step_groups = [[StepNormalize()], [StepNormalize()]]  # Same step type
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        names = list(recipes.keys())
        assert len(names) == len(set(names))  # All unique

    def test_group_names_length_mismatch_raises(self):
        """Test that mismatched group_names length raises error."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        with pytest.raises(ValueError, match="group_names length"):
            generate_recipe_combinations(
                "y ~ .", step_groups, group_names=["only_one"]  # Should be 2
            )


# =============================================================================
# Test Main Function - Recipe Validity
# =============================================================================


class TestGenerateRecipeCombinationsValidity:
    """Tests that generated recipes are valid and functional."""

    def test_recipes_have_correct_formula(self):
        """Test all recipes have the specified formula."""
        formula = "y ~ x1 + x2"
        step_groups = [[StepNormalize()], [StepCenter()]]
        recipes = generate_recipe_combinations(formula, step_groups)

        for recipe in recipes.values():
            assert recipe.formula == formula

    def test_recipes_are_recipe_instances(self):
        """Test all returned values are Recipe instances."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        for recipe in recipes.values():
            assert isinstance(recipe, Recipe)

    def test_recipes_can_prep(self, numeric_data):
        """Test generated recipes can be prepped."""
        step_groups = [[StepNormalize(columns=["x1", "x2"])], [StepCenter(columns=["x1"])]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        for name, recipe in recipes.items():
            prepped = recipe.prep(numeric_data)
            assert prepped is not None

    def test_recipes_can_bake(self, numeric_data):
        """Test generated recipes can be baked."""
        step_groups = [[StepNormalize(columns=["x1", "x2"])], [StepCenter(columns=["x1"])]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        for name, recipe in recipes.items():
            prepped = recipe.prep(numeric_data)
            baked = prepped.bake(numeric_data)
            assert len(baked) == len(numeric_data)


# =============================================================================
# Test Realistic Scenarios
# =============================================================================


class TestRealisticScenarios:
    """Tests simulating realistic use cases."""

    def test_user_example_three_groups(self):
        """Test the user's example: 3 groups with step combos."""
        step_groups = [
            [StepNormalize()],  # Group 1: Always normalize
            [StepVif(), StepPCA()],  # Group 2: VIF or PCA
            [[StepVif(), StepScale()], [StepScale()]],  # Group 3: VIF+Scale combo  # Or just Scale
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        # Should be 1 * 2 * 2 = 4 recipes
        assert len(recipes) == 4

    def test_feature_selection_comparison(self, sample_data):
        """Test comparing different feature selection approaches."""
        step_groups = [
            [StepDummy(columns=["cat1"])],  # Always dummy encode
            [StepVif(), StepPCA(num_comp=2)],  # Option 1: VIF  # Option 2: PCA
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 2

    def test_preprocessing_pipeline_variations(self):
        """Test variations in preprocessing pipeline."""
        step_groups = [
            [StepNormalize(), StepRange(), None],  # Scale or skip
            [StepCenter(), None],  # Center or skip
            [StepPCA(num_comp=2), None],  # Reduce or skip
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        # 3 * 2 * 2 = 12 recipes
        assert len(recipes) == 12


# =============================================================================
# Test generate_recipe_grid
# =============================================================================


class TestGenerateRecipeGrid:
    """Tests for generate_recipe_grid alternative interface."""

    def test_basic_grid(self):
        """Test basic grid generation."""
        step_options = {"scale": [StepNormalize(), StepRange()], "center": [StepCenter()]}
        recipes = generate_recipe_grid("y ~ .", step_options)
        assert len(recipes) == 2  # 2 * 1 = 2

    def test_grid_with_none(self):
        """Test grid with None options."""
        step_options = {"scale": [StepNormalize(), None], "reduce": [StepPCA(), None]}
        recipes = generate_recipe_grid("y ~ .", step_options)
        assert len(recipes) == 4  # 2 * 2 = 4

    def test_grid_names_in_recipe_names(self):
        """Test that grid keys appear in recipe names."""
        step_options = {"scaling": [StepNormalize()], "centering": [StepCenter()]}
        recipes = generate_recipe_grid("y ~ .", step_options)
        name = list(recipes.keys())[0]
        # Should contain group names
        assert "scaling" in name or "centering" in name


# =============================================================================
# Test count_recipe_combinations
# =============================================================================


class TestCountRecipeCombinations:
    """Tests for count_recipe_combinations utility."""

    def test_empty_groups(self):
        """Test count with empty groups."""
        assert count_recipe_combinations([]) == 1

    def test_single_option_groups(self):
        """Test count with single option per group."""
        step_groups = [[StepNormalize()], [StepCenter()]]
        assert count_recipe_combinations(step_groups) == 1

    def test_multiple_options(self):
        """Test count with multiple options."""
        step_groups = [
            [StepNormalize(), StepRange()],  # 2
            [StepCenter(), StepScale(), StepLog()],  # 3
            [StepPCA()],  # 1
        ]
        assert count_recipe_combinations(step_groups) == 6  # 2 * 3 * 1

    def test_large_grid(self):
        """Test count for large grid."""
        step_groups = [
            [None] * 3,  # 3 options
            [None] * 4,  # 4 options
            [None] * 5,  # 5 options
        ]
        assert count_recipe_combinations(step_groups) == 60  # 3 * 4 * 5

    def test_count_recipe_combinations_include_none(self):
        """R-N14: include_none_options must expand groups that do not already contain None."""
        step_groups = [
            [StepNormalize(), StepRange()],  # 2 -> 3 with none
            [StepCenter(), StepScale()],  # 2 -> 3 with none
        ]
        assert count_recipe_combinations(step_groups) == 4
        assert count_recipe_combinations(step_groups, include_none_options=True) == 9
        already = [[StepNormalize(), None], [StepCenter()]]
        assert count_recipe_combinations(already, include_none_options=True) == 4


# =============================================================================
# Test Integration with WorkflowSet
# =============================================================================


class TestWorkflowSetIntegration:
    """Tests for integration with WorkflowSet."""

    def test_recipes_work_with_workflowset(self):
        """Test generated recipes integrate with WorkflowSet.from_cross."""
        from py_workflowsets import WorkflowSet
        from py_parsnip.models.linear_reg import linear_reg

        step_groups = [[StepNormalize()], [StepCenter(), StepScale()]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        wf_set = WorkflowSet.from_cross(recipes=recipes, models=[linear_reg()])

        # Should have 2 workflows (2 recipes * 1 model)
        assert len(wf_set.workflows) == 2

    def test_recipes_work_with_multiple_models(self):
        """Test recipes with multiple models in WorkflowSet."""
        from py_workflowsets import WorkflowSet
        from py_parsnip.models.linear_reg import linear_reg
        from py_parsnip.models.decision_tree import decision_tree

        step_groups = [
            [StepNormalize(), StepRange()],  # 2 recipes
        ]
        recipes = generate_recipe_combinations("y ~ .", step_groups)

        wf_set = WorkflowSet.from_cross(recipes=recipes, models=[linear_reg(), decision_tree()])

        # Should have 4 workflows (2 recipes * 2 models)
        assert len(wf_set.workflows) == 4


# =============================================================================
# Test Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_single_none_group(self):
        """Test with group containing only None."""
        step_groups = [[None]]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 1
        assert len(list(recipes.values())[0].steps) == 0

    def test_empty_combo_list(self):
        """Test with empty list as combo (edge case)."""
        step_groups = [[StepNormalize()], [[]]]  # Empty combo
        recipes = generate_recipe_combinations("y ~ .", step_groups, validate=False)
        assert len(recipes) == 1

    def test_very_long_step_groups(self):
        """Test performance with many groups."""
        # 5 groups with 2 options each = 32 recipes
        step_groups = [[StepNormalize(), StepRange()] for _ in range(5)]
        recipes = generate_recipe_combinations("y ~ .", step_groups)
        assert len(recipes) == 32

    def test_formula_preserved(self):
        """Test that complex formulas are preserved."""
        formula = "y ~ x1 + x2 + I(x1*x2) + I(x1**2)"
        step_groups = [[StepNormalize()]]
        recipes = generate_recipe_combinations(formula, step_groups)
        recipe = list(recipes.values())[0]
        assert recipe.formula == formula
