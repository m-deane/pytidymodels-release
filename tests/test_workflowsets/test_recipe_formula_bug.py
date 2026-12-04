"""
Test to reproduce and fix the recipe formula bug where all workflows
produce the same results despite having different formulas.

Issue: When using generate_recipe_grid with generate_formula_combinations,
all models end up with identical results, coefficients, and stats -
suggesting they're all using the same formula instead of different formulas.

Root cause: WorkflowSet.from_cross() iterated over dict keys (strings) instead
of dict values (Recipe objects) when a dict was passed to the recipes parameter.
"""

import pytest
import pandas as pd
import numpy as np

from py_workflowsets import WorkflowSet, generate_formula_combinations, generate_recipe_grid
from py_recipes import Recipe
from py_parsnip import linear_reg


@pytest.fixture
def sample_data():
    """Create sample data with clear predictor-outcome relationships."""
    np.random.seed(42)
    n = 100
    data = pd.DataFrame(
        {
            "target": np.random.randn(n),
            "x1": np.random.randn(n) * 10,
            "x2": np.random.randn(n) * 5,
            "x3": np.random.randn(n) * 2,
        }
    )
    # Create clear relationships
    data["target"] = 2 * data["x1"] + 0.5 * data["x2"] - 1 * data["x3"] + np.random.randn(n) * 0.1
    return data


class TestRecipesDictBugFix:
    """Tests for the dict recipes parameter bug fix."""

    def test_recipes_dict_works_with_from_cross(self):
        """Test that passing a dict to recipes= parameter works correctly."""
        # Create recipes as a dict (what generate_recipe_grid returns)
        rec1 = Recipe(formula="target ~ x1")
        rec2 = Recipe(formula="target ~ x1 + x2")

        recipes_dict = {"rec_simple": rec1, "rec_full": rec2}

        # This should now work correctly
        wf_set = WorkflowSet.from_cross(recipes=recipes_dict, models=[linear_reg()])

        # Should have 2 workflows
        assert len(wf_set) == 2

        # Should use dict keys as workflow ID prefixes
        assert "rec_simple_linear_reg" in wf_set.workflows
        assert "rec_full_linear_reg" in wf_set.workflows

        # Verify workflows have correct recipe preprocessors
        wf_simple = wf_set["rec_simple_linear_reg"]
        wf_full = wf_set["rec_full_linear_reg"]

        # Both should have Recipe objects as preprocessors
        assert isinstance(wf_simple.preprocessor, Recipe)
        assert isinstance(wf_full.preprocessor, Recipe)

        # The recipes should have the correct formulas
        assert wf_simple.preprocessor.formula == "target ~ x1"
        assert wf_full.preprocessor.formula == "target ~ x1 + x2"

    def test_recipes_list_still_works(self):
        """Test that passing a list to recipes= parameter still works."""
        rec1 = Recipe(formula="target ~ x1")
        rec2 = Recipe(formula="target ~ x1 + x2")

        recipes_list = [rec1, rec2]

        wf_set = WorkflowSet.from_cross(recipes=recipes_list, models=[linear_reg()])

        # Should have 2 workflows with auto-generated names
        assert len(wf_set) == 2
        assert "recipe_1_linear_reg" in wf_set.workflows
        assert "recipe_2_linear_reg" in wf_set.workflows

    def test_generate_recipe_grid_with_from_cross(self):
        """Test generate_recipe_grid integration with from_cross."""
        # Generate multiple formulas
        formula_grid = generate_formula_combinations(
            outcome="target", predictors=["x1", "x2", "x3"], min_predictors=1, max_predictors=2
        )

        # Generate recipes with those formulas (returns dict)
        recipes = generate_recipe_grid(
            formula=formula_grid,
            step_options={},  # No steps, just formula differences
            recipe_prefix="test",
        )

        # Verify recipes is a dict
        assert isinstance(recipes, dict)
        assert len(recipes) == len(formula_grid)

        # Create WorkflowSet with dict recipes
        wf_set = WorkflowSet.from_cross(recipes=recipes, models=[linear_reg()])

        # Should have correct number of workflows
        assert len(wf_set) == len(formula_grid)

        # Each workflow should have a Recipe with a unique formula
        formulas_used = []
        for wf in wf_set.workflows.values():
            assert isinstance(wf.preprocessor, Recipe)
            assert wf.preprocessor.formula is not None
            formulas_used.append(wf.preprocessor.formula)

        # All formulas should be unique
        assert len(set(formulas_used)) == len(formulas_used)
        # All formulas should be from our formula_grid
        for formula in formulas_used:
            assert formula in formula_grid

    def test_different_formulas_produce_different_coefficients(self, sample_data):
        """Test that different formulas actually produce different model fits."""
        # Create recipes with different formulas
        recipes_dict = {
            "x1_only": Recipe(formula="target ~ x1"),
            "x2_only": Recipe(formula="target ~ x2"),
            "both": Recipe(formula="target ~ x1 + x2"),
        }

        wf_set = WorkflowSet.from_cross(recipes=recipes_dict, models=[linear_reg()])

        # Fit all workflows
        results = {}
        for wf_name, wf in wf_set.workflows.items():
            fit = wf.fit(sample_data)
            outputs, coefs, stats = fit.extract_outputs()
            coef_col = "variable" if "variable" in coefs.columns else "term"
            val_col = "coefficient" if "coefficient" in coefs.columns else "estimate"
            coef_dict = dict(zip(coefs[coef_col], coefs[val_col]))
            results[wf_name] = {
                "formula": fit.formula,
                "coefs": coef_dict,
                "coef_keys": set(coefs[coef_col].tolist()),
            }

        # Verify different formulas produced different coefficient sets
        x1_only_keys = results["x1_only_linear_reg"]["coef_keys"]
        x2_only_keys = results["x2_only_linear_reg"]["coef_keys"]
        both_keys = results["both_linear_reg"]["coef_keys"]

        # Each should have different predictor sets
        assert "x1" in x1_only_keys and "x2" not in x1_only_keys
        assert "x2" in x2_only_keys and "x1" not in x2_only_keys
        assert "x1" in both_keys and "x2" in both_keys

        # The actual formulas should match what was specified
        assert results["x1_only_linear_reg"]["formula"] == "target ~ x1"
        assert results["x2_only_linear_reg"]["formula"] == "target ~ x2"
        assert results["both_linear_reg"]["formula"] == "target ~ x1 + x2"


class TestGenerateRecipeGridFormulas:
    """Tests for generate_recipe_grid with multiple formulas."""

    def test_generate_recipe_grid_preserves_formulas(self):
        """Test that generate_recipe_grid correctly preserves different formulas."""
        # Generate 3 different formulas
        formula_grid = ["target ~ x1", "target ~ x1 + x2", "target ~ x1 + x2 + x3"]

        recipes = generate_recipe_grid(formula=formula_grid, step_options={}, recipe_prefix="test")

        # Should have 3 recipes
        assert len(recipes) == 3

        # Each should have a different formula
        formulas_in_recipes = [r.formula for r in recipes.values()]
        assert len(set(formulas_in_recipes)) == 3

        # All original formulas should be present
        for formula in formula_grid:
            assert formula in formulas_in_recipes

    def test_generate_recipe_grid_with_steps_preserves_formulas(self):
        """Test that formulas are preserved even when steps are added."""
        from py_recipes.steps import StepNormalize

        formula_grid = ["target ~ x1", "target ~ x1 + x2"]

        step_options = {"norm": [StepNormalize(columns=["x1"])]}

        recipes = generate_recipe_grid(
            formula=formula_grid, step_options=step_options, recipe_prefix="test"
        )

        # Should have 2 recipes
        assert len(recipes) == 2

        # Each should have the step
        for recipe in recipes.values():
            assert len(recipe.steps) == 1

        # And different formulas
        formulas = [r.formula for r in recipes.values()]
        assert len(set(formulas)) == 2


class TestInfoDataFrameWithDictRecipes:
    """Tests for info DataFrame when dict recipes are used."""

    def test_info_dataframe_has_correct_option_names(self):
        """Test that info DataFrame uses dict keys as option names."""
        recipes_dict = {
            "my_recipe_1": Recipe(formula="y ~ x1"),
            "my_recipe_2": Recipe(formula="y ~ x2"),
        }

        wf_set = WorkflowSet.from_cross(recipes=recipes_dict, models=[linear_reg()])

        # Check info DataFrame
        options = wf_set.info["option"].tolist()
        assert "my_recipe_1" in options
        assert "my_recipe_2" in options

    def test_info_dataframe_lists_recipe_preprocessor(self):
        """Test that info DataFrame correctly identifies recipe preprocessors."""
        recipes_dict = {
            "rec1": Recipe(formula="y ~ x1"),
        }

        wf_set = WorkflowSet.from_cross(recipes=recipes_dict, models=[linear_reg()])

        # All should be recipes
        assert all(wf_set.info["preprocessor"] == "recipe")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
