"""
Tests for enhanced WorkflowSet.from_cross() with formulas and recipes parameters.

Tests cover:
- Combined formulas + recipes usage
- Backward compatibility with preproc parameter
- Error handling for invalid parameter combinations
- Workflow ID generation for mixed preprocessors
"""

import pytest
import pandas as pd
from py_workflowsets import WorkflowSet
from py_parsnip import linear_reg, rand_forest
from py_recipes import recipe, all_numeric_predictors

# ============================================================================
# Combined Formulas + Recipes Tests (4 tests)
# ============================================================================


def test_formulas_and_recipes_combined():
    """Test that formulas and recipes are combined in cross-product."""
    # Create formulas
    formulas = ["y ~ x1", "y ~ x1 + x2"]

    # Create recipes
    rec1 = recipe().step_normalize(all_numeric_predictors())
    rec2 = recipe().step_pca(all_numeric_predictors(), num_comp=2)

    # Create models
    models = [linear_reg()]

    # Create WorkflowSet
    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1, rec2], models=models)

    # Should have (2 formulas + 2 recipes) × 1 model = 4 workflows
    assert len(wf_set) == 4

    # Check workflow IDs (no model index suffix - format is prep_id_model_name)
    assert "formula_1_linear_reg" in wf_set.workflows
    assert "formula_2_linear_reg" in wf_set.workflows
    assert "recipe_1_linear_reg" in wf_set.workflows
    assert "recipe_2_linear_reg" in wf_set.workflows


def test_formulas_and_recipes_multiple_models():
    """Test combined formulas + recipes with multiple models."""
    formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]
    rec1 = recipe().step_normalize(all_numeric_predictors())
    models = [linear_reg(), rand_forest().set_mode("regression")]

    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1], models=models)

    # (3 formulas + 1 recipe) × 2 models = 8 workflows
    assert len(wf_set) == 8

    # Check some specific IDs (no model index suffix)
    assert "formula_1_linear_reg" in wf_set.workflows
    assert "formula_1_rand_forest" in wf_set.workflows
    assert "recipe_1_linear_reg" in wf_set.workflows
    assert "recipe_1_rand_forest" in wf_set.workflows


def test_formulas_only():
    """Test using only formulas parameter (no recipes)."""
    formulas = ["y ~ x1", "y ~ x1 + x2"]
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)

    # 2 formulas × 1 model = 2 workflows
    assert len(wf_set) == 2

    assert "formula_1_linear_reg" in wf_set.workflows
    assert "formula_2_linear_reg" in wf_set.workflows

    # Check info DataFrame
    assert all(wf_set.info["preprocessor"] == "formula")


def test_recipes_only():
    """Test using only recipes parameter (no formulas)."""
    rec1 = recipe().step_normalize(all_numeric_predictors())
    rec2 = recipe().step_pca(all_numeric_predictors(), num_comp=3)
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(recipes=[rec1, rec2], models=models)

    # 2 recipes × 1 model = 2 workflows
    assert len(wf_set) == 2

    assert "recipe_1_linear_reg" in wf_set.workflows
    assert "recipe_2_linear_reg" in wf_set.workflows

    # Check info DataFrame
    assert all(wf_set.info["preprocessor"] == "recipe")


# ============================================================================
# Backward Compatibility Tests (3 tests)
# ============================================================================


def test_backward_compatible_preproc_list():
    """Test backward compatibility with preproc parameter (list format)."""
    formulas = ["y ~ x1", "y ~ x1 + x2"]
    models = [linear_reg()]

    # Old API using preproc
    wf_set = WorkflowSet.from_cross(preproc=formulas, models=models)

    assert len(wf_set) == 2
    assert "prep_1_linear_reg" in wf_set.workflows
    assert "prep_2_linear_reg" in wf_set.workflows


def test_backward_compatible_preproc_dict():
    """Test backward compatibility with preproc parameter (dict format)."""
    rec1 = recipe().step_normalize(all_numeric_predictors())
    rec2 = recipe().step_pca(all_numeric_predictors(), num_comp=2)

    preproc_dict = {"rec_norm": rec1, "rec_pca": rec2}
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(preproc=preproc_dict, models=models)

    assert len(wf_set) == 2
    assert "rec_norm_linear_reg" in wf_set.workflows
    assert "rec_pca_linear_reg" in wf_set.workflows


def test_backward_compatible_preproc_tuples():
    """Test backward compatibility with preproc parameter (list of tuples)."""
    rec1 = recipe().step_normalize(all_numeric_predictors())
    rec2 = recipe().step_pca(all_numeric_predictors(), num_comp=2)

    preproc_tuples = [("normalize", rec1), ("pca", rec2)]
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(preproc=preproc_tuples, models=models)

    assert len(wf_set) == 2
    assert "normalize_linear_reg" in wf_set.workflows
    assert "pca_linear_reg" in wf_set.workflows


# ============================================================================
# Error Handling Tests (3 tests)
# ============================================================================


def test_error_preproc_with_formulas():
    """Test error when using preproc with formulas parameter."""
    with pytest.raises(ValueError, match="Cannot use 'preproc' parameter with 'formulas'"):
        WorkflowSet.from_cross(preproc=["y ~ x1"], formulas=["y ~ x1 + x2"], models=[linear_reg()])


def test_error_preproc_with_recipes():
    """Test error when using preproc with recipes parameter."""
    rec1 = recipe().step_normalize(all_numeric_predictors())

    with pytest.raises(ValueError, match="Cannot use 'preproc' parameter with.*recipes"):
        WorkflowSet.from_cross(preproc=["y ~ x1"], recipes=[rec1], models=[linear_reg()])


def test_error_no_preprocessors():
    """Test error when no preprocessors provided."""
    with pytest.raises(ValueError, match="Must specify either 'preproc'"):
        WorkflowSet.from_cross(models=[linear_reg()])


def test_error_models_required():
    """Test error when models parameter is None."""
    with pytest.raises(ValueError, match="'models' parameter is required"):
        WorkflowSet.from_cross(formulas=["y ~ x1"], models=None)


def test_error_wflow_id_collision_recipes_dict_key_matches_formula_name():
    """A user-supplied recipes dict key colliding with the auto-generated
    'formula_N' name must raise instead of silently dropping the formula_1
    workflow while info.py keeps a stale duplicate row (see workflowsets bug:
    from_cross() silently drops a workflow on wflow_id collision)."""
    rec = recipe().step_normalize(all_numeric_predictors())

    with pytest.raises(ValueError, match="Duplicate wflow_id 'formula_1_linear_reg'"):
        WorkflowSet.from_cross(
            formulas=["y ~ x1"],
            recipes={"formula_1": rec},
            models=[linear_reg()],
        )


def test_error_wflow_id_collision_deprecated_ids_duplicate():
    """Duplicate entries in the deprecated 'ids=' list must raise instead of
    silently overwriting the earlier workflow while info.py keeps both rows."""
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="Duplicate wflow_id 'dup_linear_reg'"):
            WorkflowSet.from_cross(
                preproc=["y ~ x1", "y ~ x2"],
                models=[linear_reg()],
                ids=["dup", "dup"],
            )


# ============================================================================
# Info DataFrame Tests (2 tests)
# ============================================================================


def test_info_dataframe_structure_mixed():
    """Test that info DataFrame has correct structure with mixed preprocessors."""
    formulas = ["y ~ x1", "y ~ x2"]
    rec1 = recipe().step_normalize(all_numeric_predictors())
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1], models=models)

    # Check info DataFrame columns
    assert "wflow_id" in wf_set.info.columns
    assert "info" in wf_set.info.columns
    assert "option" in wf_set.info.columns
    assert "preprocessor" in wf_set.info.columns
    assert "model" in wf_set.info.columns

    # Check preprocessor types
    assert sum(wf_set.info["preprocessor"] == "formula") == 2
    assert sum(wf_set.info["preprocessor"] == "recipe") == 1


def test_info_dataframe_option_column():
    """Test that option column contains correct preprocessor IDs."""
    formulas = ["y ~ x1", "y ~ x2"]
    rec1 = recipe().step_normalize(all_numeric_predictors())
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1], models=models)

    # Check option values
    options = wf_set.info["option"].tolist()
    assert "formula_1" in options
    assert "formula_2" in options
    assert "recipe_1" in options


# ============================================================================
# Workflow Content Tests (2 tests)
# ============================================================================


def test_workflow_has_correct_preprocessor_formula():
    """Test that workflows created with formulas have correct preprocessor."""
    formulas = ["y ~ x1"]
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(formulas=formulas, models=models)

    wf = wf_set["formula_1_linear_reg"]

    # Check that workflow has formula preprocessor
    assert wf.preprocessor is not None
    assert isinstance(wf.preprocessor, str)
    assert wf.preprocessor == "y ~ x1"


def test_workflow_has_correct_preprocessor_recipe():
    """Test that workflows created with recipes have correct preprocessor."""
    rec1 = recipe().step_normalize(all_numeric_predictors())
    models = [linear_reg()]

    wf_set = WorkflowSet.from_cross(recipes=[rec1], models=models)

    wf = wf_set["recipe_1_linear_reg"]

    # Check that workflow has recipe preprocessor
    assert wf.preprocessor is not None
    # Recipe is the actual recipe object
    from py_recipes import Recipe

    assert hasattr(wf.preprocessor, "steps")  # Recipe has steps attribute


# ============================================================================
# Integration with generate_formula_combinations (2 tests)
# ============================================================================


def test_integration_with_formula_generator():
    """Test integration with generate_formula_combinations function."""
    from py_workflowsets import generate_formula_combinations

    # Generate formulas using the formula generator
    formulas = generate_formula_combinations(
        outcome="sales", predictors=["price", "promotion", "temperature"], max_predictors=2
    )

    # Create recipe
    rec1 = recipe().step_normalize(all_numeric_predictors())

    # Create models
    models = [linear_reg(), rand_forest().set_mode("regression")]

    # Create WorkflowSet combining generated formulas and recipe
    wf_set = WorkflowSet.from_cross(
        formulas=formulas,  # 6 formulas from generator (C(3,1) + C(3,2))
        recipes=[rec1],  # 1 recipe
        models=models,  # 2 models
    )

    # (6 formulas + 1 recipe) × 2 models = 14 workflows
    assert len(wf_set) == 14


def test_integration_with_positional_formulas():
    """Test integration with positional formula generation."""
    from py_workflowsets import generate_formula_combinations

    # Generate formulas using positional mode
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["lag_1", "lag_2"], 2: ["lag_7", "lag_14"]},
        max_positions=2,
        include_interactions=True,
    )

    # Create recipes
    rec1 = recipe().step_normalize(all_numeric_predictors())
    rec2 = recipe().step_pca(all_numeric_predictors(), num_comp=2)

    # Create models
    models = [linear_reg()]

    # Create WorkflowSet
    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1, rec2], models=models)

    # Formulas: pos1 (2) + pos1+2 base (4) + pos1+2 interactions (4) = 10
    # (10 formulas + 2 recipes) × 1 model = 12 workflows
    assert len(wf_set) == 12


# ============================================================================
# Large-Scale Test (1 test)
# ============================================================================


def test_large_workflow_set():
    """Test creating a large WorkflowSet with many formulas and recipes."""
    from py_workflowsets import generate_formula_combinations

    # Generate many formulas
    formulas = generate_formula_combinations(
        outcome="target", predictors=["x1", "x2", "x3", "x4"], max_predictors=3
    )

    # Create multiple recipes
    recipes_list = [
        recipe().step_normalize(all_numeric_predictors()),
        recipe().step_pca(all_numeric_predictors(), num_comp=2),
        recipe()
        .step_normalize(all_numeric_predictors())
        .step_pca(all_numeric_predictors(), num_comp=3),
    ]

    # Multiple models
    models = [linear_reg(), rand_forest().set_mode("regression")]

    # Create WorkflowSet
    wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=recipes_list, models=models)

    # C(4,1) + C(4,2) + C(4,3) = 4 + 6 + 4 = 14 formulas
    # (14 formulas + 3 recipes) × 2 models = 34 workflows
    assert len(wf_set) == 34

    # Check that all workflows have correct structure
    for wf_id, wf in wf_set.workflows.items():
        assert wf.spec is not None
        assert wf.preprocessor is not None
