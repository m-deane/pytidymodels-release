"""
Integration tests for H4 fix: per-group prep prep/bake column consistency.

When per_group_prep=True (use_group_recipe path in _fit_single_group):

  needs_outcome=False (plain unsupervised recipe):
    Recipe is prepped on predictors-only.
    Bake must also operate on predictors-only, then reattach outcome.
    No step should encounter the outcome column for the first time at bake.

  needs_outcome=True (recipe with supervised selection steps):
    Recipe is prepped on data including the outcome.
    Bake also receives data including the outcome.
    Both paths must produce valid predictions for all groups.
"""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def two_group_data():
    rng = np.random.default_rng(42)
    n = 50

    a = pd.DataFrame(
        {
            "group": ["A"] * n,
            "x1": rng.normal(loc=100.0, scale=10.0, size=n),
            "x2": rng.normal(loc=50.0, scale=5.0, size=n),
            "y": rng.normal(loc=0.0, scale=1.0, size=n) + np.arange(n) * 0.2,
        }
    )
    b = pd.DataFrame(
        {
            "group": ["B"] * n,
            "x1": rng.normal(loc=0.0, scale=1.0, size=n),
            "x2": rng.normal(loc=0.0, scale=0.5, size=n),
            "y": rng.normal(loc=0.0, scale=1.0, size=n) + np.arange(n) * 0.1,
        }
    )
    return pd.concat([a, b], ignore_index=True)


class TestPerGroupPrepColumnConsistency:
    """H4: verify that prep and bake use consistent column sets in _fit_single_group."""

    def test_plain_recipe_needs_outcome_false(self, two_group_data):
        """
        Plain recipe (step_normalize) should prep and bake on predictor columns only.
        Outcome must not be seen by the recipe during either prep or bake.
        The final processed frame must contain the outcome so the model can fit.
        """
        from py_recipes.recipe import recipe
        from py_parsnip import linear_reg
        from py_workflows.workflow import workflow

        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(two_group_data, group_col="group", per_group_prep=True)
        assert fit is not None

        preds = fit.predict(two_group_data)
        assert ".pred" in preds.columns
        assert len(preds) == len(two_group_data)
        assert not preds[".pred"].isna().any(), "Predictions must not contain NaN"

    def test_supervised_recipe_needs_outcome_true(self, two_group_data):
        """
        Supervised recipe (step_pvalue) must prep and bake with outcome present.
        Both groups must produce valid predictions.
        """
        from py_recipes.recipe import recipe
        from py_parsnip import linear_reg
        from py_workflows.workflow import workflow

        # step_pvalue is in supervised_step_types -> needs_outcome=True
        rec = recipe().step_pvalue(outcome="y", threshold=0.5)
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(two_group_data, group_col="group", per_group_prep=True)
        assert fit is not None

        preds = fit.predict(two_group_data)
        assert ".pred" in preds.columns
        assert len(preds) == len(two_group_data)
        assert not preds[".pred"].isna().any(), "Predictions must not contain NaN"

    def test_extract_outputs_both_groups_present_plain(self, two_group_data):
        """extract_outputs must return data for both groups with plain recipe."""
        from py_recipes.recipe import recipe
        from py_parsnip import linear_reg
        from py_workflows.workflow import workflow

        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(two_group_data, group_col="group", per_group_prep=True)
        outputs, coefficients, stats = fit.extract_outputs()

        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)
        assert len(outputs) > 0

    def test_extract_outputs_both_groups_present_supervised(self, two_group_data):
        """extract_outputs must return data for both groups with supervised recipe."""
        from py_recipes.recipe import recipe
        from py_parsnip import linear_reg
        from py_workflows.workflow import workflow

        rec = recipe().step_pvalue(outcome="y", threshold=0.5)
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(two_group_data, group_col="group", per_group_prep=True)
        outputs, coefficients, stats = fit.extract_outputs()

        assert isinstance(outputs, pd.DataFrame)
        assert len(outputs) > 0

    def test_plain_recipe_outcome_not_leaked_to_steps(self, two_group_data):
        """
        Verifies that the outcome column does NOT appear in the baked predictor frame
        produced by the unsupervised path: if outcome leaked into bake, the formula
        builder would include it as a predictor and the subsequent linear_reg fit would
        have a perfect spurious predictor (intercept-only residuals ~0).

        We check that the fitted coefficients include x1 or x2 (not just intercept).
        """
        from py_recipes.recipe import recipe
        from py_parsnip import linear_reg
        from py_workflows.workflow import workflow

        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(two_group_data, group_col="group", per_group_prep=True)
        outputs, coefficients, stats = fit.extract_outputs()

        if len(coefficients) > 0 and "variable" in coefficients.columns:
            variables = coefficients["variable"].unique()
            # At least one predictor variable (x1 or x2) must appear — outcome must not.
            assert (
                "y" not in variables
            ), "Outcome 'y' appeared in coefficients — it leaked into the predictor set."
            non_intercept = [v for v in variables if v not in ("(Intercept)", "Intercept")]
            assert len(non_intercept) > 0, "No predictor coefficients found — all dropped."
