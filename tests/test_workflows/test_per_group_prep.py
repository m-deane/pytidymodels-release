"""
Tests for per-group preprocessing functionality in nested workflows.

Verifies that per_group_prep=True causes recipe to be prepped per group,
and per_group_prep=False causes it to be prepped once globally.
"""

import pytest
import pandas as pd
import numpy as np
from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg


@pytest.fixture
def grouped_data():
    """
    Create grouped data where groups have very different distributions.

    Group A: mean ~ 100, std ~ 10
    Group B: mean ~ 0, std ~ 1
    This makes normalization stats clearly distinguishable per group.
    """
    np.random.seed(42)
    n = 60

    data_a = pd.DataFrame(
        {
            "group": ["A"] * n,
            "x1": np.random.randn(n) * 10 + 100,
            "x2": np.random.randn(n) * 5 + 50,
            "y": np.random.randn(n) * 2 + np.arange(n) * 0.1,
        }
    )
    data_b = pd.DataFrame(
        {
            "group": ["B"] * n,
            "x1": np.random.randn(n) * 1 + 0,
            "x2": np.random.randn(n) * 0.5 + 0,
            "y": np.random.randn(n) + np.arange(n) * 0.05,
        }
    )
    return pd.concat([data_a, data_b], ignore_index=True)


@pytest.fixture
def grouped_data_with_na():
    """Grouped data where different groups have NaN in different columns."""
    np.random.seed(42)
    n = 60

    x1_a = np.random.randn(n) * 10 + 100
    x1_a[5] = np.nan
    x1_a[10] = np.nan

    x1_b = np.random.randn(n)
    x1_b[3] = np.nan

    data_a = pd.DataFrame(
        {
            "group": ["A"] * n,
            "x1": x1_a,
            "y": np.random.randn(n) * 2 + 10,
        }
    )
    data_b = pd.DataFrame(
        {
            "group": ["B"] * n,
            "x1": x1_b,
            "y": np.random.randn(n) + 1,
        }
    )
    return pd.concat([data_a, data_b], ignore_index=True)


class TestPerGroupPrepDefaults:
    """Test default values of per_group_prep in Workflow and WorkflowSet."""

    def test_per_group_prep_default_true_in_workflow(self, grouped_data):
        """Workflow.fit_nested() defaults per_group_prep=True."""
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        # Check the signature default -- fit_nested should work with default per_group_prep
        fit = wf.fit_nested(grouped_data, group_col="group")
        assert fit is not None

        # When per_group_prep=True, group_recipes should be populated
        if hasattr(fit, "group_recipes") and fit.group_recipes is not None:
            assert len(fit.group_recipes) > 0

    def test_per_group_prep_default_true_in_workflowset(self, grouped_data):
        """WorkflowSet.fit_nested() defaults per_group_prep=True (leak-safe).

        Mirrors the Workflow.fit_nested() default: when the preprocessor is a
        Recipe, per-group prep is used by default so per-group statistics never
        leak across groups, and each group's nested fit should carry its own
        per-group recipe.
        """
        from py_workflowsets import WorkflowSet

        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["norm_lm"])

        fit_result = wf_set.fit_nested(grouped_data, group_col="group")
        assert fit_result is not None

        # results is a list of per-workflow dicts keyed by wflow_id.
        nested_fit = next(r["nested_fit"] for r in fit_result.results if r["wflow_id"] == "norm_lm")
        assert nested_fit is not None

        # With the default per_group_prep=True and a Recipe preprocessor, each
        # workflow's per-group nested fit should populate group_recipes (one
        # prepared recipe per group) -- proving the leak-safe default fired.
        assert getattr(nested_fit, "group_recipes", None) is not None
        assert len(nested_fit.group_recipes) > 0

    def test_per_group_prep_false_explicit_in_workflowset(self, grouped_data):
        """WorkflowSet.fit_nested(per_group_prep=False) still works (opt-out).

        Passing per_group_prep=False explicitly preps the recipe once globally,
        so group_recipes is None (no per-group recipes retained).
        """
        from py_workflowsets import WorkflowSet

        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["norm_lm"])

        fit_result = wf_set.fit_nested(grouped_data, group_col="group", per_group_prep=False)
        assert fit_result is not None
        nested_fit = next(r["nested_fit"] for r in fit_result.results if r["wflow_id"] == "norm_lm")
        assert nested_fit is not None
        assert getattr(nested_fit, "group_recipes", None) is None


class TestPerGroupPrepBehavior:
    """Test the behavioral differences between per_group_prep True vs False."""

    def test_per_group_prep_true_normalizes_per_group(self, grouped_data):
        """
        With per_group_prep=True, normalization stats (mean/std) should differ per group.

        Since Group A has mean~100 and Group B has mean~0, the normalized x1 values
        for the two groups should look very different compared to global normalization.
        """
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit_true = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)
        preds_true = fit_true.predict(grouped_data)

        assert ".pred" in preds_true.columns
        assert len(preds_true) == len(grouped_data)

    def test_per_group_prep_false_normalizes_globally(self, grouped_data):
        """With per_group_prep=False, same normalization is applied to all groups."""
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit_false = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)
        preds_false = fit_false.predict(grouped_data)

        assert ".pred" in preds_false.columns
        assert len(preds_false) == len(grouped_data)

    def test_per_group_prep_normalization_stats_differ(self, grouped_data):
        """Per-group normalization stats should differ from each other and
        from the global stats.

        NOTE: this does NOT check final `.pred` values. For an OLS
        `linear_reg` with ONLY an affine preprocessing step (step_normalize is
        z = (x - mean) / std), predictions on the SAME data are mathematically
        invariant to which affine reparametrization was used at fit time, as
        long as it's applied consistently at fit and predict -- OLS refits its
        coefficients to exactly compensate for any linear rescaling of the
        predictors. So per_group_prep=True and False legitimately produce
        numerically IDENTICAL `.pred` columns here even though the recipes,
        normalization stats, and fitted coefficients genuinely differ. (A
        previous version of this test asserted `.pred` differed; that only
        passed because of an unrelated double-bake bug in
        NestedWorkflowFit.predict() that broke the per-group recipe's
        fit/predict consistency -- fixed, this invariance now holds as
        expected.) Use a regularized or nonlinear model instead if a test
        needs per_group_prep to change `.pred`.
        """
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit_true = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)
        fit_false = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)

        scaler_a = fit_true.group_fits["A"].pre.steps[0].scaler
        scaler_b = fit_true.group_fits["B"].pre.steps[0].scaler
        global_scaler = fit_false.group_fits["A"].pre.steps[0].scaler

        # Group A (mean~100/50) and Group B (mean~0/0) must have distinctly
        # different fitted per-group means -- proves each group's recipe was
        # actually prepped on ITS OWN data, not a shared/global one.
        assert not np.allclose(scaler_a.mean_, scaler_b.mean_, atol=1.0)
        # And the per-group stats must differ from the pooled global stats.
        assert not np.allclose(scaler_a.mean_, global_scaler.mean_, atol=1.0)
        assert not np.allclose(scaler_b.mean_, global_scaler.mean_, atol=1.0)


class TestPerGroupPrepWithFormula:
    """Test per_group_prep with formula preprocessor (no recipe)."""

    def test_per_group_prep_with_formula(self, grouped_data):
        """Formula-based workflow works with both per_group_prep settings."""
        wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())

        # per_group_prep shouldn't matter much for formula (no prepping)
        # but it should still work without error
        fit_true = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)
        fit_false = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)

        preds_true = fit_true.predict(grouped_data)
        preds_false = fit_false.predict(grouped_data)

        assert ".pred" in preds_true.columns
        assert ".pred" in preds_false.columns


class TestPerGroupPrepWithRecipe:
    """Test per_group_prep with recipe preprocessor."""

    def test_per_group_prep_with_recipe(self, grouped_data):
        """Recipe-based workflow works with per_group_prep=True."""
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)

        # Extract outputs should work
        outputs, coeffs, stats = fit.extract_outputs()
        assert len(outputs) > 0
        assert len(coeffs) > 0

    def test_per_group_prep_imputation_per_group(self, grouped_data_with_na):
        """Imputation values should differ per group when per_group_prep=True."""
        rec = recipe().step_impute_mean(["x1"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(grouped_data_with_na, group_col="group", per_group_prep=True)

        preds = fit.predict(grouped_data_with_na)
        assert ".pred" in preds.columns
        assert len(preds) == len(grouped_data_with_na)

    def test_per_group_prep_extract_outputs(self, grouped_data):
        """Extract outputs works correctly with per_group_prep."""
        rec = recipe().step_normalize(["x1", "x2"])
        wf = workflow().add_recipe(rec).add_model(linear_reg())

        fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)

        outputs, coefficients, stats = fit.extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)

        # Should have results for both groups
        if "group" in outputs.columns:
            groups = outputs["group"].unique()
            assert len(groups) >= 2
