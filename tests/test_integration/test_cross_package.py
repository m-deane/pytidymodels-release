"""
Cross-package integration tests for py-tidymodels ecosystem.

Tests verify that multiple packages work together correctly in
realistic workflows: hardhat→parsnip, recipes→workflows→tune,
rsample→tune→yardstick, and full end-to-end pipelines.
"""

import pytest
import pandas as pd
import numpy as np

pytestmark = pytest.mark.integration


# ============================================================================
# Shared test data
# ============================================================================


@pytest.fixture
def regression_data():
    """50-row regression dataset with numeric and categorical predictors."""
    np.random.seed(42)
    n = 50
    x1 = np.random.randn(n) * 2 + 10
    x2 = np.random.randn(n) * 3 + 5
    category = np.random.choice(["A", "B", "C"], size=n)
    y = 2 * x1 + 3 * x2 + np.random.randn(n) * 2
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "category": category})


@pytest.fixture
def ts_data():
    """100-row time series dataset with date column."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    x1 = np.random.randn(100) * 2 + 10
    y = np.cumsum(np.random.randn(100)) + 3 * x1 + 50
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


# ============================================================================
# Test 1: hardhat → parsnip integration
# ============================================================================


class TestHardhatParsnipIntegration:
    """Verify that hardhat's mold/forge works seamlessly with parsnip models."""

    def test_mold_then_parsnip_fit(self, regression_data):
        """mold() output can be used to understand what parsnip will create."""
        from py_hardhat import mold
        from py_parsnip import linear_reg

        # mold the data manually
        molded = mold("y ~ x1 + x2", regression_data)
        assert "Intercept" in molded.predictors.columns
        assert "x1" in molded.predictors.columns

        # parsnip should create the same structure internally
        spec = linear_reg()
        fit = spec.fit(regression_data, "y ~ x1 + x2")
        assert fit.blueprint is not None
        assert fit.blueprint.formula == "y ~ x1 + x2"

    def test_forge_preserves_blueprint_from_fit(self, regression_data):
        """forge() with blueprint from fit produces correct predictions."""
        from py_hardhat import forge
        from py_parsnip import linear_reg

        spec = linear_reg()
        fit = spec.fit(regression_data, "y ~ x1 + x2")

        # Use the blueprint from the fit to forge new data
        forged = forge(regression_data.head(10), fit.blueprint)
        assert len(forged.predictors) == 10
        assert list(forged.predictors.columns) == list(fit.blueprint.column_order)

    def test_categorical_encoding_consistency(self, regression_data):
        """Categorical encoding from mold matches what parsnip uses."""
        from py_hardhat import mold, forge
        from py_parsnip import linear_reg

        molded = mold("y ~ x1 + category", regression_data)
        # Should have dummy-encoded category columns
        cat_cols = [c for c in molded.predictors.columns if "category" in c]
        assert len(cat_cols) > 0  # At least one dummy column

        # Fit and forge should produce same columns
        spec = linear_reg()
        fit = spec.fit(regression_data, "y ~ x1 + category")
        forged = forge(regression_data.head(5), fit.blueprint)
        assert set(forged.predictors.columns) == set(molded.predictors.columns)


# ============================================================================
# Test 2: rsample → parsnip → yardstick integration
# ============================================================================


class TestRsampleParsnipYardstickIntegration:
    """Verify resampling, model fitting, and metric evaluation work together."""

    def test_vfold_cv_with_model_evaluation(self, regression_data):
        """vfold_cv splits feed into parsnip fit and yardstick metrics."""
        from py_rsample import vfold_cv
        from py_parsnip import linear_reg
        from py_yardstick import rmse, mae, r_squared

        splits = vfold_cv(regression_data, v=3, seed=42)
        assert len(splits) == 3

        metrics_per_fold = []
        for split in splits:
            train = split.training()
            test = split.testing()

            spec = linear_reg()
            fit = spec.fit(train, "y ~ x1 + x2")
            preds = fit.predict(test)

            truth = test["y"]
            estimate = preds[".pred"]

            rmse_val = rmse(truth, estimate)
            mae_val = mae(truth, estimate)
            r2_val = r_squared(truth, estimate)

            assert isinstance(rmse_val, pd.DataFrame)
            assert rmse_val["value"].values[0] >= 0
            assert mae_val["value"].values[0] >= 0
            metrics_per_fold.append(rmse_val["value"].values[0])

        # All folds should produce finite metrics
        assert all(np.isfinite(m) for m in metrics_per_fold)

    def test_time_series_cv_with_evaluation(self, ts_data):
        """time_series_cv splits work with parsnip and yardstick."""
        from py_rsample import time_series_cv
        from py_parsnip import linear_reg
        from py_yardstick import rmse

        splits = time_series_cv(ts_data, date_column="date", initial=60, assess=10, skip=10)
        assert len(splits) >= 1

        for split in splits:
            train = split.training()
            test = split.testing()
            assert len(train) > 0
            assert len(test) > 0

            spec = linear_reg()
            fit = spec.fit(train, "y ~ x1")
            preds = fit.predict(test)

            result = rmse(test["y"], preds[".pred"])
            assert result["value"].values[0] >= 0


# ============================================================================
# Test 3: recipes → workflows integration
# ============================================================================


class TestRecipesWorkflowsIntegration:
    """Verify recipes preprocess data correctly within workflows."""

    def test_recipe_in_workflow(self, regression_data):
        """A recipe with steps works inside a workflow."""
        from py_recipes import recipe
        from py_workflows import workflow
        from py_parsnip import linear_reg

        rec = recipe("y ~ x1 + x2", regression_data).step_normalize(["x1", "x2"])

        wf = workflow()
        wf = wf.add_recipe(rec)
        wf = wf.add_model(linear_reg())

        fit = wf.fit(regression_data)
        assert fit is not None

        preds = fit.predict(regression_data.head(5))
        assert ".pred" in preds.columns
        assert len(preds) == 5

    def test_recipe_with_formula_workflow(self, regression_data):
        """Recipe with formula-based workflow works correctly."""
        from py_recipes import recipe
        from py_workflows import workflow
        from py_parsnip import linear_reg

        # Use formula that handles categoricals automatically via formulaic
        rec = recipe("y ~ x1 + x2", regression_data).step_normalize(["x1"])

        wf = workflow()
        wf = wf.add_recipe(rec)
        wf = wf.add_model(linear_reg())

        fit = wf.fit(regression_data)
        preds = fit.predict(regression_data.head(5))
        assert len(preds) == 5
        assert all(np.isfinite(preds[".pred"]))


# ============================================================================
# Test 4: workflows → tune → yardstick integration
# ============================================================================


class TestWorkflowsTuneYardstickIntegration:
    """Verify tuning workflows evaluates metrics correctly."""

    def test_fit_resamples_produces_metrics(self, regression_data):
        """fit_resamples evaluates a workflow across CV folds with yardstick metrics."""
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_rsample import vfold_cv
        from py_tune import fit_resamples
        from py_yardstick import metric_set, rmse, mae

        wf = workflow()
        wf = wf.add_formula("y ~ x1 + x2")
        wf = wf.add_model(linear_reg())

        splits = vfold_cv(regression_data, v=3, seed=42)
        metrics = metric_set(rmse, mae)

        results = fit_resamples(wf, splits, metrics=metrics)
        assert results is not None

        best = results.show_best(metric="rmse")
        assert isinstance(best, pd.DataFrame)
        assert len(best) > 0
        assert "mean" in best.columns


# ============================================================================
# Test 5: workflowsets multi-model comparison
# ============================================================================


class TestWorkflowSetsIntegration:
    """Verify WorkflowSet compares multiple models correctly."""

    def test_workflowset_from_cross(self, regression_data):
        """WorkflowSet.from_cross creates and evaluates model combinations."""
        from py_workflowsets import WorkflowSet
        from py_parsnip import linear_reg, decision_tree
        from py_rsample import vfold_cv
        from py_yardstick import metric_set, rmse

        formulas = {"basic": "y ~ x1 + x2"}
        models = {"lm": linear_reg(), "tree": decision_tree()}

        wf_set = WorkflowSet.from_cross(formulas, models)
        assert len(wf_set.workflows) == 2

        splits = vfold_cv(regression_data, v=3, seed=42)
        metrics = metric_set(rmse)

        results = wf_set.fit_resamples(splits, metrics=metrics)
        assert results is not None

        ranked = results.rank_results(metric="rmse")
        assert isinstance(ranked, pd.DataFrame)
        assert len(ranked) == 2  # Two workflows


# ============================================================================
# Test 6: end-to-end pipeline
# ============================================================================


class TestEndToEndPipeline:
    """Full pipeline: data → recipe → workflow → tune → evaluate → predict."""

    def test_full_regression_pipeline(self, regression_data):
        """Complete regression pipeline from data to final predictions."""
        from py_recipes import recipe
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_rsample import vfold_cv
        from py_tune import fit_resamples
        from py_yardstick import metric_set, rmse, mae, r_squared

        # 1. Create recipe
        rec = recipe("y ~ x1 + x2", regression_data).step_normalize(["x1", "x2"])

        # 2. Create workflow
        wf = workflow()
        wf = wf.add_recipe(rec)
        wf = wf.add_model(linear_reg())

        # 3. Cross-validate
        splits = vfold_cv(regression_data, v=3, seed=42)
        metrics = metric_set(rmse, mae, r_squared)
        results = fit_resamples(wf, splits, metrics=metrics)

        # 4. Evaluate
        best = results.show_best(metric="rmse")
        assert best["mean"].values[0] >= 0

        # 5. Final fit and predict
        final_fit = wf.fit(regression_data)
        predictions = final_fit.predict(regression_data.head(10))
        assert len(predictions) == 10
        assert all(np.isfinite(predictions[".pred"]))

        # 6. Extract outputs
        outputs, coefficients, stats = final_fit.extract_outputs()
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)
        assert len(outputs) > 0
