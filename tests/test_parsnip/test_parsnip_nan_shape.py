"""
Tests for extract_outputs shape mismatch when test data contains NaN predictors.

When test data has NaN values in predictor columns, forge()/predict() may return
fewer predictions than the number of input rows. These tests verify that
evaluate() and extract_outputs() handle this gracefully rather than crashing.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip.models.linear_reg import linear_reg


def _make_clean_data(n=50, seed=42):
    """Create a clean train/test dataset with no NaN values."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 3 * x1 + 2 * x2 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _make_nan_test_data(n_clean=30, n_nan=5, seed=42):
    """Create test data where some rows have NaN in predictor columns."""
    rng = np.random.default_rng(seed)
    n_total = n_clean + n_nan
    x1 = rng.standard_normal(n_total)
    x2 = rng.standard_normal(n_total)
    y = 3 * x1 + 2 * x2 + rng.standard_normal(n_total) * 0.5
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    # Inject NaN into predictor columns for the last n_nan rows
    nan_indices = list(range(n_clean, n_total))
    df.loc[nan_indices[:3], "x1"] = np.nan
    df.loc[nan_indices[3:], "x2"] = np.nan
    return df, n_nan


def _fit_model(train_data):
    """Fit a simple linear regression model."""
    spec = linear_reg().set_engine("sklearn")
    return spec.fit(train_data, "y ~ x1 + x2")


class TestExtractOutputsNanPredictors:
    """Tests for extract_outputs when test data has NaN predictor values."""

    def test_extract_outputs_clean_data_unchanged(self):
        """Verify no change in behavior for clean data (no NaN)."""
        train = _make_clean_data(n=50, seed=1)
        test = _make_clean_data(n=20, seed=2)
        fit = _fit_model(train)
        fit = fit.evaluate(test)

        outputs, coefs, stats = fit.extract_outputs()

        # Should have train + test rows
        assert (outputs["split"] == "train").sum() == 50
        assert (outputs["split"] == "test").sum() == 20
        # Residuals should exist and be finite
        test_residuals = outputs.loc[outputs["split"] == "test", "residuals"]
        assert test_residuals.notna().all()

    def test_extract_outputs_with_nan_predictors_no_crash(self):
        """Verify extract_outputs does not crash when test data has NaN predictors."""
        train = _make_clean_data(n=50, seed=1)
        test, n_nan = _make_nan_test_data(n_clean=20, n_nan=5, seed=2)
        fit = _fit_model(train)

        # evaluate() should not crash
        fit = fit.evaluate(test)

        # extract_outputs() should not crash
        outputs, coefs, stats = fit.extract_outputs()

        # Should have train rows + only the clean test rows
        assert (outputs["split"] == "train").sum() == 50
        test_count = (outputs["split"] == "test").sum()
        assert test_count == 20  # Only the non-NaN rows

    def test_extract_outputs_warns_on_alignment(self):
        """Verify evaluate() issues a warning about dropped NaN rows."""
        train = _make_clean_data(n=50, seed=1)
        test, n_nan = _make_nan_test_data(n_clean=20, n_nan=5, seed=2)
        fit = _fit_model(train)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = fit.evaluate(test)
            # Should have at least one warning about NaN rows
            nan_warnings = [x for x in w if "NaN" in str(x.message) or "excluded" in str(x.message)]
            assert (
                len(nan_warnings) > 0
            ), f"Expected NaN alignment warning, got: {[str(x.message) for x in w]}"

    def test_extract_outputs_residuals_correct(self):
        """Verify residuals are correctly computed on aligned data."""
        train = _make_clean_data(n=50, seed=1)
        test, n_nan = _make_nan_test_data(n_clean=20, n_nan=5, seed=2)
        fit = _fit_model(train)
        fit = fit.evaluate(test)
        outputs, _, _ = fit.extract_outputs()

        test_rows = outputs[outputs["split"] == "test"]
        # Residuals should equal actuals - fitted
        expected_residuals = test_rows["actuals"].values - test_rows["fitted"].values
        np.testing.assert_allclose(test_rows["residuals"].values, expected_residuals, rtol=1e-10)

    def test_predict_warns_fewer_rows(self):
        """Verify predict() warns when returning fewer rows than input."""
        train = _make_clean_data(n=50, seed=1)
        test, _ = _make_nan_test_data(n_clean=20, n_nan=5, seed=2)
        fit = _fit_model(train)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            preds = fit.predict(test)
            pred_warnings = [
                x for x in w if "predict()" in str(x.message) and "excluded" in str(x.message)
            ]
            # Only expect warning if sklearn actually dropped rows
            if len(preds) < len(test):
                assert len(pred_warnings) > 0

    def test_nan_only_in_outcome_no_warning(self):
        """NaN in outcome column should NOT trigger alignment (outcome not used in predict)."""
        train = _make_clean_data(n=50, seed=1)
        test = _make_clean_data(n=20, seed=2)
        # Put NaN in outcome only
        test.loc[0, "y"] = np.nan
        test.loc[5, "y"] = np.nan

        fit = _fit_model(train)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            preds = fit.predict(test)
            # No alignment warning expected since predictors are clean
            pred_warnings = [
                x for x in w if "predict()" in str(x.message) and "excluded" in str(x.message)
            ]
            # Predictions should equal input row count
            assert len(preds) == len(test)
            assert len(pred_warnings) == 0


class TestWorkflowExtractOutputsNanHandling:
    """Verify WorkflowFit handles NaN alignment through ModelFit delegation."""

    def test_workflow_extract_outputs_nan_handling(self):
        """WorkflowFit.evaluate() should handle NaN test data via ModelFit.evaluate()."""
        from py_workflows.workflow import Workflow

        train = _make_clean_data(n=50, seed=1)
        test, n_nan = _make_nan_test_data(n_clean=20, n_nan=5, seed=2)

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
        wf_fit = wf.fit(train)

        # Should not crash
        wf_fit = wf_fit.evaluate(test)
        outputs, coefs, stats = wf_fit.extract_outputs()

        # Test rows should be aligned (only non-NaN predictor rows)
        test_count = (outputs["split"] == "test").sum()
        assert test_count == 20  # Only the clean rows


class TestNestedModelFitNanHandling:
    """Verify NestedModelFit handles NaN alignment."""

    def test_nested_evaluate_nan_handling(self):
        """NestedModelFit.evaluate() delegates to ModelFit.evaluate() per group."""
        rng = np.random.default_rng(42)

        # Create grouped data
        groups = ["A"] * 30 + ["B"] * 30
        x1 = rng.standard_normal(60)
        x2 = rng.standard_normal(60)
        y = 3 * x1 + 2 * x2 + rng.standard_normal(60) * 0.5
        train = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "group": groups})

        # Test data with NaN in group A's predictors
        test_groups = ["A"] * 15 + ["B"] * 15
        x1_test = rng.standard_normal(30)
        x2_test = rng.standard_normal(30)
        y_test = 3 * x1_test + 2 * x2_test + rng.standard_normal(30) * 0.5
        test = pd.DataFrame({"y": y_test, "x1": x1_test, "x2": x2_test, "group": test_groups})
        # Inject NaN into group A's last 3 rows
        test.loc[12, "x1"] = np.nan
        test.loc[13, "x2"] = np.nan
        test.loc[14, "x1"] = np.nan

        spec = linear_reg().set_engine("sklearn")
        nested_fit = spec.fit_nested(train, "y ~ x1 + x2", "group")

        # Should not crash
        nested_fit = nested_fit.evaluate(test)
        outputs, coefs, stats = nested_fit.extract_outputs()

        # Group B should have all 15 test rows (no NaN)
        group_b_test = outputs[(outputs["group"] == "B") & (outputs["split"] == "test")]
        assert len(group_b_test) == 15

        # Group A should have fewer test rows (NaN rows dropped)
        group_a_test = outputs[(outputs["group"] == "A") & (outputs["split"] == "test")]
        assert len(group_a_test) == 12  # 15 - 3 NaN rows
