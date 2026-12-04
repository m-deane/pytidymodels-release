"""
End-to-end PFI tests on linear_reg + sklearn engine.

Validates that:
- The dominant feature (x1, true coef 5) outranks the moderate feature (x2,
  coef 2), which in turn outranks the null feature (x3, coef 0).
- Both ModelFit.sensitivity() and WorkflowFit.sensitivity() work.
- subsample, n_repeats, random_state are all honored.
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity, SensitivityResult


class TestWorkflowFitPFI:
    """PFI via WorkflowFit.sensitivity()."""

    def test_dominant_feature_ranks_first(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=10,
            random_state=42,
        )
        # x1 has the largest true coefficient, should rank first
        top = result.scores.iloc[0]
        assert top["feature"] == "x1"
        assert top["rank"] == 1

    def test_null_feature_ranks_last(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=10,
            random_state=42,
        )
        # x3 has true coef 0, should rank last
        last_feature = result.scores.iloc[-1]["feature"]
        assert last_feature == "x3"

    def test_returns_sensitivity_result(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data, method="pfi", n_repeats=3
        )
        assert isinstance(result, SensitivityResult)


class TestModelFitPFI:
    """PFI via ModelFit.sensitivity() (no workflow wrapper)."""

    def test_modelfit_sensitivity_runs(self, fitted_linear_modelfit, linear_regression_data):
        result = fitted_linear_modelfit.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=5,
            random_state=42,
        )
        assert isinstance(result, SensitivityResult)
        assert len(result.scores) >= 3  # x1, x2, x3 at least

    def test_modelfit_dominant_feature_first(self, fitted_linear_modelfit, linear_regression_data):
        result = fitted_linear_modelfit.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=10,
            random_state=42,
        )
        top = result.scores.iloc[0]
        assert top["feature"] == "x1"


class TestVariableSelection:
    """Passing a variables= subset should restrict the result."""

    def test_subset_to_two_features(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            variables=["x1", "x3"],
            n_repeats=5,
        )
        names = set(result.scores["feature"])
        assert names == {"x1", "x3"}

    def test_single_variable(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            variables=["x2"],
            n_repeats=5,
        )
        assert len(result.scores) == 1
        assert result.scores.iloc[0]["feature"] == "x2"


class TestReproducibility:
    """Same seed should produce identical importance scores."""

    def test_same_seed_produces_same_scores(self, fitted_linear_workflow, linear_regression_data):
        r1 = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=5,
            random_state=42,
        )
        r2 = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=5,
            random_state=42,
        )
        np.testing.assert_array_almost_equal(
            r1.scores["importance"].values,
            r2.scores["importance"].values,
        )


class TestSubsampling:
    """sample_size= should restrict to N rows."""

    def test_sample_size_recorded_in_metadata(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=3,
            sample_size=50,
            random_state=42,
        )
        assert result.metadata["sample_size"] == 50
        assert result.metadata["n_observations"] == 50


class TestImportanceMagnitudes:
    """Verify rough magnitude ordering matches true coefficients."""

    def test_x1_importance_greater_than_x2(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=20,
            random_state=42,
        )
        scores = result.scores.set_index("feature")["importance"]
        # x1 (true coef 5) should dominate x2 (true coef 2)
        assert scores["x1"] > scores["x2"]
        # Both should beat x3 (true coef 0)
        assert scores["x2"] > scores["x3"]
