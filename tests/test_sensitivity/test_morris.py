"""
Tests for Morris elementary effects engine (requires SALib).

Gracefully skipped when SALib is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("SALib")

from py_sensitivity import sensitivity, SensitivityResult


class TestMorrisBasic:
    """Morris on the canonical linear regression fixture."""

    def test_morris_returns_result(self, fitted_linear_workflow, linear_regression_data):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="morris",
                n_trajectories=4,
                morris_levels=4,
            )
        assert isinstance(result, SensitivityResult)
        assert result.method == "morris"

    def test_morris_ranks_dominant_feature_first(
        self, fitted_linear_workflow, linear_regression_data
    ):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="morris",
                n_trajectories=6,
                morris_levels=4,
            )
        # x1 (true coef 5) should rank first
        assert result.scores.iloc[0]["feature"] == "x1"

    def test_morris_has_mu_star_column(self, fitted_linear_workflow, linear_regression_data):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="morris",
                n_trajectories=4,
            )
        # Engine should populate mu_star, mu, sigma
        assert "mu_star" in result.scores.columns
        assert "mu" in result.scores.columns
        assert "sigma" in result.scores.columns

    def test_morris_importance_is_mu_star(self, fitted_linear_workflow, linear_regression_data):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="morris",
                n_trajectories=4,
            )
        # importance column should match mu_star
        for _, row in result.scores.iterrows():
            if row["n_samples_used"] > 0:
                np.testing.assert_allclose(row["importance"], row["mu_star"])
