"""
Tests that compare the 'baked' (Strategy B) and 'raw' (Strategy A)
perturbation strategies on a non-time-series workflow.

On a formula-only workflow with no lag/rolling features, the two strategies
should produce functionally identical results — raw silently falls back to
baked. The core dispatcher warns when this happens; we catch the warning
and verify the results are close.

On a workflow WITH a history-dependent recipe step (step_lag), raw is the
correct strategy and should run without the fallback warning. The result
shape should still be a valid SensitivityResult.
"""

import warnings
import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity, SensitivityResult


class TestFallbackOnSimpleWorkflow:
    """perturb='raw' on a non-TS, non-recipe workflow falls back to baked."""

    def test_pdp_raw_falls_back(self, fitted_linear_workflow, linear_regression_data):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="pdp",
                perturb="raw",
                grid_resolution=10,
            )
        # After silent fallback, perturb should report 'baked'
        assert result.perturb == "baked"

    def test_oat_raw_falls_back(self, fitted_linear_workflow, linear_regression_data):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="oat",
                perturb="raw",
                shock_grid=[-0.1, 0.0, 0.1],
            )
        assert result.perturb == "baked"


class TestRawBakedAgreementOnSimpleWorkflow:
    """
    On a workflow with no recipe, 'raw' falls back to 'baked' — the
    contract is that the two strategies are "functionally identical".
    The only pre-existing assertion was result.perturb == 'baked'; that
    doesn't actually verify the *results* agree. Compare numerical
    outputs so a future regression in the fallback path is caught.
    """

    def test_pfi_raw_and_baked_agree(self, fitted_linear_workflow, linear_regression_data):
        baked = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pfi",
            perturb="baked",
            n_repeats=5,
            random_state=123,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            raw = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="pfi",
                perturb="raw",
                n_repeats=5,
                random_state=123,
            )

        baked_s = baked.scores.set_index("feature")["importance"].sort_index()
        raw_s = raw.scores.set_index("feature")["importance"].sort_index()
        assert list(baked_s.index) == list(raw_s.index)

        # After the fallback raw should report perturb='baked' AND the
        # numerical importances must match the direct baked call exactly.
        assert raw.perturb == "baked"
        assert np.allclose(baked_s.to_numpy(), raw_s.to_numpy(), rtol=1e-10, atol=1e-10)

    def test_pdp_raw_and_baked_curves_agree(self, fitted_linear_workflow, linear_regression_data):
        baked = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            perturb="baked",
            variables=["x1"],
            grid_resolution=10,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            raw = fitted_linear_workflow.sensitivity(
                linear_regression_data,
                method="pdp",
                perturb="raw",
                variables=["x1"],
                grid_resolution=10,
            )

        bc = baked.curves[baked.curves["feature"] == "x1"].sort_values("feature_value")
        rc = raw.curves[raw.curves["feature"] == "x1"].sort_values("feature_value")
        assert len(bc) == len(rc)
        assert np.allclose(
            bc["effect"].to_numpy(),
            rc["effect"].to_numpy(),
            rtol=1e-8,
            atol=1e-8,
        )


class TestRawOnRecipeWithLag:
    """perturb='raw' on a recipe with step_lag does NOT fall back."""

    @pytest.fixture
    def lag_workflow(self, linear_data_with_recipe_features):
        from py_parsnip import linear_reg
        from py_recipes import recipe
        from py_workflows import workflow

        rec = (
            recipe(
                "y ~ sales + sales_lag_1 + price + temp",
                linear_data_with_recipe_features,
            )
            .step_lag(["sales"], lags=[1])
            .step_naomit()
        )
        spec = linear_reg().set_engine("sklearn")
        wf = workflow().add_recipe(rec).add_model(spec)
        return wf.fit(linear_data_with_recipe_features)

    def test_ale_raw_runs_on_lag_workflow(self, lag_workflow, linear_data_with_recipe_features):
        clean = linear_data_with_recipe_features.dropna().reset_index(drop=True)
        result = lag_workflow.sensitivity(
            clean,
            method="ale",
            perturb="raw",
            variables=["price"],
            n_bins=5,
        )
        # Should complete without error and return a valid result
        assert isinstance(result, SensitivityResult)
        # The request was for 'raw'; no fallback happens because the
        # workflow has a history-dependent step
        assert result.perturb == "raw"
