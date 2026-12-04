"""
Sensitivity tests for statsmodels-backed models (the BAKED paths).

The review flagged that PFI / PDP / ICE / ALE crashed on statsmodels-fitted
estimators (linear_reg/poisson_reg/glm statsmodels engines) because the baked
paths called sklearn-style APIs directly:

- PFI used ``est.score(X, y)`` — statsmodels results have no ``.score``.
- ALE called ``estimator.predict(bin_X_*)`` without the statsmodels const.
- PDP / ICE called ``sklearn.inspection.partial_dependence`` which only
  accepts sklearn-compatible estimators.

The shared adapter in ``py_sensitivity.engines._common``
(``is_statsmodels_estimator`` / ``adapted_predict`` / ``adapted_score``) now
makes the baked paths work for both families. These tests fit a linear_reg
workflow on the statsmodels engine and run each method with its default
perturb strategy (baked for PFI/ALE; PDP/ICE default to raw but fall back to
baked on a non-TS formula workflow), asserting a non-empty result with no NaN
score.

Mirrors tests/test_sensitivity/conftest.py fixtures and test_arima_reg.py
patterns. statsmodels is optional, so we importorskip it.
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import SensitivityResult

# ---------------------------------------------------------------------- #
# Fixtures                                                               #
# ---------------------------------------------------------------------- #


@pytest.fixture
def statsmodels_regression_data():
    """
    Small regression dataset. x1 dominates, x2 moderate, x3 null — same shape
    as the shared ``linear_regression_data`` fixture but local so this file is
    self-contained.
    """
    rng = np.random.default_rng(42)
    n = 80

    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    noise = rng.standard_normal(n) * 0.5

    y = 5.0 * x1 + 2.0 * x2 + 0.0 * x3 + noise

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def fitted_statsmodels_workflow(statsmodels_regression_data):
    """
    A WorkflowFit using linear_reg on the statsmodels engine (OLS) via a
    formula. statsmodels is an optional dependency.
    """
    pytest.importorskip("statsmodels")
    from py_parsnip import linear_reg
    from py_workflows import workflow

    spec = linear_reg().set_engine("statsmodels")
    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    return wf.fit(statsmodels_regression_data)


# ---------------------------------------------------------------------- #
# Per-method baked-path smoke tests                                      #
# ---------------------------------------------------------------------- #


class TestStatsmodelsBakedPaths:
    """Each method must run on a statsmodels fit without raising or NaN-ing."""

    @pytest.mark.parametrize("method", ["pfi", "pdp", "ice", "ale"])
    def test_method_runs_with_default_perturb(
        self, method, fitted_statsmodels_workflow, statsmodels_regression_data
    ):
        """
        Run each method with its DEFAULT perturb (baked for pfi/ale; pdp/ice
        default to raw and fall back to baked on this non-TS workflow) and
        assert a non-empty result with no NaN in the score column.
        """
        result = fitted_statsmodels_workflow.sensitivity(
            statsmodels_regression_data,
            method=method,
            variables=["x1", "x2", "x3"],
            n_repeats=3,
            grid_resolution=8,
            n_bins=6,
            random_state=7,
        )

        assert isinstance(result, SensitivityResult)
        assert result.scores is not None
        assert not result.scores.empty, f"{method} returned an empty score frame"

        # No NaN in the importance column for any scored feature. ALE/PDP/ICE
        # use 'importance' for the per-feature score; PFI does too.
        importances = result.scores["importance"].to_numpy(dtype=float)
        assert not np.isnan(importances).any(), (
            f"{method} produced NaN importance(s): "
            f"{result.scores[['feature', 'importance']].to_dict('records')}"
        )

    def test_pfi_baked_ranks_dominant_feature_first(
        self, fitted_statsmodels_workflow, statsmodels_regression_data
    ):
        """
        PFI baked on statsmodels OLS must order importance x1 > x2 > x3,
        matching the true coefficients (5, 2, 0). This confirms adapted_score
        produces meaningful (not degenerate) scores.
        """
        result = fitted_statsmodels_workflow.sensitivity(
            statsmodels_regression_data,
            method="pfi",
            perturb="baked",
            variables=["x1", "x2", "x3"],
            n_repeats=10,
            random_state=7,
        )
        scores = result.scores.set_index("feature")["importance"]
        assert scores["x1"] > scores["x2"]
        assert scores["x2"] > scores["x3"]

    def test_pdp_baked_produces_curves(
        self, fitted_statsmodels_workflow, statsmodels_regression_data
    ):
        """
        PDP on a statsmodels fit (explicit baked) must build curves via the
        manual grid sweep, not crash in sklearn.partial_dependence.
        """
        result = fitted_statsmodels_workflow.sensitivity(
            statsmodels_regression_data,
            method="pdp",
            perturb="baked",
            variables=["x1"],
            grid_resolution=8,
            random_state=7,
        )
        assert result.curves is not None
        x1_curve = result.curves[result.curves["feature"] == "x1"]
        assert not x1_curve.empty
        assert not x1_curve["effect"].isna().any()

    def test_ice_baked_produces_per_observation_curves(
        self, fitted_statsmodels_workflow, statsmodels_regression_data
    ):
        """
        ICE on a statsmodels fit (explicit baked) must build per-observation
        trajectories via the manual sweep.
        """
        result = fitted_statsmodels_workflow.sensitivity(
            statsmodels_regression_data,
            method="ice",
            perturb="baked",
            variables=["x1"],
            grid_resolution=8,
            sample_size=15,
            random_state=7,
        )
        assert result.curves is not None
        obs_ids = result.curves["observation_id"].unique()
        assert len(obs_ids) > 1
        assert not result.curves["effect"].isna().any()

    def test_ale_baked_produces_curves(
        self, fitted_statsmodels_workflow, statsmodels_regression_data
    ):
        """
        ALE on a statsmodels fit (default baked) must call adapted_predict on
        the bin edges without crashing on the missing const.
        """
        result = fitted_statsmodels_workflow.sensitivity(
            statsmodels_regression_data,
            method="ale",
            perturb="baked",
            variables=["x1"],
            n_bins=6,
            random_state=7,
        )
        assert not result.scores.empty
        imp = result.scores.loc[result.scores["feature"] == "x1", "importance"]
        assert len(imp) == 1
        assert not np.isnan(imp.iloc[0])
