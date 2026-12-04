"""
Tests for scenario-based sensitivity engines: OAT, tornado, elasticity.
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity, SensitivityResult


class TestOAT:
    """One-at-a-time shock sweep."""

    def test_oat_returns_curves(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="oat",
            shock_grid=[-0.2, -0.1, 0.0, 0.1, 0.2],
        )
        assert result.curves is not None
        # 3 features x 5 shock levels = 15 curve rows
        assert len(result.curves) == 15

    def test_oat_dominant_feature_first(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="oat",
            shock_grid=[-0.2, 0.0, 0.2],
        )
        assert result.scores.iloc[0]["feature"] == "x1"

    def test_oat_zero_shock_is_zero_effect(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="oat",
            variables=["x1"],
            shock_grid=[-0.1, 0.0, 0.1],
        )
        zero_shock = result.curves[result.curves["feature_value"] == 0.0]
        assert abs(zero_shock["effect"].iloc[0]) < 1e-6


class TestTornado:
    """Symmetric ±shock_pct perturbation."""

    def test_tornado_produces_pair_per_feature(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="tornado",
            shock_pct=0.1,
        )
        # 3 features x 2 shock levels (low, high) = 6 curve rows
        assert len(result.curves) == 6
        assert set(result.curves["feature_value"].unique()) == {-0.1, 0.1}

    def test_tornado_direction_column(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="tornado",
            variables=["x1"],
            shock_pct=0.1,
        )
        row = result.scores.iloc[0]
        # Direction should be one of the canonical labels. The actual sign
        # depends on the feature's mean; multiplicative shocks on a centered
        # standard-normal feature can flip either way.
        assert row["direction"] in ("+", "-", "mixed")

    def test_tornado_importance_is_gap(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="tornado",
            variables=["x1"],
            shock_pct=0.1,
        )
        # Importance should equal |high - low| from curves
        x1_curves = result.curves[result.curves["feature"] == "x1"]
        low = x1_curves[x1_curves["feature_value"] == -0.1]["effect"].iloc[0]
        high = x1_curves[x1_curves["feature_value"] == 0.1]["effect"].iloc[0]
        expected_gap = abs(high - low)
        np.testing.assert_allclose(result.scores["importance"].iloc[0], expected_gap, rtol=1e-6)


class TestElasticity:
    """Unit-free elasticity at ±shock_pct."""

    def test_elasticity_has_sign_elasticity_column(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="elasticity",
            shock_pct=0.01,
        )
        assert "sign_elasticity" in result.scores.columns
        assert result.scores["sign_elasticity"].notna().any()

    def test_elasticity_null_feature_smaller_than_dominant(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="elasticity",
            shock_pct=0.01,
        )
        # x1 (true coef 5) should have a much larger absolute elasticity
        # than x3 (true coef 0). We compare magnitudes rather than asserting
        # x3 ~ 0 exactly, because multiplicative shocks on a centered
        # standard-normal feature can produce small numerical artifacts
        # from the regression intercept.
        x1_e = abs(result.scores[result.scores["feature"] == "x1"]["sign_elasticity"].iloc[0])
        x3_e = abs(result.scores[result.scores["feature"] == "x3"]["sign_elasticity"].iloc[0])
        assert x1_e > x3_e

    def test_elasticity_curves_none(self, fitted_linear_workflow, linear_regression_data):
        # Elasticity is a scalar per feature, no curves
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="elasticity",
        )
        assert result.curves is None
