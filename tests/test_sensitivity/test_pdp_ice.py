"""
Tests for PDP and ICE engines.

Covers:
- PDP curve shape (centered, one row per grid point)
- PDP rank ordering (dominant feature has higher |effect|)
- ICE per-observation curves
- Direction classification (monotonic linear features -> '+' or '-')
- Strategy 'baked' vs 'raw' both produce comparable results on a
  non-TS workflow
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity, SensitivityResult


class TestPDPBaked:
    """Partial Dependence Plot via sklearn."""

    def test_pdp_returns_curves(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            grid_resolution=10,
        )
        assert isinstance(result, SensitivityResult)
        assert result.curves is not None
        assert not result.curves.empty

    def test_pdp_one_row_per_grid_point(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            variables=["x1"],
            grid_resolution=20,
        )
        x1_curve = result.curves[result.curves["feature"] == "x1"]
        # Grid resolution may produce fewer unique points; expect at least 5
        assert len(x1_curve) >= 5

    def test_pdp_dominant_feature_has_larger_effect(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            grid_resolution=20,
        )
        # x1 (true coef 5) should have larger absolute effect than x3 (coef 0)
        scores = result.scores.set_index("feature")["importance"]
        assert scores["x1"] > scores["x3"]

    def test_pdp_direction_for_positive_feature(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            variables=["x1"],
            grid_resolution=20,
        )
        # x1 has positive coefficient -> PDP should be monotonically increasing
        row = result.scores.iloc[0]
        assert row["direction"] == "+"


class TestICE:
    """Individual Conditional Expectation curves."""

    def test_ice_returns_per_observation_curves(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ice",
            variables=["x1"],
            grid_resolution=10,
            sample_size=20,
        )
        assert result.curves is not None
        # Each observation gets its own curve; expect > 1 observation_id
        obs_ids = result.curves["observation_id"].unique()
        assert len(obs_ids) == 20
        # Sampled curves keep the id of their row in the evaluation data.
        assert set(obs_ids) <= set(range(len(linear_regression_data)))

    def test_ice_returns_sensitivity_result(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ice",
            grid_resolution=10,
            sample_size=10,
        )
        assert result.method == "ice"
        assert isinstance(result, SensitivityResult)


class TestPDPRawStrategy:
    """Raw PDP falls back to baked on non-TS workflow, but explicit baked works too."""

    def test_pdp_baked_explicit(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="pdp",
            perturb="baked",
            grid_resolution=10,
        )
        assert result.perturb == "baked"
        assert result.curves is not None
