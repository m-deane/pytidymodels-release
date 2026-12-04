"""
Tests for ALE (Accumulated Local Effects) engine.

Validates:
- ALE curves are centered (mean ~ 0)
- ALE rank ordering matches PFI on simple uncorrelated data
- ALE with n_bins=5 still produces a result on small data
- Dominant feature has larger |ALE| than null feature
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import sensitivity, SensitivityResult


class TestALEBasic:
    """ALE on the canonical linear regression fixture."""

    def test_ale_returns_curves(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ale",
            n_bins=10,
        )
        assert isinstance(result, SensitivityResult)
        assert result.curves is not None
        assert not result.curves.empty

    def test_ale_curves_are_centered(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ale",
            variables=["x1"],
            n_bins=10,
        )
        x1_curve = result.curves[result.curves["feature"] == "x1"]
        # ALE values are centered; mean should be close to zero
        assert abs(x1_curve["effect"].mean()) < 0.5

    def test_ale_dominant_feature_has_larger_effect(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ale",
            n_bins=10,
        )
        scores = result.scores.set_index("feature")["importance"]
        # x1 true coef 5, x3 true coef 0
        assert scores["x1"] > scores["x3"]

    def test_ale_n_samples_populated(self, fitted_linear_workflow, linear_regression_data):
        result = fitted_linear_workflow.sensitivity(
            linear_regression_data,
            method="ale",
            variables=["x1"],
            n_bins=8,
        )
        x1_curve = result.curves[result.curves["feature"] == "x1"]
        # Every row should have a positive n_samples count
        assert (x1_curve["n_samples"] > 0).all()


class TestALEWithRecipe:
    """ALE works on recipe-based workflows (rollup to user-facing name)."""

    @pytest.fixture
    def recipe_wf_fit(self, linear_data_with_recipe_features):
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

    def test_ale_on_recipe_resolves_raw_names(
        self, recipe_wf_fit, linear_data_with_recipe_features
    ):
        clean = linear_data_with_recipe_features.dropna().reset_index(drop=True)
        result = recipe_wf_fit.sensitivity(
            clean,
            method="ale",
            variables=["price", "temp"],
            n_bins=5,
        )
        names = set(result.scores["feature"])
        assert "price" in names
        assert "temp" in names


class TestALESparseFeatureWarning:
    """
    Regression test for the perturb='raw' vs perturb='baked' warning
    asymmetry: a feature too sparse to form ALE bins (< 3 bin edges) must
    warn under BOTH strategies, not just 'baked'. Previously perturb='raw'
    silently returned importance=0.0 / n_samples_used=0 with no diagnostic,
    indistinguishable from 'this feature has zero effect'.
    """

    @pytest.fixture
    def sparse_binary_data(self):
        rng = np.random.default_rng(7)
        n = 120
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        sales = rng.standard_normal(n).cumsum() + 100
        price = rng.standard_normal(n) * 5 + 20
        x3 = rng.integers(0, 2, n).astype(float)  # only 2 unique values -> too sparse for ALE bins
        y = 0.5 * sales + 1.5 * price + 3.0 * x3 + rng.standard_normal(n) * 0.1
        return pd.DataFrame({"date": dates, "y": y, "sales": sales, "price": price, "x3": x3})

    @pytest.fixture
    def sparse_recipe_fit(self, sparse_binary_data):
        from py_parsnip import linear_reg
        from py_recipes import recipe
        from py_workflows import workflow

        rec = (
            recipe("y ~ sales + sales_lag_1 + price + x3", sparse_binary_data)
            .step_lag(["sales"], lags=[1])
            .step_naomit()
        )
        spec = linear_reg().set_engine("sklearn")
        wf = workflow().add_recipe(rec).add_model(spec)
        return wf.fit(sparse_binary_data)

    def test_ale_raw_warns_on_sparse_feature(self, sparse_recipe_fit, sparse_binary_data):
        clean = sparse_binary_data.dropna().reset_index(drop=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sparse_recipe_fit.sensitivity(
                clean, method="ale", variables=["x3"], n_bins=10, perturb="raw"
            )
        messages = [str(w.message) for w in caught]
        assert any(
            "x3" in m and "ALE" in m for m in messages
        ), f"Expected a sparse-feature ALE warning mentioning 'x3', got: {messages}"
        row = result.scores[result.scores["feature"] == "x3"].iloc[0]
        assert row["importance"] == 0.0
        assert row["n_samples_used"] == 0

    def test_ale_baked_warns_on_sparse_feature(self, sparse_recipe_fit, sparse_binary_data):
        """Same sparse feature under perturb='baked' must also warn (the
        pre-existing behavior this test locks in as the symmetry target)."""
        clean = sparse_binary_data.dropna().reset_index(drop=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sparse_recipe_fit.sensitivity(
                clean, method="ale", variables=["x3"], n_bins=10, perturb="baked"
            )
        messages = [str(w.message) for w in caught]
        assert any(
            "x3" in m and "ALE" in m for m in messages
        ), f"Expected a sparse-feature ALE warning mentioning 'x3', got: {messages}"
