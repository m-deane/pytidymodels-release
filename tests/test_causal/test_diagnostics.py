"""
Tests for causal diagnostics: balance_check, overlap_check, refutation_test.
"""

import numpy as np
import pandas as pd
import pytest

from py_causal.diagnostics import balance_check, overlap_check, refutation_test
from py_causal.effects import estimate_ate


@pytest.fixture
def balanced_data():
    """Data with good covariate balance between treatment and control."""
    rng = np.random.default_rng(42)
    n = 600
    X1 = rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n)
    T = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    Y = 3.0 * T + 2.0 * X1 + X2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"outcome": Y, "treatment": T, "X1": X1, "X2": X2})


@pytest.fixture
def imbalanced_data():
    """Data with poor covariate balance (confounding)."""
    rng = np.random.default_rng(42)
    n = 600
    X1 = rng.normal(0, 1, n)
    # Treatment assignment depends on X1 (confounding)
    prob_treat = 1.0 / (1.0 + np.exp(-2.0 * X1))
    T = rng.binomial(1, prob_treat)
    Y = 3.0 * T + 2.0 * X1 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"outcome": Y, "treatment": T, "X1": X1})


class TestBalanceCheck:
    def test_returns_dataframe(self, balanced_data):
        result = balance_check(balanced_data, "treatment", ["X1", "X2"])
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"covariate", "mean_treated", "mean_control", "smd"}

    def test_balanced_data_has_low_smd(self, balanced_data):
        result = balance_check(balanced_data, "treatment", ["X1", "X2"])
        # With random assignment, SMDs should be small (< 0.2)
        for _, row in result.iterrows():
            assert row["smd"] < 0.3, f"SMD for {row['covariate']} is {row['smd']}"

    def test_imbalanced_data_has_high_smd(self, imbalanced_data):
        result = balance_check(imbalanced_data, "treatment", ["X1"])
        # X1 is confounded with treatment, so SMD should be higher
        smd_x1 = result.loc[result["covariate"] == "X1", "smd"].values[0]
        assert smd_x1 > 0.1, f"Expected high SMD for confounded X1, got {smd_x1}"

    def test_multiple_covariates(self, balanced_data):
        result = balance_check(balanced_data, "treatment", ["X1", "X2"])
        assert len(result) == 2


class TestOverlapCheck:
    def test_returns_dataframe(self, balanced_data):
        result = overlap_check(balanced_data, "treatment", ["X1", "X2"])
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"propensity_score", "treatment"}
        assert len(result) == len(balanced_data)

    def test_propensity_scores_in_range(self, balanced_data):
        result = overlap_check(balanced_data, "treatment", ["X1", "X2"])
        assert result["propensity_score"].min() >= 0
        assert result["propensity_score"].max() <= 1

    def test_balanced_data_propensity_near_half(self, balanced_data):
        result = overlap_check(balanced_data, "treatment", ["X1", "X2"])
        mean_ps = result["propensity_score"].mean()
        # With balanced treatment, mean propensity should be near 0.5
        assert 0.3 < mean_ps < 0.7


class TestRefutationTest:
    def test_placebo_returns_dataframe(self, balanced_data):
        est = estimate_ate(balanced_data, "outcome", "treatment", ["X1", "X2"])
        result = refutation_test(
            est,
            balanced_data,
            "outcome",
            "treatment",
            ["X1", "X2"],
            method="placebo",
            n_simulations=5,
        )
        assert isinstance(result, pd.DataFrame)
        assert "simulation" in result.columns
        assert "ate" in result.columns
        assert "original_ate" in result.columns
        assert "test" in result.columns
        assert len(result) == 5

    def test_placebo_ate_near_zero(self, balanced_data):
        est = estimate_ate(balanced_data, "outcome", "treatment", ["X1", "X2"])
        result = refutation_test(
            est,
            balanced_data,
            "outcome",
            "treatment",
            ["X1", "X2"],
            method="placebo",
            n_simulations=10,
        )
        mean_placebo_ate = result["ate"].mean()
        # Placebo ATEs should be much smaller than real ATE (near 0)
        assert abs(mean_placebo_ate) < abs(
            est.ate
        ), f"Placebo ATE {mean_placebo_ate} should be smaller than real {est.ate}"

    def test_subset_returns_similar_ates(self, balanced_data):
        est = estimate_ate(balanced_data, "outcome", "treatment", ["X1", "X2"])
        result = refutation_test(
            est,
            balanced_data,
            "outcome",
            "treatment",
            ["X1", "X2"],
            method="subset",
            n_simulations=5,
        )
        assert len(result) == 5
        # Subset ATEs should be reasonably close to original
        for _, row in result.iterrows():
            assert abs(row["ate"] - row["original_ate"]) < 3.0

    def test_invalid_method_raises(self, balanced_data):
        est = estimate_ate(balanced_data, "outcome", "treatment", ["X1", "X2"])
        with pytest.raises(ValueError, match="Unknown refutation method"):
            refutation_test(
                est,
                balanced_data,
                "outcome",
                "treatment",
                ["X1", "X2"],
                method="bogus",
            )
