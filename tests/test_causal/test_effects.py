"""
Tests for estimate_ate() and estimate_cate() high-level functions.
"""

import numpy as np
import pandas as pd
import pytest

from py_causal.effects import estimate_ate, estimate_cate
from py_causal.meta_learners import CausalEstimate


@pytest.fixture
def synthetic_data():
    """Synthetic data: Y = 3*T + 2*X1 + X2 + noise, true ATE=3."""
    rng = np.random.default_rng(42)
    n = 800
    X1 = rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n)
    T = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    noise = rng.normal(0, 0.5, n)
    Y = 3.0 * T + 2.0 * X1 + X2 + noise
    return pd.DataFrame(
        {
            "outcome": Y,
            "treatment": T,
            "X1": X1,
            "X2": X2,
        }
    )


@pytest.fixture
def covariates():
    return ["X1", "X2"]


class TestEstimateATE:
    def test_returns_causal_estimate(self, synthetic_data, covariates):
        result = estimate_ate(synthetic_data, "outcome", "treatment", covariates)
        assert isinstance(result, CausalEstimate)

    def test_t_learner(self, synthetic_data, covariates):
        result = estimate_ate(
            synthetic_data, "outcome", "treatment", covariates, method="t-learner"
        )
        assert 1.5 < result.ate < 4.5
        assert result.method == "t-learner"
        assert len(result.cate) == len(synthetic_data)

    def test_s_learner(self, synthetic_data, covariates):
        result = estimate_ate(
            synthetic_data, "outcome", "treatment", covariates, method="s-learner"
        )
        assert 1.0 < result.ate < 5.0
        assert result.method == "s-learner"

    def test_x_learner(self, synthetic_data, covariates):
        result = estimate_ate(
            synthetic_data, "outcome", "treatment", covariates, method="x-learner"
        )
        assert 1.5 < result.ate < 4.5
        assert result.method == "x-learner"

    def test_confidence_interval(self, synthetic_data, covariates):
        result = estimate_ate(synthetic_data, "outcome", "treatment", covariates)
        lower, upper = result.ate_ci
        assert lower < upper
        assert lower < result.ate < upper

    def test_diagnostics(self, synthetic_data, covariates):
        result = estimate_ate(synthetic_data, "outcome", "treatment", covariates)
        diag = result.diagnostics
        assert "n_obs" in diag
        assert "n_treated" in diag
        assert "n_control" in diag
        assert "cate_std" in diag
        assert diag["n_obs"] == len(synthetic_data)
        assert diag["n_treated"] + diag["n_control"] == diag["n_obs"]

    def test_invalid_method(self, synthetic_data, covariates):
        with pytest.raises(ValueError, match="Unknown method"):
            estimate_ate(synthetic_data, "outcome", "treatment", covariates, method="bogus")

    def test_custom_base_model(self, synthetic_data, covariates):
        from sklearn.linear_model import Ridge

        result = estimate_ate(
            synthetic_data,
            "outcome",
            "treatment",
            covariates,
            method="t-learner",
            base_model=Ridge(alpha=1.0),
        )
        assert isinstance(result, CausalEstimate)
        # Linear model on linear DGP should recover well
        assert 2.0 < result.ate < 4.0

    def test_causal_forest_requires_econml(self, synthetic_data, covariates):
        """causal_forest method requires econml; skip if installed, error if not."""
        try:
            import econml  # noqa: F401

            result = estimate_ate(
                synthetic_data,
                "outcome",
                "treatment",
                covariates,
                method="causal_forest",
            )
            assert isinstance(result, CausalEstimate)
        except ImportError:
            with pytest.raises(ImportError, match="econml"):
                estimate_ate(
                    synthetic_data,
                    "outcome",
                    "treatment",
                    covariates,
                    method="causal_forest",
                )


class TestEstimateCATE:
    def test_returns_same_as_ate(self, synthetic_data, covariates):
        """estimate_cate is a convenience wrapper around estimate_ate."""
        result = estimate_cate(synthetic_data, "outcome", "treatment", covariates)
        assert isinstance(result, CausalEstimate)
        assert len(result.cate) == len(synthetic_data)
        assert result.method == "t-learner"

    def test_cate_array_shape(self, synthetic_data, covariates):
        result = estimate_cate(synthetic_data, "outcome", "treatment", covariates)
        assert result.cate.shape == (len(synthetic_data),)


class TestNonBinaryTreatment:
    """Regression test for silently dropping out-of-{0,1} treatment rows.

    Previously estimate_ate()/estimate_cate() performed no validation on the
    treatment column: TLearner/XLearner masked on treatment==1/treatment==0,
    silently excluding any 3rd-arm row from both training arms while still
    predicting a CATE for it via learner.predict(data) on the full,
    unfiltered data -- and diagnostics['n_obs'] reported the full row count
    as though every row had informed the fit.
    """

    @pytest.fixture
    def three_arm_data(self):
        rng = np.random.default_rng(3)
        n = 300
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        treatment = rng.integers(0, 3, n)  # arms 0, 1, 2 -- not binary
        noise = rng.normal(0, 0.5, n)
        y = 2.0 + 1.5 * x1 - 0.5 * x2 + 3.0 * treatment + noise
        return pd.DataFrame({"y": y, "treatment": treatment, "x1": x1, "x2": x2})

    @pytest.mark.parametrize("method", ["t-learner", "s-learner", "x-learner", "r-learner"])
    def test_estimate_ate_raises_on_non_binary_treatment(self, three_arm_data, method):
        with pytest.raises(ValueError, match="binary 0/1"):
            estimate_ate(three_arm_data, "y", "treatment", ["x1", "x2"], method=method)

    def test_estimate_cate_raises_on_non_binary_treatment(self, three_arm_data):
        with pytest.raises(ValueError, match="binary 0/1"):
            estimate_cate(three_arm_data, "y", "treatment", ["x1", "x2"], method="t-learner")

    def test_continuous_dose_raises(self, covariates, synthetic_data):
        """A continuous dose column (not just an extra discrete arm) must also raise."""
        data = synthetic_data.copy()
        data["treatment"] = data["treatment"].astype(float) + np.random.default_rng(1).uniform(
            0, 0.1, len(data)
        )
        with pytest.raises(ValueError, match="binary 0/1"):
            estimate_ate(data, "outcome", "treatment", covariates)


class TestNoTreatmentEffect:
    def test_zero_effect(self):
        """When there is no treatment effect, ATE should be close to 0."""
        rng = np.random.default_rng(99)
        n = 800
        X1 = rng.normal(0, 1, n)
        T = rng.choice([0, 1], size=n, p=[0.5, 0.5])
        noise = rng.normal(0, 0.5, n)
        Y = 2.0 * X1 + noise  # No treatment effect
        data = pd.DataFrame({"outcome": Y, "treatment": T, "X1": X1})

        result = estimate_ate(data, "outcome", "treatment", ["X1"])
        # ATE should be approximately 0 (within noise)
        assert abs(result.ate) < 1.5, f"ATE {result.ate} should be near 0"
