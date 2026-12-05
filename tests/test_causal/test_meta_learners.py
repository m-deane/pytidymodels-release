"""
Tests for meta-learners (T-Learner, S-Learner, X-Learner).

Uses synthetic data with a known treatment effect to validate that
learners can recover the effect direction and approximate magnitude.
"""

import numpy as np
import pandas as pd
import pytest

from py_causal.meta_learners import (
    CausalEstimate,
    TLearner,
    SLearner,
    XLearner,
)


@pytest.fixture
def synthetic_data():
    """Synthetic data with known treatment effect.

    Y = 3*T + 2*X1 + X2 + noise
    True ATE = 3.0
    """
    rng = np.random.default_rng(42)
    n = 1000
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


class TestTLearner:
    def test_fit_predict(self, synthetic_data, covariates):
        learner = TLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        assert len(cate) == len(synthetic_data)
        assert isinstance(cate, np.ndarray)

    def test_recovers_positive_ate(self, synthetic_data, covariates):
        learner = TLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        ate = np.mean(cate)
        # True ATE = 3.0; should be in [1.5, 4.5] range
        assert 1.5 < ate < 4.5, f"ATE {ate} not in expected range"

    def test_custom_base_model(self, synthetic_data, covariates):
        from sklearn.ensemble import RandomForestRegressor

        learner = TLearner(base_model=RandomForestRegressor(n_estimators=50, random_state=42))
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        assert len(cate) == len(synthetic_data)
        assert np.mean(cate) > 0  # Treatment effect is positive

    def test_predict_before_fit_raises(self, synthetic_data):
        learner = TLearner()
        with pytest.raises(RuntimeError, match="not been fitted"):
            learner.predict(synthetic_data)

    def test_predict_on_new_data(self, synthetic_data, covariates):
        learner = TLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        new_data = pd.DataFrame(
            {
                "X1": [0.0, 1.0, -1.0],
                "X2": [0.5, -0.5, 0.0],
            }
        )
        cate = learner.predict(new_data)
        assert len(cate) == 3


class TestSLearner:
    def test_fit_predict(self, synthetic_data, covariates):
        learner = SLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        assert len(cate) == len(synthetic_data)
        assert isinstance(cate, np.ndarray)

    def test_recovers_positive_ate(self, synthetic_data, covariates):
        learner = SLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        ate = np.mean(cate)
        # S-learner may be less precise, use wider range
        assert 1.0 < ate < 5.0, f"ATE {ate} not in expected range"

    def test_predict_before_fit_raises(self, synthetic_data):
        learner = SLearner()
        with pytest.raises(RuntimeError, match="not been fitted"):
            learner.predict(synthetic_data)


class TestXLearner:
    def test_fit_predict(self, synthetic_data, covariates):
        learner = XLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        assert len(cate) == len(synthetic_data)
        assert isinstance(cate, np.ndarray)

    def test_recovers_positive_ate(self, synthetic_data, covariates):
        learner = XLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        ate = np.mean(cate)
        assert 1.5 < ate < 4.5, f"ATE {ate} not in expected range"

    def test_predict_before_fit_raises(self, synthetic_data):
        learner = XLearner()
        with pytest.raises(RuntimeError, match="not been fitted"):
            learner.predict(synthetic_data)

    def test_predict_uses_kunzel_weighting(self):
        """predict() combines the CATE models as Kunzel et al. (2019) eq. 3
        with g(x) = e(x): e(x)*tau_0(x) + (1-e(x))*tau_1(x).

        tau_0 is fitted on the control units' imputed effects mu_1(X_0) - Y_0,
        which rely on the treated-arm model mu_1, so it gets weight e(x). An
        earlier version used the reverse, e*tau_1 + (1-e)*tau_0. The RMSE
        comparison lives in test_review_fix_xlearner_weights.py.
        """
        from sklearn.ensemble import GradientBoostingRegressor

        rng = np.random.default_rng(42)
        n = 1000
        x = rng.uniform(-1, 1, n)
        e_true = 1 / (1 + np.exp(-(-1.5 + 1.5 * x)))
        t = rng.binomial(1, e_true)
        y = np.sin(2 * x) + t * (1 + 0.5 * x) + rng.normal(0, 0.5, n)
        data = pd.DataFrame({"x": x, "t": t, "y": y})

        learner = XLearner(base_model=GradientBoostingRegressor(random_state=42))
        learner.fit(data, outcome="y", treatment="t", covariates=["x"])

        test_df = pd.DataFrame({"x": np.linspace(-0.9, 0.9, 7)})
        X = test_df[["x"]].values
        tau_1_pred = learner._tau_1.predict(X)
        tau_0_pred = learner._tau_0.predict(X)
        e = learner._propensity.predict_proba(X)[:, 1]
        assert not np.allclose(tau_0_pred, tau_1_pred)

        np.testing.assert_allclose(learner.predict(test_df), e * tau_0_pred + (1 - e) * tau_1_pred)


class TestCausalEstimate:
    def test_dataclass_fields(self):
        cate = np.array([1.0, 2.0, 3.0])
        est = CausalEstimate(
            ate=2.0,
            ate_ci=(1.5, 2.5),
            cate=cate,
            method="t-learner",
            diagnostics={"n_obs": 3},
        )
        assert est.ate == 2.0
        assert est.ate_ci == (1.5, 2.5)
        assert len(est.cate) == 3
        assert est.method == "t-learner"
        assert est.diagnostics["n_obs"] == 3


@pytest.fixture
def heterogeneous_data():
    """Synthetic data with a KNOWN heterogeneous treatment effect.

    tau(x) = 1 + 2*X1  (effect varies with X1)
    Y = tau(x)*T + X2 + noise; confounded treatment assignment via X1.
    """
    rng = np.random.default_rng(7)
    n = 2000
    X1 = rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n)
    # Confounded propensity: treatment more likely for high X1.
    p = 1.0 / (1.0 + np.exp(-(0.8 * X1)))
    T = (rng.uniform(size=n) < p).astype(int)
    tau = 1.0 + 2.0 * X1
    noise = rng.normal(0, 0.5, n)
    Y = tau * T + X2 + noise
    df = pd.DataFrame({"outcome": Y, "treatment": T, "X1": X1, "X2": X2})
    return df, tau


class TestRLearner:
    def test_fit_predict(self, synthetic_data, covariates):
        from py_causal.meta_learners import RLearner

        learner = RLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        cate = learner.predict(synthetic_data)
        assert len(cate) == len(synthetic_data)
        assert np.isfinite(cate).all()

    def test_recovers_constant_ate(self, synthetic_data, covariates):
        from py_causal.meta_learners import RLearner

        learner = RLearner()
        learner.fit(synthetic_data, "outcome", "treatment", covariates)
        ate = learner.predict(synthetic_data).mean()
        # True ATE = 3.0; orthogonal learner should be close.
        assert abs(ate - 3.0) < 0.6, f"R-Learner ATE {ate:.3f} far from 3.0"

    def test_recovers_heterogeneous_cate(self, heterogeneous_data, covariates):
        from py_causal.meta_learners import RLearner

        df, true_tau = heterogeneous_data
        learner = RLearner()
        learner.fit(df, "outcome", "treatment", covariates)
        cate = learner.predict(df)
        # CATE estimate should correlate strongly with the true heterogeneous effect.
        corr = np.corrcoef(cate, true_tau)[0, 1]
        assert corr > 0.6, f"R-Learner CATE correlation {corr:.3f} too low"

    def test_predict_before_fit_raises(self, synthetic_data):
        from py_causal.meta_learners import RLearner

        with pytest.raises(RuntimeError, match="not been fitted"):
            RLearner().predict(synthetic_data)

    def test_via_estimate_ate_dispatch(self, synthetic_data, covariates):
        from py_causal.effects import estimate_ate

        est = estimate_ate(
            synthetic_data, "outcome", "treatment", covariates, method="r-learner", n_bootstrap=0
        )
        assert abs(est.ate - 3.0) < 0.7
        assert est.method in ("r-learner", "RLearner") or "learner" in est.method.lower()


class TestNonBinaryTreatmentRaises:
    """Regression tests: a non-binary treatment column must raise, not silently
    drop out-of-{0,1} rows from training while still predicting on them.
    """

    @pytest.fixture
    def three_arm_data(self):
        """Three treatment arms (0, 1, 2) -- arm 2 has no place in a T/S/X/R-learner."""
        rng = np.random.default_rng(3)
        n = 300
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        T = rng.integers(0, 3, n)  # 0, 1, 2
        noise = rng.normal(0, 0.5, n)
        Y = 2.0 + 1.5 * X1 - 0.5 * X2 + 3.0 * T + noise
        return pd.DataFrame({"y": Y, "treatment": T, "x1": X1, "x2": X2})

    def test_t_learner_fit_raises(self, three_arm_data, covariates):
        learner = TLearner()
        with pytest.raises(ValueError, match="binary 0/1"):
            learner.fit(three_arm_data, "y", "treatment", ["x1", "x2"])

    def test_s_learner_fit_raises(self, three_arm_data):
        learner = SLearner()
        with pytest.raises(ValueError, match="binary 0/1"):
            learner.fit(three_arm_data, "y", "treatment", ["x1", "x2"])

    def test_x_learner_fit_raises(self, three_arm_data):
        learner = XLearner()
        with pytest.raises(ValueError, match="binary 0/1"):
            learner.fit(three_arm_data, "y", "treatment", ["x1", "x2"])

    def test_r_learner_fit_raises(self, three_arm_data):
        from py_causal.meta_learners import RLearner

        learner = RLearner()
        with pytest.raises(ValueError, match="binary 0/1"):
            learner.fit(three_arm_data, "y", "treatment", ["x1", "x2"])

    def test_single_arm_treatment_raises(self):
        """Binary-valued but only one level present -- no control (or no treated) arm."""
        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0],
                "treatment": [1, 1, 1, 1],
                "x1": [0.1, 0.2, 0.3, 0.4],
            }
        )
        learner = TLearner()
        with pytest.raises(ValueError, match="both 0 and 1"):
            learner.fit(data, "y", "treatment", ["x1"])
