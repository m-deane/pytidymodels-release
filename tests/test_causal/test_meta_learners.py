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
    _bootstrap_ate_ci,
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

    def test_predict_weights_by_local_propensity_support(self):
        """Regression test: propensity weighting must favor the submodel
        with local data support, not the one without it.

        DGP: e(x) = P(T=1|X) rises steeply from ~0 to ~1 across x in [0, 1],
        so treated units are essentially absent for x < 0.1 and control
        units are essentially absent for x > 0.9. tau_1 is trained only on
        treated X (well-supported/interpolated where e(x) is high); tau_0
        is trained only on control X (well-supported where e(x) is low).

        At x > 0.9 (e(x) ~= 1), tau_1's own prediction must dominate the
        combined output -- weighting the poorly-extrapolated tau_0 heavily
        there (the pre-fix bug: `e*tau_0 + (1-e)*tau_1`) selects exactly the
        wrong, badly-extrapolated submodel.
        """
        from sklearn.ensemble import GradientBoostingRegressor

        rng = np.random.default_rng(42)
        n = 3000
        x = rng.uniform(0, 1, n)
        e_true = 1 / (1 + np.exp(-25 * (x - 0.5)))
        t = rng.binomial(1, e_true)
        true_cate = 3 + 4 * np.sin(2 * np.pi * x)
        y0 = 2 * x + rng.normal(0, 0.5, n)
        y1 = y0 + true_cate
        y = np.where(t == 1, y1, y0)
        data = pd.DataFrame({"x": x, "t": t, "y": y})

        learner = XLearner(base_model=GradientBoostingRegressor(random_state=42))
        learner.fit(data, outcome="y", treatment="t", covariates=["x"])

        test_x = np.array([0.92, 0.95, 0.98])
        test_df = pd.DataFrame({"x": test_x})
        X = test_df[["x"]].values
        tau_1_pred = learner._tau_1.predict(X)
        tau_0_pred = learner._tau_0.predict(X)
        e = learner._propensity.predict_proba(X)[:, 1]
        assert (e > 0.95).all(), "test region must be treated-dominated"

        combined = learner.predict(test_df)

        # The combined estimate must track the well-supported tau_1, not the
        # badly-extrapolated tau_0, in this treated-dominated region: it
        # should sit much closer to tau_1_pred than to tau_0_pred.
        dist_to_tau_1 = np.abs(combined - tau_1_pred)
        dist_to_tau_0 = np.abs(combined - tau_0_pred)
        assert (dist_to_tau_1 < dist_to_tau_0).all()
        assert (dist_to_tau_1 < 0.05).all()

        truth = 3 + 4 * np.sin(2 * np.pi * test_x)
        assert (
            np.abs(combined - truth).max() < 1.0
        ), f"combined CATE {combined} too far from truth {truth}"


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


class TestBootstrapCI:
    def test_ci_contains_mean(self):
        rng = np.random.default_rng(123)
        values = rng.normal(5.0, 1.0, 500)
        ci = _bootstrap_ate_ci(values)
        assert ci[0] < 5.0 < ci[1]

    def test_ci_tuple(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ci = _bootstrap_ate_ci(values)
        assert isinstance(ci, tuple)
        assert len(ci) == 2
        assert ci[0] < ci[1]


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

        est = estimate_ate(synthetic_data, "outcome", "treatment", covariates, method="r-learner")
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
