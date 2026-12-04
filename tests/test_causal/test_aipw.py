"""
Tests for the doubly-robust AIPW ATE estimator (py_causal.aipw) and the
overlap_plot() diagnostic.

The core correctness test uses a known-ATE synthetic data-generating process:
a confounded treatment assignment (so naive difference-in-means is biased) with
a constant true ATE. AIPW should recover the true ATE within tolerance because
it is doubly robust.
"""

import numpy as np
import pandas as pd
import pytest

from py_causal import aipw_ate, AIPWEstimate, overlap_plot
from py_causal.aipw import aipw_ate as aipw_ate_direct

TRUE_ATE = 3.0


def _make_confounded_dgp(n=2000, seed=0, true_ate=TRUE_ATE):
    """Confounded DGP with a constant, known ATE.

    Treatment probability depends on X1, X2 (confounding), and the outcome
    depends on the same covariates plus a constant treatment effect, so a naive
    mean difference is biased but AIPW (correctly adjusting for X) is not.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    # Confounded assignment: more likely treated when x1, x2 large.
    logits = 0.8 * x1 + 0.6 * x2 - 0.3 * x3
    p = 1.0 / (1.0 + np.exp(-logits))
    t = rng.binomial(1, p)
    # Outcome: confounders drive Y, treatment adds a constant true_ate.
    y = 2.0 * x1 + 1.5 * x2 - x3 + true_ate * t + rng.normal(0, 1.0, n)
    return pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def confounded_data():
    return _make_confounded_dgp()


class TestAIPWRecovery:
    def test_returns_aipw_estimate(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"])
        assert isinstance(est, AIPWEstimate)

    def test_recovers_known_ate_within_tolerance(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"], random_state=0)
        assert abs(est.ate - TRUE_ATE) < 0.3, f"AIPW ATE={est.ate}, expected ~{TRUE_ATE}"

    def test_ci_covers_truth(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"], random_state=0)
        lo, hi = est.ate_ci
        assert lo < TRUE_ATE < hi, f"CI ({lo}, {hi}) does not cover true ATE {TRUE_ATE}"

    def test_naive_diff_in_means_is_biased(self, confounded_data):
        """Sanity check: the DGP is genuinely confounded (naive estimate biased)."""
        d = confounded_data
        naive = d.loc[d["t"] == 1, "y"].mean() - d.loc[d["t"] == 0, "y"].mean()
        # Naive estimate should be noticeably off from the true ATE.
        assert abs(naive - TRUE_ATE) > 0.5, f"naive={naive} unexpectedly close to truth"

    def test_double_robustness_misspecified_outcome(self, confounded_data):
        """A linear outcome model still recovers the ATE here (both nuisances ~OK)."""
        from py_parsnip import linear_reg

        est = aipw_ate(
            confounded_data,
            "y",
            "t",
            ["x1", "x2", "x3"],
            outcome_model=linear_reg(),
            random_state=0,
        )
        assert abs(est.ate - TRUE_ATE) < 0.3, f"parsnip-outcome AIPW ATE={est.ate}"

    def test_std_error_and_pvalue_finite(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"])
        assert np.isfinite(est.std_error) and est.std_error > 0
        assert np.isfinite(est.p_value)
        assert 0.0 <= est.p_value <= 1.0
        # Strong, real effect → significant.
        assert est.p_value < 0.01

    def test_influence_function_mean_equals_ate(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"])
        assert est.influence_values.shape[0] == est.n_used
        assert abs(float(np.mean(est.influence_values)) - est.ate) < 1e-9

    def test_sandwich_se_matches_influence_variance(self, confounded_data):
        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"])
        expected = float(np.sqrt(np.var(est.influence_values, ddof=1) / est.n_used))
        assert abs(est.std_error - expected) < 1e-9

    def test_no_cross_fit_path(self, confounded_data):
        est = aipw_ate(
            confounded_data, "y", "t", ["x1", "x2", "x3"], cross_fit=False, random_state=0
        )
        assert est.diagnostics["cross_fit"] is False
        assert abs(est.ate - TRUE_ATE) < 0.4

    def test_sklearn_outcome_model(self, confounded_data):
        from sklearn.linear_model import LinearRegression

        est = aipw_ate(
            confounded_data,
            "y",
            "t",
            ["x1", "x2", "x3"],
            outcome_model=LinearRegression(),
            random_state=0,
        )
        assert abs(est.ate - TRUE_ATE) < 0.3
        assert est.diagnostics["outcome_model"] == "LinearRegression"


class TestTrimming:
    def test_extreme_propensity_trimming_drops_rows(self):
        """Strong overlap violation → some rows fall outside [0.01, 0.99]."""
        rng = np.random.default_rng(1)
        n = 1500
        x = rng.normal(0, 1, n)
        # Near-deterministic assignment creates extreme propensities.
        logits = 6.0 * x
        p = 1.0 / (1.0 + np.exp(-logits))
        t = rng.binomial(1, p)
        y = 1.5 * x + TRUE_ATE * t + rng.normal(0, 1.0, n)
        data = pd.DataFrame({"y": y, "t": t, "x": x})

        est = aipw_ate(data, "y", "t", ["x"], random_state=0)
        assert est.n_trimmed > 0, "expected extreme-propensity rows to be trimmed"
        assert est.n_used + est.n_trimmed == len(data)
        # Retained propensity scores must lie within the trimming window.
        assert est.propensity_scores.min() >= 0.01 - 1e-9
        assert est.propensity_scores.max() <= 0.99 + 1e-9

    def test_custom_trim_bounds_trim_more(self):
        data = _make_confounded_dgp(n=1500, seed=2)
        loose = aipw_ate(data, "y", "t", ["x1", "x2", "x3"], trim_lower=0.01, trim_upper=0.99)
        tight = aipw_ate(data, "y", "t", ["x1", "x2", "x3"], trim_lower=0.2, trim_upper=0.8)
        assert tight.n_trimmed >= loose.n_trimmed

    def test_all_trimmed_raises(self):
        data = _make_confounded_dgp(n=400, seed=3)
        # Impossible window → everything trimmed.
        with pytest.raises(ValueError, match="trimmed"):
            aipw_ate(data, "y", "t", ["x1", "x2", "x3"], trim_lower=0.499, trim_upper=0.5)

    def test_invalid_trim_bounds_raise(self, confounded_data):
        with pytest.raises(ValueError, match="trim_lower"):
            aipw_ate(confounded_data, "y", "t", ["x1"], trim_lower=0.9, trim_upper=0.1)


class TestValidation:
    def test_non_binary_treatment_raises(self, confounded_data):
        d = confounded_data.copy()
        d.loc[d.index[:5], "t"] = 2
        with pytest.raises(ValueError, match="binary 0/1"):
            aipw_ate(d, "y", "t", ["x1", "x2", "x3"])

    def test_missing_column_raises(self, confounded_data):
        with pytest.raises(ValueError, match="not found"):
            aipw_ate(confounded_data, "y", "t", ["x1", "nope"])

    def test_single_arm_treatment_raises(self, confounded_data):
        d = confounded_data.copy()
        d["t"] = 1
        with pytest.raises(ValueError, match="both 0 and 1"):
            aipw_ate(d, "y", "t", ["x1", "x2", "x3"])

    def test_direct_import_path(self):
        assert aipw_ate is aipw_ate_direct


class TestOverlapPlot:
    def test_from_raw_data(self, confounded_data):
        import plotly.graph_objects as go

        fig = overlap_plot(confounded_data, treatment="t", covariates=["x1", "x2", "x3"])
        assert isinstance(fig, go.Figure)
        # Treated + control traces.
        assert len(fig.data) == 2

    def test_from_aipw_estimate(self, confounded_data):
        import plotly.graph_objects as go

        est = aipw_ate(confounded_data, "y", "t", ["x1", "x2", "x3"])
        fig = overlap_plot(est)
        assert isinstance(fig, go.Figure)

    def test_from_propensity_dataframe(self, confounded_data):
        import plotly.graph_objects as go

        from py_causal.diagnostics import overlap_check

        prop = overlap_check(confounded_data, "t", ["x1", "x2", "x3"])
        fig = overlap_plot(prop)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2

    def test_raw_data_missing_args_raises(self, confounded_data):
        with pytest.raises(ValueError, match="treatment"):
            overlap_plot(confounded_data)

    def test_bad_input_type_raises(self):
        with pytest.raises(TypeError, match="overlap_plot"):
            overlap_plot(12345)

    def test_aipw_estimate_treatment_labels_correct_after_trimming(self):
        """Regression test: the AIPWEstimate input path must not mislabel every
        retained row as Control when aipw_ate()'s default-on propensity trimming
        has dropped rows (making len(data) != len(propensity_scores)).

        Previously ``_resolve_overlap_inputs()`` tried to align ``data[treatment]``
        to the (post-trimming) propensity scores by comparing lengths; whenever
        trimming had occurred (the normal case) the lengths differed and it fell
        back to ``t = np.zeros(len(scores))`` — fabricating a treatment=0 label
        for every retained row, including obviously-treated ones near
        propensity 1.0.
        """
        from py_causal.diagnostics import _resolve_overlap_inputs

        rng = np.random.default_rng(7)
        n = 300
        x1 = rng.normal(0, 1, n)
        # Steep function of x1 so default trim_lower=0.01/trim_upper=0.99 trims a
        # meaningful number of rows (mirrors the reported repro).
        logits = 8.0 * x1
        p = 1.0 / (1.0 + np.exp(-logits))
        t = rng.binomial(1, p)
        y = 2.0 * x1 + TRUE_ATE * t + rng.normal(0, 1.0, n)
        data = pd.DataFrame({"y": y, "t": t, "x1": x1})

        est = aipw_ate(data, "y", "t", ["x1"], random_state=0)
        assert est.n_trimmed > 0, "test setup must actually trigger trimming"
        assert len(data) != len(est.propensity_scores)

        scores, t_resolved = _resolve_overlap_inputs(est, data, "t", None, 1.0)

        # The old bug labelled every retained row as Control (t == 0).
        assert not (t_resolved == 0).all()
        # Recovered labels must match the ground-truth retained treatment array.
        assert np.array_equal(t_resolved, est.treatment_used)
        # Rows with very high propensity should be predominantly treated, not
        # dumped into "Control" as the bug did.
        high_p = scores > 0.9
        assert high_p.sum() > 0
        assert t_resolved[high_p].mean() > 0.5

        import plotly.graph_objects as go

        fig = overlap_plot(est, data, treatment="t")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2  # both Treated and Control traces present
