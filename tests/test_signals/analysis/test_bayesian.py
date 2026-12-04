"""Tests for py_signals.analysis.bayesian (Beta-Binomial posterior)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.bayesian import (
    BetaPosterior,
    CalibrationReport,
    HierarchicalPosterior,
    calibration_report,
    hierarchical_convergence_probability,
    posterior_convergence_probability,
)
from py_signals.core.cohort import Cohort
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_cohort(
    target_period: str,
    horizons: list[int],
    divergences: list[float],
) -> Cohort:
    """Build a minimal Cohort with specified horizon / divergence pairs."""
    base = pd.Timestamp("2024-01-01")
    rows = []
    for h, d in zip(horizons, divergences, strict=False):
        rows.append(
            {
                "observation_date": base + pd.DateOffset(months=6 - h),
                "relative_horizon": h,
                "divergence": d,
                "fundamental_value": 20.0 + d,
                "forward_value": 20.0,
                "settlement_value": 20.0,  # marks cohort as complete
            }
        )
    return Cohort(target_period, pd.DataFrame(rows))


def _build_panel(divergence_fn, n_cohorts: int = 10, seed: int = 0) -> DivergencePanel:
    """Helper: build a DivergencePanel where divergence_fn(h, noise) sets each row."""
    rows = []
    np.random.seed(seed)
    for i in range(n_cohorts):
        tp = f"202{i // 12 + 2}-{(i % 12) + 1:02d}"
        base_obs = pd.Timestamp("2020-01-01") + pd.DateOffset(months=i)
        for h in range(0, 7):
            obs_date = base_obs + pd.DateOffset(months=6 - h)
            noise = np.random.normal(0, 0.05)
            div = divergence_fn(h, noise)
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": tp,
                    "fundamental_value": 50.0 + div,
                    "forward_value": 50.0,
                    "divergence": div,
                    "relative_horizon": h,
                    "data_vintage": obs_date,
                    "settlement_value": 50.0 if h == 0 else float("nan"),
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.fixture
def converging_panel() -> DivergencePanel:
    """DivergencePanel with 10 complete cohorts that all converge at M+3."""
    # Divergence shrinks from ~5 at h=6 to ~0.5 at h=1 → |div_h1| < 0.5 * |div_h3|
    return _build_panel(lambda h, noise: 5.0 * (h / 6.0) + noise)


@pytest.fixture
def non_converging_panel() -> DivergencePanel:
    """DivergencePanel where divergence grows toward settlement (never converges)."""
    # Divergence grows as horizon decreases → |div_h1| > |div_h3| always
    return _build_panel(lambda h, noise: 1.0 + (6 - h) * 1.5 + noise, seed=1)


# ---------------------------------------------------------------------------
# BetaPosterior unit tests
# ---------------------------------------------------------------------------


class TestBetaPosterior:
    def test_mean_uniform_prior(self):
        """Beta(1,1) = Uniform → mean = 0.5."""
        p = BetaPosterior(alpha=1.0, beta_param=1.0, n_observations=0, horizon=3)
        assert p.mean == pytest.approx(0.5)

    def test_mean_after_all_successes(self):
        """10 successes, 0 failures → mean = (1+10)/(1+10+1+0) = 11/12."""
        p = BetaPosterior(alpha=11.0, beta_param=1.0, n_observations=10, horizon=3)
        assert p.mean == pytest.approx(11.0 / 12.0)

    def test_mode_defined_when_both_params_above_one(self):
        p = BetaPosterior(alpha=3.0, beta_param=2.0, n_observations=5, horizon=3)
        assert p.mode == pytest.approx((3 - 1) / (3 + 2 - 2))

    def test_mode_none_when_alpha_le_one(self):
        p = BetaPosterior(alpha=1.0, beta_param=3.0, n_observations=5, horizon=3)
        assert p.mode is None

    def test_mode_none_when_beta_le_one(self):
        p = BetaPosterior(alpha=3.0, beta_param=1.0, n_observations=5, horizon=3)
        assert p.mode is None

    def test_variance_positive(self):
        p = BetaPosterior(alpha=5.0, beta_param=5.0, n_observations=10, horizon=3)
        assert p.variance > 0

    def test_credible_interval_valid(self):
        """95% CI should be inside [0, 1] with lower < upper."""
        p = BetaPosterior(alpha=6.0, beta_param=4.0, n_observations=10, horizon=3)
        lower, upper = p.credible_interval(0.95)
        assert 0.0 <= lower < upper <= 1.0

    def test_credible_interval_wider_for_less_data(self):
        """Less data → wider interval."""
        p_sparse = BetaPosterior(alpha=2.0, beta_param=2.0, n_observations=2, horizon=3)
        p_dense = BetaPosterior(alpha=11.0, beta_param=11.0, n_observations=20, horizon=3)
        sparse_lo, sparse_hi = p_sparse.credible_interval(0.95)
        dense_lo, dense_hi = p_dense.credible_interval(0.95)
        assert (sparse_hi - sparse_lo) > (dense_hi - dense_lo)

    def test_probability_above_half(self):
        """For symmetric Beta(5,5), P(p>0.5) = 0.5."""
        p = BetaPosterior(alpha=5.0, beta_param=5.0, n_observations=8, horizon=3)
        assert p.probability_above(0.5) == pytest.approx(0.5, abs=0.01)

    def test_probability_above_high_threshold(self):
        """P(p > 0.99) should be very small for a moderate posterior."""
        p = BetaPosterior(alpha=6.0, beta_param=4.0, n_observations=10, horizon=3)
        assert p.probability_above(0.99) < 0.05

    def test_to_dict_keys(self):
        p = BetaPosterior(alpha=3.0, beta_param=2.0, n_observations=4, horizon=3)
        d = p.to_dict()
        assert {
            "alpha",
            "beta_param",
            "n_observations",
            "horizon",
            "n_censored",
            "mean",
            "mode",
            "variance",
        } <= set(d)

    def test_repr(self):
        p = BetaPosterior(alpha=6.0, beta_param=4.0, n_observations=10, horizon=3)
        r = repr(p)
        assert "M+3" in r
        assert "n=10" in r


# ---------------------------------------------------------------------------
# posterior_convergence_probability tests
# ---------------------------------------------------------------------------


class TestPosteriorConvergenceProbability:
    def test_high_convergence_panel_posterior_mean_above_half(self, converging_panel):
        posterior = posterior_convergence_probability(converging_panel, horizon=3)
        assert posterior.mean > 0.5

    def test_non_converging_panel_posterior_mean_below_half(self, non_converging_panel):
        posterior = posterior_convergence_probability(non_converging_panel, horizon=3)
        assert posterior.mean < 0.5

    def test_returns_beta_posterior(self, converging_panel):
        result = posterior_convergence_probability(converging_panel, horizon=3)
        assert isinstance(result, BetaPosterior)

    def test_horizon_attribute(self, converging_panel):
        result = posterior_convergence_probability(converging_panel, horizon=4)
        assert result.horizon == 4

    def test_n_observations_correct(self, converging_panel):
        result = posterior_convergence_probability(converging_panel, horizon=3)
        assert result.n_observations >= 5

    def test_raises_insufficient_data_when_few_cohorts(self, converging_panel):
        with pytest.raises(InsufficientDataError):
            posterior_convergence_probability(converging_panel, horizon=3, min_observations=100)

    def test_raises_for_invalid_convergence_threshold(self, converging_panel):
        with pytest.raises(ValueError, match="threshold"):
            posterior_convergence_probability(
                converging_panel, horizon=3, convergence_threshold=0.0
            )

    def test_raises_for_threshold_above_one(self, converging_panel):
        with pytest.raises(ValueError, match="threshold"):
            posterior_convergence_probability(
                converging_panel, horizon=3, convergence_threshold=1.5
            )

    def test_relative_threshold_alias_overrides(self, converging_panel):
        weak = posterior_convergence_probability(
            converging_panel, horizon=3, relative_threshold=0.9
        )
        strong = posterior_convergence_probability(
            converging_panel, horizon=3, relative_threshold=0.1
        )
        assert weak.mean >= strong.mean

    def test_skips_cohorts_without_nearer_settlement_horizon(self):
        """Entry horizon with no nearer observation cannot score convergence."""
        rows = []
        for i in range(6):
            tp = f"2024-{i + 1:02d}"
            rows.append(
                {
                    "observation_date": pd.Timestamp("2024-01-01") + pd.DateOffset(months=i),
                    "target_period": tp,
                    "fundamental_value": 55.0,
                    "forward_value": 50.0,
                    "divergence": 5.0,
                    "relative_horizon": 3,
                    "data_vintage": pd.Timestamp("2024-01-01") + pd.DateOffset(months=i),
                    "settlement_value": 50.0,
                }
            )
        panel = DivergencePanel(pd.DataFrame(rows), validate=False)
        with pytest.raises(InsufficientDataError):
            posterior_convergence_probability(panel, horizon=3, min_observations=5)

    def test_nearer_horizon_proxy_is_censored(self):
        """A nearer-than-entry row that is not M+0 is not a settlement trial."""
        rows = []
        for i in range(6):
            tp = f"2024-{i + 1:02d}"
            base = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
            for h, div in ((3, 5.0), (1, 0.1)):
                rows.append(
                    {
                        "observation_date": base + pd.DateOffset(months=3 - h),
                        "target_period": tp,
                        "fundamental_value": 50.0 + div,
                        "forward_value": 50.0,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": base,
                        "settlement_value": 50.0 if h == 1 else float("nan"),
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows), validate=False)
        with pytest.raises(InsufficientDataError):
            posterior_convergence_probability(panel, horizon=3, min_observations=5)

    def test_near_zero_entry_is_censored(self):
        rows = []
        for i in range(6):
            tp = f"2024-{i + 1:02d}"
            base = pd.Timestamp("2024-01-01") + pd.DateOffset(months=i)
            for h, div in ((3, 0.0), (0, 0.0)):
                rows.append(
                    {
                        "observation_date": base + pd.DateOffset(months=3 - h),
                        "target_period": tp,
                        "fundamental_value": 50.0,
                        "forward_value": 50.0,
                        "divergence": div,
                        "relative_horizon": h,
                        "data_vintage": base,
                        "settlement_value": 50.0 if h == 0 else float("nan"),
                    }
                )
        panel = DivergencePanel(pd.DataFrame(rows), validate=False)
        with pytest.raises(InsufficientDataError):
            posterior_convergence_probability(panel, horizon=3, min_observations=5)

    def test_raises_for_invalid_prior_alpha(self, converging_panel):
        with pytest.raises(ValueError, match="prior_alpha"):
            posterior_convergence_probability(converging_panel, horizon=3, prior_alpha=0.0)

    def test_prior_alpha_beta_influence(self, converging_panel):
        """Stronger prior should pull estimate toward prior mean."""
        posterior_weak = posterior_convergence_probability(
            converging_panel, horizon=3, prior_alpha=1.0, prior_beta=1.0
        )
        posterior_strong_zero = posterior_convergence_probability(
            converging_panel, horizon=3, prior_alpha=1.0, prior_beta=1000.0
        )
        # Strong prior toward 0 should produce lower mean
        assert posterior_strong_zero.mean < posterior_weak.mean

    def test_alpha_beta_sum_to_prior_plus_data(self, converging_panel):
        """alpha + beta = prior_alpha + prior_beta + n_observations."""
        posterior = posterior_convergence_probability(
            converging_panel, horizon=3, prior_alpha=1.0, prior_beta=1.0
        )
        total = posterior.alpha + posterior.beta_param
        assert total == pytest.approx(2.0 + posterior.n_observations)

    def test_missing_horizon_skips_cohort(self, converging_panel):
        """Cohorts that lack data at the requested horizon are skipped, not errors."""
        result = posterior_convergence_probability(converging_panel, horizon=6)
        assert result.n_observations >= 1

    def test_exported_from_analysis_init(self):
        from py_signals.analysis import BetaPosterior as B
        from py_signals.analysis import posterior_convergence_probability as pcp

        assert B is BetaPosterior
        assert pcp is posterior_convergence_probability

    def test_exported_from_assessment_init(self):
        from py_signals.assessment import BetaPosterior as B
        from py_signals.assessment import posterior_convergence_probability as pcp

        assert B is BetaPosterior
        assert pcp is posterior_convergence_probability


# ---------------------------------------------------------------------------
# Hierarchical (partial-pooling) Beta-Binomial tests
# ---------------------------------------------------------------------------


def _naive_pooled_interval(successes, trials, coverage=0.95):
    """Reference naive-pooling Beta(1,1) interval over the flattened trials."""
    from scipy.stats import beta as scipy_beta

    k = float(np.sum(successes))
    n = float(np.sum(trials))
    a = 1.0 + k
    b = 1.0 + (n - k)
    tail = (1.0 - coverage) / 2.0
    lo = float(scipy_beta.ppf(tail, a, b))
    hi = float(scipy_beta.ppf(1.0 - tail, a, b))
    return lo, hi


class TestHierarchicalConvergenceProbability:
    def test_returns_hierarchical_posterior(self):
        succ = [1, 0, 1, 1, 0, 1]
        trials = [1, 1, 1, 1, 1, 1]
        result = hierarchical_convergence_probability(succ, trials, horizon=3)
        assert isinstance(result, HierarchicalPosterior)
        assert result.n_cohorts == 6
        assert result.horizon == 3
        assert len(result.cohort_posteriors) == 6
        assert all(isinstance(p, BetaPosterior) for p in result.cohort_posteriors)

    def test_population_mean_matches_pooled_rate(self):
        succ = [10, 5, 8, 2]
        trials = [10, 10, 10, 10]
        result = hierarchical_convergence_probability(succ, trials)
        pooled = np.sum(succ) / np.sum(trials)
        assert result.population_mean == pytest.approx(pooled, abs=0.02)

    def test_ci_wider_under_heterogeneous_cohorts(self):
        """Heterogeneous cohorts -> predictive CI wider than naive pooling."""
        pytest.importorskip("scipy")
        # Strongly heterogeneous: some cohorts always converge, others never.
        succ = [10, 10, 10, 10, 0, 0, 0, 0]
        trials = [10, 10, 10, 10, 10, 10, 10, 10]
        result = hierarchical_convergence_probability(succ, trials)
        h_lo, h_hi = result.credible_interval(0.95)
        n_lo, n_hi = _naive_pooled_interval(succ, trials, 0.95)
        assert (h_hi - h_lo) > (n_hi - n_lo)

    def test_ci_approx_equal_under_homogeneous_cohorts(self):
        """Homogeneous cohorts -> predictive CI ~= naive pooling interval.

        With no genuine between-cohort variance the only excess variance is
        method-of-moments sampling noise, so on AVERAGE over draws the
        hierarchical predictive interval should track the naive pooled interval
        closely (unlike the heterogeneous case, which inflates it severalfold).
        """
        pytest.importorskip("scipy")
        ratios = []
        for seed in range(30):
            rng = np.random.default_rng(seed)
            trials = [40] * 20
            succ = [int(rng.binomial(40, 0.5)) for _ in trials]
            result = hierarchical_convergence_probability(succ, trials)
            h_lo, h_hi = result.credible_interval(0.95)
            n_lo, n_hi = _naive_pooled_interval(succ, trials, 0.95)
            ratios.append((h_hi - h_lo) / (n_hi - n_lo))
        mean_ratio = float(np.mean(ratios))
        # Average width ratio near 1 (well below the >2x inflation under
        # heterogeneity); never collapses below the pooled width.
        assert 0.9 <= mean_ratio < 1.6

    def test_hyperparams_recovered_on_simulated_data(self):
        """Empirical-Bayes recovers a known population Beta(2, 2)."""
        pytest.importorskip("scipy")
        rng = np.random.default_rng(123)
        true_alpha, true_beta = 2.0, 2.0
        n_cohorts = 400
        trials_per = 30
        rates = rng.beta(true_alpha, true_beta, size=n_cohorts)
        succ = rng.binomial(trials_per, rates)
        trials = np.full(n_cohorts, trials_per)
        result = hierarchical_convergence_probability(succ, trials, method="mle")
        true_mean = true_alpha / (true_alpha + true_beta)
        true_conc = true_alpha + true_beta
        assert result.population_mean == pytest.approx(true_mean, abs=0.05)
        # Concentration recovered to the right order of magnitude.
        assert 0.4 * true_conc < result.concentration < 3.0 * true_conc

    def test_moments_and_mle_agree_with_enough_data(self):
        pytest.importorskip("scipy")
        rng = np.random.default_rng(5)
        rates = rng.beta(3.0, 5.0, size=300)
        trials = np.full(300, 25)
        succ = rng.binomial(25, rates)
        r_mom = hierarchical_convergence_probability(succ, trials, method="moments")
        r_mle = hierarchical_convergence_probability(succ, trials, method="mle")
        assert r_mom.population_mean == pytest.approx(r_mle.population_mean, abs=0.05)

    def test_per_cohort_shrinkage_toward_population(self):
        """A small-n extreme cohort is shrunk toward the population mean."""
        # 19 moderate cohorts + 1 extreme single-trial cohort.
        succ = [5] * 19 + [1]
        trials = [10] * 19 + [1]
        result = hierarchical_convergence_probability(succ, trials)
        extreme = result.cohort_posteriors[-1]
        # Raw rate is 1.0 but the shrunken posterior mean is pulled well below it.
        assert extreme.mean < 0.95

    def test_multiple_trials_per_cohort_supported(self):
        succ = [3, 7, 5]
        trials = [10, 10, 10]
        result = hierarchical_convergence_probability(succ, trials)
        assert result.total_trials == 30
        assert result.n_cohorts == 3

    def test_cohort_labels_attached(self):
        result = hierarchical_convergence_probability(
            [1, 0, 1], [1, 1, 1], cohort_labels=["a", "b", "c"]
        )
        assert result.cohort_labels == ["a", "b", "c"]

    def test_default_cohort_labels(self):
        result = hierarchical_convergence_probability([1, 0, 1], [1, 1, 1])
        assert result.cohort_labels == ["cohort_0", "cohort_1", "cohort_2"]

    def test_raises_insufficient_cohorts(self):
        with pytest.raises(InsufficientDataError):
            hierarchical_convergence_probability([1], [1])

    def test_raises_on_length_mismatch(self):
        with pytest.raises(ConfigurationError):
            hierarchical_convergence_probability([1, 0], [1, 1, 1])

    def test_raises_on_zero_trials(self):
        with pytest.raises(ConfigurationError):
            hierarchical_convergence_probability([0, 0], [0, 1])

    def test_raises_on_success_exceeds_trials(self):
        with pytest.raises(ConfigurationError):
            hierarchical_convergence_probability([2, 0], [1, 1])

    def test_raises_on_invalid_method(self):
        with pytest.raises(ValueError, match="method"):
            hierarchical_convergence_probability([1, 0], [1, 1], method="bogus")

    def test_raises_on_label_length_mismatch(self):
        with pytest.raises(ConfigurationError):
            hierarchical_convergence_probability([1, 0, 1], [1, 1, 1], cohort_labels=["a", "b"])

    def test_to_dict_and_repr(self):
        result = hierarchical_convergence_probability([1, 0, 1, 1], [1, 1, 1, 1])
        d = result.to_dict()
        assert {
            "alpha",
            "beta_param",
            "population_mean",
            "concentration",
            "cohort_posteriors",
        } <= set(d)
        assert "HierarchicalPosterior" in repr(result)

    def test_credible_interval_within_unit_interval(self):
        pytest.importorskip("scipy")
        result = hierarchical_convergence_probability([1, 0, 1, 0, 1], [1, 1, 1, 1, 1])
        lo, hi = result.credible_interval(0.90)
        assert 0.0 <= lo < hi <= 1.0

    def test_single_trial_moments_warns_and_keeps_wide_ci(self):
        """All n_j=1 under moments must not collapse CI below the pooled width."""
        pytest.importorskip("scipy")
        succ = [1, 0, 1, 0, 1, 0, 1, 0]
        trials = [1] * 8
        with pytest.warns(UserWarning, match="n_j=1"):
            result = hierarchical_convergence_probability(succ, trials, method="moments")
        h_lo, h_hi = result.credible_interval(0.95)
        n_lo, n_hi = _naive_pooled_interval(succ, trials, 0.95)
        assert (h_hi - h_lo) >= (n_hi - n_lo) - 1e-12
        assert result.concentration == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# calibration_report tests
# ---------------------------------------------------------------------------


class TestCalibrationReport:
    def test_perfect_calibration_ece_near_zero(self):
        """Outcomes drawn at the predicted rate -> ECE ~= 0 with enough data."""
        rng = np.random.default_rng(0)
        probs = np.repeat([0.05, 0.25, 0.5, 0.75, 0.95], 4000)
        outcomes = (rng.random(probs.size) < probs).astype(int)
        report = calibration_report(probs, outcomes, n_bins=10)
        assert report.expected_calibration_error < 0.03
        assert 0.0 <= report.brier_score <= 1.0

    def test_perfectly_calibrated_constant_bins(self):
        """Deterministic perfectly-calibrated bins -> ECE exactly ~0."""
        # In a bin centred at 0.2, exactly 20% positive; at 0.8, exactly 80%.
        probs = np.array([0.2] * 10 + [0.8] * 10)
        outcomes = np.array(
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] + [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]  # 20% of the 0.2 bin
        )  # 80% of the 0.8 bin
        report = calibration_report(probs, outcomes, n_bins=10)
        assert report.expected_calibration_error == pytest.approx(0.0, abs=1e-9)

    def test_miscalibrated_has_high_ece(self):
        """Confident-but-wrong forecaster -> large ECE."""
        probs = np.array([0.95] * 100)
        outcomes = np.zeros(100, dtype=int)  # never happens
        report = calibration_report(probs, outcomes, n_bins=10)
        assert report.expected_calibration_error > 0.5
        assert report.brier_score == pytest.approx(0.95**2, abs=1e-9)

    def test_brier_score_perfect_predictions(self):
        probs = np.array([0.0, 1.0, 0.0, 1.0])
        outcomes = np.array([0, 1, 0, 1])
        report = calibration_report(probs, outcomes, n_bins=5)
        assert report.brier_score == pytest.approx(0.0)
        assert report.expected_calibration_error == pytest.approx(0.0)

    def test_bin_counts_sum_to_n(self):
        rng = np.random.default_rng(1)
        probs = rng.random(250)
        outcomes = rng.integers(0, 2, size=250)
        report = calibration_report(probs, outcomes, n_bins=10)
        assert int(report.bin_counts.sum()) == 250
        assert report.n_observations == 250

    def test_bin_edges_length(self):
        report = calibration_report([0.1, 0.9], [0, 1], n_bins=10)
        assert len(report.bin_edges) == 11

    def test_quantile_strategy(self):
        rng = np.random.default_rng(2)
        probs = rng.random(200)
        outcomes = (rng.random(200) < probs).astype(int)
        report = calibration_report(probs, outcomes, n_bins=5, strategy="quantile")
        assert report.strategy == "quantile"
        assert int(report.bin_counts.sum()) == 200

    def test_to_frame_columns(self):
        report = calibration_report([0.1, 0.5, 0.9], [0, 1, 1], n_bins=5)
        df = report.to_frame()
        assert {
            "bin_lower",
            "bin_upper",
            "mean_predicted",
            "empirical_frequency",
            "count",
        } <= set(df.columns)

    def test_to_dict_and_repr(self):
        report = calibration_report([0.2, 0.8], [0, 1], n_bins=4)
        d = report.to_dict()
        assert {"brier_score", "expected_calibration_error", "bin_edges"} <= set(d)
        assert "CalibrationReport" in repr(report)

    def test_raises_on_length_mismatch(self):
        with pytest.raises(ConfigurationError):
            calibration_report([0.1, 0.2], [0, 1, 1])

    def test_raises_on_empty(self):
        with pytest.raises(InsufficientDataError):
            calibration_report([], [])

    def test_raises_on_out_of_range_probs(self):
        with pytest.raises(ConfigurationError):
            calibration_report([0.1, 1.5], [0, 1])

    def test_raises_on_non_binary_outcomes(self):
        with pytest.raises(ConfigurationError):
            calibration_report([0.1, 0.5], [0, 2])

    def test_raises_on_invalid_n_bins(self):
        with pytest.raises(ConfigurationError):
            calibration_report([0.1, 0.5], [0, 1], n_bins=0)

    def test_raises_on_invalid_strategy(self):
        with pytest.raises(ValueError, match="strategy"):
            calibration_report([0.1, 0.5], [0, 1], strategy="bogus")

    def test_returns_calibration_report_type(self):
        report = calibration_report([0.3, 0.7], [0, 1])
        assert isinstance(report, CalibrationReport)
