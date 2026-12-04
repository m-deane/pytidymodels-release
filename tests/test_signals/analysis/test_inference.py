"""
Tests for py_signals.analysis.inference — overlapping-aware inference toolkit.

All tests use np.random.default_rng(0) for determinism.
"""

from __future__ import annotations

import numpy as np
import pytest

from py_signals.analysis.inference import (
    auto_maxlags,
    block_bootstrap_ci,
    block_bootstrap_pvalue,
    effective_sample_size,
    hac_slope_test,
    stationary_block_bootstrap,
)
from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# auto_maxlags
# ---------------------------------------------------------------------------


class TestAutoMaxlags:
    def test_minimum_is_one(self):
        """Even with very small n the result is at least 1."""
        assert auto_maxlags(1) == 1
        # n=5 → floor(4*(5/100)^(2/9)) = floor(4*0.525) = 2, still >= 1
        assert auto_maxlags(5) >= 1
        assert auto_maxlags(10) >= 1

    def test_canonical_value_at_100(self):
        """n=100 should return 4 per the standard formula."""
        assert auto_maxlags(100) == 4

    def test_increases_with_n(self):
        """Larger samples should produce >= lags than smaller samples."""
        vals = [auto_maxlags(n) for n in [50, 100, 200, 500, 1000, 5000]]
        for a, b in zip(vals, vals[1:], strict=False):
            assert a <= b, f"Expected non-decreasing but got {vals}"

    def test_returns_int(self):
        assert isinstance(auto_maxlags(100), int)


# ---------------------------------------------------------------------------
# hac_slope_test
# ---------------------------------------------------------------------------


class TestHacSlopeTest:
    def test_insufficient_data_raises(self):
        with pytest.raises(InsufficientDataError):
            hac_slope_test(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    def test_single_observation_raises(self):
        with pytest.raises(InsufficientDataError):
            hac_slope_test(np.array([1.0]), np.array([1.0]))

    def test_return_keys(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(100)
        y = 0.5 * x + rng.standard_normal(100)
        result = hac_slope_test(x, y)
        for key in (
            "slope",
            "intercept",
            "hac_se",
            "t_stat",
            "p_value",
            "maxlags",
            "n",
        ):
            assert key in result, f"Missing key: {key}"

    def test_hac_se_ge_plain_ols_se_on_autocorrelated_series(self):
        """HAC SE must be >= plain OLS SE when residuals are positively autocorrelated.

        We construct a DGP where x is a running cumsum (strong positive
        autocorrelation in the scores x*u) and u is AR(1) with phi=0.95.
        In this regime the HAC covariance is reliably larger than the
        plain OLS covariance.
        """
        import statsmodels.api as sm

        rng = np.random.default_rng(3)
        n = 500
        phi = 0.95
        eps = rng.standard_normal(n)
        # Strongly autocorrelated regressor (cumulated random walk)
        x = np.cumsum(rng.standard_normal(n))
        # Strongly autocorrelated residuals
        u = np.zeros(n)
        for t in range(1, n):
            u[t] = phi * u[t - 1] + eps[t]

        y = 0.5 * x + u

        # HAC SE
        result = hac_slope_test(x, y)
        hac_se = result["hac_se"]

        # Plain OLS SE
        X = sm.add_constant(x)
        ols = sm.OLS(y, X).fit()
        plain_se = float(ols.bse[1])

        assert hac_se >= plain_se, (
            f"Expected HAC SE ({hac_se:.4f}) >= plain OLS SE ({plain_se:.4f}) "
            "for strongly autocorrelated scores."
        )

    def test_slope_close_to_true_value(self):
        """OLS slope estimate should be near the DGP slope."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(500)
        y = 2.0 * x + rng.standard_normal(500) * 0.5
        result = hac_slope_test(x, y)
        assert abs(result["slope"] - 2.0) < 0.2

    def test_custom_maxlags(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(80)
        y = x + rng.standard_normal(80)
        result = hac_slope_test(x, y, maxlags=3)
        assert result["maxlags"] == 3

    def test_n_matches_input_length(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(77)
        y = rng.standard_normal(77)
        result = hac_slope_test(x, y)
        assert result["n"] == 77

    def test_significant_slope_low_p(self):
        """A clear linear relationship should give p_value < 0.05."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(200)
        y = 3.0 * x + rng.standard_normal(200) * 0.3
        result = hac_slope_test(x, y)
        assert result["p_value"] < 0.05

    def test_no_relationship_high_p(self):
        """Pure noise regression should produce a high p-value most of the time."""
        rng = np.random.default_rng(7)
        x = rng.standard_normal(300)
        y = rng.standard_normal(300)
        result = hac_slope_test(x, y)
        # Not guaranteed to pass every seed but robust for seed=7
        assert result["p_value"] > 0.05

    def test_length_mismatch_raises(self):
        """x and y of different lengths must raise ConfigurationError."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(50)
        y = rng.standard_normal(40)
        with pytest.raises(ConfigurationError):
            hac_slope_test(x, y)

    def test_nan_in_input_raises(self):
        """Non-finite values in x or y must raise ConfigurationError, not silently NaN."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(50)
        y = rng.standard_normal(50)
        x_bad = x.copy()
        x_bad[10] = np.nan
        with pytest.raises(ConfigurationError):
            hac_slope_test(x_bad, y)
        y_bad = y.copy()
        y_bad[5] = np.inf
        with pytest.raises(ConfigurationError):
            hac_slope_test(x, y_bad)

    def test_constant_regressor_raises(self):
        """A zero-variance (constant) regressor has an unidentified slope.

        statsmodels' pinv would silently fabricate a slope from the
        rank-deficient design; we must reject this instead.
        """
        rng = np.random.default_rng(0)
        x = np.full(50, 3.0)
        y = rng.standard_normal(50)
        with pytest.raises(ConfigurationError):
            hac_slope_test(x, y)

    def test_negative_maxlags_raises(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(50)
        y = rng.standard_normal(50)
        with pytest.raises(ConfigurationError):
            hac_slope_test(x, y, maxlags=-1)


# ---------------------------------------------------------------------------
# stationary_block_bootstrap
# ---------------------------------------------------------------------------


class TestStationaryBlockBootstrap:
    def test_shape(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        boot = stationary_block_bootstrap(data, np.mean, n_resamples=500, rng=0)
        assert boot.shape == (500,)

    def test_insufficient_data_raises(self):
        with pytest.raises(InsufficientDataError):
            stationary_block_bootstrap(np.array([1.0]), np.mean)

    def test_reproducibility_same_seed(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        boot1 = stationary_block_bootstrap(data, np.mean, n_resamples=200, rng=42)
        boot2 = stationary_block_bootstrap(data, np.mean, n_resamples=200, rng=42)
        np.testing.assert_array_equal(boot1, boot2)

    def test_different_seeds_differ(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        boot1 = stationary_block_bootstrap(data, np.mean, n_resamples=200, rng=1)
        boot2 = stationary_block_bootstrap(data, np.mean, n_resamples=200, rng=2)
        assert not np.array_equal(boot1, boot2)

    def test_custom_block_length(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(100)
        boot = stationary_block_bootstrap(data, np.mean, n_resamples=300, block_length=5, rng=0)
        assert boot.shape == (300,)

    def test_rng_as_generator(self):
        data = np.arange(50, dtype=float)
        gen = np.random.default_rng(99)
        boot = stationary_block_bootstrap(data, np.mean, n_resamples=100, rng=gen)
        assert boot.shape == (100,)

    def test_bootstrap_mean_near_sample_mean(self):
        """Mean of bootstrap distribution should be close to the sample mean."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(500) + 3.0
        boot = stationary_block_bootstrap(data, np.mean, n_resamples=1000, rng=0)
        assert abs(np.mean(boot) - np.mean(data)) < 0.1

    def test_nan_in_data_raises(self):
        """Non-finite values must raise ConfigurationError, not propagate as NaN."""
        data = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        with pytest.raises(ConfigurationError):
            stationary_block_bootstrap(data, np.mean, n_resamples=10, rng=0)

    def test_nonpositive_block_length_raises(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(50)
        with pytest.raises(ConfigurationError):
            stationary_block_bootstrap(data, np.mean, block_length=0, rng=0)

    def test_zero_resamples_raises(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(50)
        with pytest.raises(ConfigurationError):
            stationary_block_bootstrap(data, np.mean, n_resamples=0, rng=0)


# ---------------------------------------------------------------------------
# block_bootstrap_ci
# ---------------------------------------------------------------------------


class TestBlockBootstrapCI:
    def test_ci_brackets_true_mean_at_nominal_coverage(self):
        """For a known Normal sample, the 95% CI should contain the true mean.

        Using a fixed seed makes this deterministic; at seed=0 with n=500 the
        CI reliably covers mu=1.0.
        """
        rng = np.random.default_rng(0)
        data = rng.standard_normal(500) + 1.0
        lo, hi = block_bootstrap_ci(data, np.mean, alpha=0.05, rng=0)
        assert lo < 1.0 < hi, f"True mean 1.0 not in CI [{lo:.4f}, {hi:.4f}]"

    def test_ci_ordering(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        lo, hi = block_bootstrap_ci(data, np.mean, alpha=0.05, rng=0)
        assert lo < hi

    def test_wider_ci_for_smaller_alpha(self):
        """90% CI should be narrower than 95% CI."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(300)
        lo95, hi95 = block_bootstrap_ci(data, np.mean, alpha=0.05, rng=0)
        lo90, hi90 = block_bootstrap_ci(data, np.mean, alpha=0.10, rng=0)
        assert (hi95 - lo95) >= (hi90 - lo90)

    def test_reproducibility(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        ci1 = block_bootstrap_ci(data, np.mean, rng=7)
        ci2 = block_bootstrap_ci(data, np.mean, rng=7)
        assert ci1 == ci2

    def test_invalid_alpha_raises(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(100)
        for bad_alpha in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ConfigurationError):
                block_bootstrap_ci(data, np.mean, alpha=bad_alpha, rng=0)


# ---------------------------------------------------------------------------
# block_bootstrap_pvalue
# ---------------------------------------------------------------------------


class TestBlockBootstrapPvalue:
    def test_pvalue_near_one_when_null_equals_sample_mean(self):
        """If null_value equals the sample mean, the two-sided p-value must be large."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(300) + 2.0
        sample_mean = float(np.mean(data))
        p = block_bootstrap_pvalue(data, np.mean, null_value=sample_mean, rng=0)
        assert p > 0.3, f"Expected large p-value when null==sample mean, got {p:.4f}"

    def test_pvalue_small_when_null_far_from_sample_mean(self):
        """If null is far from the data, the two-sided p-value should be small."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(400) + 5.0  # mean ~ 5, null = 0
        p = block_bootstrap_pvalue(data, np.mean, null_value=0.0, rng=0)
        assert p < 0.05, f"Expected small p-value, got {p:.4f}"

    def test_two_sided_returns_valid_probability(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        p = block_bootstrap_pvalue(data, np.mean, null_value=0.0, rng=0)
        assert 0.0 <= p <= 1.0

    def test_alternative_greater(self):
        """One-sided (greater) p-value when alternative is clearly supported."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(300) + 3.0
        p = block_bootstrap_pvalue(data, np.mean, null_value=0.0, alternative="greater", rng=0)
        assert p < 0.05

    def test_alternative_less(self):
        """One-sided (less) p-value when data mean << null."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(300) - 3.0
        p = block_bootstrap_pvalue(data, np.mean, null_value=0.0, alternative="less", rng=0)
        assert p < 0.05

    def test_reproducibility(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal(200)
        p1 = block_bootstrap_pvalue(data, np.mean, null_value=0.0, rng=99)
        p2 = block_bootstrap_pvalue(data, np.mean, null_value=0.0, rng=99)
        assert p1 == p2

    def test_invalid_alternative_raises(self):
        """Passing an unknown alternative should raise an informative error."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(100)
        with pytest.raises((ValueError, KeyError, Exception)):
            block_bootstrap_pvalue(
                data, np.mean, null_value=0.0, alternative="unknown", rng=0  # type: ignore[arg-type]
            )

    def test_pvalue_never_exactly_zero(self):
        """Even for a wildly separated null, p must respect the 1/(B+1) floor.

        A Monte-Carlo bootstrap p-value of exactly 0 is statistically
        improper: the observed statistic is itself a valid resampling outcome.
        """
        rng = np.random.default_rng(0)
        data = rng.standard_normal(400) + 8.0  # mean ~8, null = 0
        n_resamples = 2000
        floor = 1.0 / (n_resamples + 1)
        for alt in ("two-sided", "greater"):
            p = block_bootstrap_pvalue(
                data,
                np.mean,
                null_value=0.0,
                alternative=alt,
                n_resamples=n_resamples,
                rng=0,
            )
            assert p > 0.0, f"p-value was exactly 0 for alternative={alt}"
            assert p == pytest.approx(
                floor
            ), f"Expected the 1/(B+1) floor {floor:.6f}, got {p:.6f} for {alt}"

    def test_pvalue_min_floor_value(self):
        """The smallest returned p equals 1/(n_resamples + 1)."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal(300) - 9.0  # far below null on the 'less' side
        n_resamples = 500
        p = block_bootstrap_pvalue(
            data,
            np.mean,
            null_value=0.0,
            alternative="less",
            n_resamples=n_resamples,
            rng=0,
        )
        assert p == pytest.approx(1.0 / (n_resamples + 1))


class TestBlockBootstrapPvalueCalibration:
    def test_two_sided_calibration_under_null(self):
        """Under H0 (true mean == null) the rejection rate at 0.05 stays modest.

        Bootstrap percentile tests are mildly anti-conservative for small n;
        we only require it not to grossly over-reject (<= 0.12 here).
        """
        rng = np.random.default_rng(20240101)
        n_trials = 200
        rejects = 0
        for _ in range(n_trials):
            data = rng.standard_normal(80)  # true mean 0, null 0
            p = block_bootstrap_pvalue(
                data,
                np.mean,
                null_value=0.0,
                n_resamples=400,
                rng=int(rng.integers(1, 1_000_000_000)),
            )
            if p < 0.05:
                rejects += 1
        rate = rejects / n_trials
        assert rate <= 0.12, f"Two-sided rejection rate {rate:.3f} too high under H0"


# ---------------------------------------------------------------------------
# effective_sample_size
# ---------------------------------------------------------------------------


class TestEffectiveSampleSize:
    def test_basic_division(self):
        assert effective_sample_size(120, 12) == pytest.approx(10.0)
        assert effective_sample_size(500, 5) == pytest.approx(100.0)

    def test_block_length_one_returns_n(self):
        assert effective_sample_size(200, 1) == pytest.approx(200.0)

    def test_larger_block_length_smaller_ess(self):
        """Longer block length should reduce effective sample size."""
        assert effective_sample_size(300, 6) < effective_sample_size(300, 3)

    def test_returns_float(self):
        result = effective_sample_size(100, 7)
        assert isinstance(result, float)

    def test_zero_block_length_raises(self):
        """block_length=0 must raise ConfigurationError, not ZeroDivisionError."""
        with pytest.raises(ConfigurationError):
            effective_sample_size(100, 0)

    def test_negative_block_length_raises(self):
        with pytest.raises(ConfigurationError):
            effective_sample_size(100, -5)

    def test_negative_n_raises(self):
        with pytest.raises(ConfigurationError):
            effective_sample_size(-10, 5)
