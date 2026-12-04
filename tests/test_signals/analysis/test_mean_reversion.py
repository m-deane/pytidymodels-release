"""
Tests for py_signals.analysis.mean_reversion — AR(1)/OU half-life diagnostic.

All randomness is seeded via np.random.default_rng for determinism.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.mean_reversion import (
    HalfLifeEstimate,
    estimate_half_life,
    half_life_by_target,
)
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def _simulate_ar1(
    phi: float,
    n: int,
    *,
    mu: float = 0.0,
    sigma: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Simulate a stationary AR(1): x_t = mu + phi*(x_{t-1}-mu) + sigma*eps."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    x = np.empty(n, dtype=float)
    x[0] = mu
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + sigma * eps[t]
    return x


def _expected_half_life(phi: float, dt: float = 1.0) -> float:
    return -np.log(2.0) / np.log(phi) * dt


# ---------------------------------------------------------------------------
# Point estimate accuracy
# ---------------------------------------------------------------------------


class TestPointEstimate:
    def test_phi_half_recovers_half_life_one(self):
        """phi=0.5, dt=1 -> half_life ~= 1.0, recovered within bootstrap CI."""
        x = _simulate_ar1(0.5, 2000, seed=1)
        est = estimate_half_life(x, rng=7)
        assert est.is_mean_reverting is True
        assert est.half_life == pytest.approx(1.0, abs=0.15)
        # Truth (1.0) is bracketed by the bootstrap CI.
        assert est.ci is not None
        lo, hi = est.ci
        assert lo <= 1.0 <= hi

    def test_phi_point_nine_half_life(self):
        """phi~=0.9 -> half_life ~= 6.58."""
        x = _simulate_ar1(0.9, 4000, seed=2)
        est = estimate_half_life(x, rng=11)
        truth = _expected_half_life(0.9)
        assert truth == pytest.approx(6.5788, abs=1e-3)
        assert est.half_life == pytest.approx(truth, rel=0.15)
        assert est.is_mean_reverting is True

    def test_phi_recovered_near_truth(self):
        x = _simulate_ar1(0.7, 3000, seed=3)
        est = estimate_half_life(x, ci=False)
        assert est.phi == pytest.approx(0.7, abs=0.05)

    def test_long_run_mean_recovered(self):
        x = _simulate_ar1(0.6, 3000, mu=5.0, seed=4)
        est = estimate_half_life(x, ci=False)
        assert est.long_run_mean == pytest.approx(5.0, abs=0.5)

    def test_theta_consistent_with_phi(self):
        """OU speed theta = -ln(phi)/dt is consistent with reported phi."""
        x = _simulate_ar1(0.8, 2000, seed=5)
        est = estimate_half_life(x, method="ou", dt=1.0, ci=False)
        assert est.theta == pytest.approx(-np.log(est.phi), rel=1e-9)
        # half_life = ln(2)/theta.
        assert est.half_life == pytest.approx(np.log(2.0) / est.theta, rel=1e-9)


# ---------------------------------------------------------------------------
# Non-stationary / oscillatory edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_unit_root_not_mean_reverting(self):
        """phi >= 1 (unit root / explosive) -> half_life None, no error.

        A pure random-walk *sample* usually fits phi slightly below 1 (and is
        therefore reported as a very slow mean-reverter), which is the honest
        finite-sample answer.  To exercise the strict ``phi >= 1`` branch we use
        a unit-root series with a faint explosive nudge so the OLS estimate
        lands at/above 1.
        """
        n = 120
        x = np.empty(n)
        x[0] = 1.0
        rng = np.random.default_rng(20)
        for t in range(1, n):
            x[t] = 1.05 * x[t - 1] + 0.5 * rng.standard_normal()
        est = estimate_half_life(x, rng=20)
        assert est.phi >= 1.0
        assert est.is_mean_reverting is False
        assert est.half_life is None
        assert est.theta is None
        assert est.ci is None  # no CI when point estimate is None

    def test_near_unit_root_slow_reversion(self):
        """A random-walk sample fits phi just below 1 -> a very long half-life.

        This documents the honest finite-sample behaviour: there is no finite
        true half-life, and the diagnostic returns a large but finite estimate
        rather than fabricating a fast reversion.
        """
        rng = np.random.default_rng(23)
        x = np.cumsum(rng.standard_normal(500))  # random walk, phi ~ 1
        est = estimate_half_life(x, ci=False)
        assert est.phi < 1.0
        assert est.half_life is not None
        assert est.half_life > 30.0  # very slow reversion

    def test_explosive_not_mean_reverting(self):
        """phi > 1 (explosive) -> non-stationary, half_life None."""
        n = 60
        x = np.empty(n)
        x[0] = 1.0
        rng = np.random.default_rng(21)
        for t in range(1, n):
            x[t] = 1.05 * x[t - 1] + 0.01 * rng.standard_normal()
        est = estimate_half_life(x, ci=False)
        assert est.phi > 1.0
        assert est.is_mean_reverting is False
        assert est.half_life is None

    def test_oscillatory_negative_phi(self):
        """phi <= 0 (oscillatory) -> half_life None, not mean reverting."""
        x = _simulate_ar1(-0.5, 2000, seed=22)
        est = estimate_half_life(x, ci=False)
        assert est.phi < 0.0
        assert est.is_mean_reverting is False
        assert est.half_life is None
        assert est.theta is None


# ---------------------------------------------------------------------------
# Reproducibility & validation
# ---------------------------------------------------------------------------


class TestReproducibilityAndValidation:
    def test_reproducible_under_fixed_rng(self):
        x = _simulate_ar1(0.5, 1500, seed=30)
        a = estimate_half_life(x, rng=42)
        b = estimate_half_life(x, rng=42)
        assert a.ci == b.ci
        assert a.half_life == b.half_life

    def test_different_seeds_differ(self):
        x = _simulate_ar1(0.5, 1500, seed=30)
        a = estimate_half_life(x, rng=1)
        b = estimate_half_life(x, rng=2)
        # Point estimate identical (deterministic), CI differs with seed.
        assert a.half_life == b.half_life
        assert a.ci != b.ci

    def test_insufficient_data_raises(self):
        with pytest.raises(InsufficientDataError):
            estimate_half_life(np.array([1.0, 2.0, 3.0, 4.0]))

    def test_exactly_five_ok(self):
        est = estimate_half_life(np.array([1.0, 0.5, 0.25, 0.12, 0.06]), ci=False)
        assert isinstance(est, HalfLifeEstimate)
        assert est.n == 5

    def test_non_finite_raises(self):
        x = _simulate_ar1(0.5, 50, seed=31)
        x[10] = np.nan
        with pytest.raises(ConfigurationError):
            estimate_half_life(x)

    def test_bad_method_raises(self):
        x = _simulate_ar1(0.5, 50, seed=32)
        with pytest.raises(ConfigurationError):
            estimate_half_life(x, method="garch")

    def test_bad_dt_raises(self):
        x = _simulate_ar1(0.5, 50, seed=33)
        with pytest.raises(ConfigurationError):
            estimate_half_life(x, dt=0.0)

    def test_bad_alpha_raises(self):
        x = _simulate_ar1(0.5, 50, seed=34)
        with pytest.raises(ConfigurationError):
            estimate_half_life(x, alpha=1.5)

    def test_ci_brackets_truth_fixed_seed(self):
        """Default (basic/pivotal) CI brackets the true half-life at a fixed seed.

        The raw percentile interval under-covers because the half-life is
        downward-biased under block resampling; the default pivotal interval
        reflects that bias and restores coverage.  Verified here for phi=0.5
        (truth 1.0) and phi=0.9 (truth ~6.58).
        """
        x05 = _simulate_ar1(0.5, 2000, seed=40)
        e05 = estimate_half_life(x05, rng=99, n_resamples=2000)
        assert e05.ci_method == "basic"
        assert e05.ci is not None
        lo, hi = e05.ci
        assert lo <= _expected_half_life(0.5) <= hi

        x09 = _simulate_ar1(0.9, 4000, seed=41)
        e09 = estimate_half_life(x09, rng=99, n_resamples=2000)
        assert e09.ci is not None
        lo9, hi9 = e09.ci
        assert lo9 <= _expected_half_life(0.9) <= hi9

    def test_percentile_ci_method_available(self):
        """The raw percentile interval is selectable and ordered/positive."""
        x = _simulate_ar1(0.5, 2000, seed=44)
        est = estimate_half_life(x, rng=5, ci_method="percentile", n_resamples=1000)
        assert est.ci_method == "percentile"
        assert est.ci is not None
        lo, hi = est.ci
        assert 0.0 < lo <= hi

    def test_bad_ci_method_raises(self):
        x = _simulate_ar1(0.5, 50, seed=45)
        with pytest.raises(ConfigurationError):
            estimate_half_life(x, ci_method="bca")

    def test_ci_is_ordered_positive_interval(self):
        """The bootstrap CI is a finite, ordered, positive interval near truth.

        Percentile CIs are not guaranteed to bracket the point estimate (they
        are not centred on it), so we assert the weaker, always-true property:
        a positive, ordered interval in the neighbourhood of the half-life.
        """
        x = _simulate_ar1(0.5, 2000, seed=43)
        est = estimate_half_life(x, rng=5, n_resamples=1000)
        assert est.ci is not None
        lo, hi = est.ci
        assert 0.0 < lo <= hi
        assert np.isfinite(lo) and np.isfinite(hi)
        # The interval sits in the vicinity of the (true) half-life of 1.0.
        assert lo < 1.5 and hi > 0.5

    def test_ci_false_returns_none(self):
        x = _simulate_ar1(0.5, 500, seed=41)
        est = estimate_half_life(x, ci=False)
        assert est.ci is None

    def test_dt_scales_half_life(self):
        x = _simulate_ar1(0.5, 1500, seed=42)
        e1 = estimate_half_life(x, dt=1.0, ci=False)
        e2 = estimate_half_life(x, dt=2.0, ci=False)
        assert e2.half_life == pytest.approx(2.0 * e1.half_life, rel=1e-9)


# ---------------------------------------------------------------------------
# Panel convenience: half_life_by_target
# ---------------------------------------------------------------------------


def _make_panel(seed: int = 0) -> DivergencePanel:
    """Build a DivergencePanel with two mean-reverting target periods."""
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2024-01-01")
    for tp, phi in (("2025-03", 0.5), ("2025-06", 0.9)):
        x = 0.0
        n_obs = 60
        for i in range(n_obs):
            x = phi * x + float(rng.standard_normal())
            rows.append(
                {
                    "observation_date": base + pd.offsets.MonthBegin(i),
                    "target_period": tp,
                    "relative_horizon": max(1, n_obs - i),
                    "fundamental_value": x,
                    "forward_value": 0.0,
                    "divergence": x,
                    "data_vintage": base,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel.from_dataframe(pd.DataFrame(rows))


class TestHalfLifeByTarget:
    def test_returns_frame_with_expected_columns(self):
        panel = _make_panel(seed=1)
        out = half_life_by_target(panel, rng=0)
        assert isinstance(out, pd.DataFrame)
        for col in (
            "target_period",
            "n",
            "phi",
            "theta",
            "half_life",
            "ci_low",
            "ci_high",
            "long_run_mean",
            "sigma",
            "is_mean_reverting",
            "method",
        ):
            assert col in out.columns
        assert sorted(out["target_period"].tolist()) == ["2025-03", "2025-06"]

    def test_dict_mode(self):
        panel = _make_panel(seed=2)
        out = half_life_by_target(panel, rng=0, as_frame=False)
        assert isinstance(out, dict)
        assert set(out) == {"2025-03", "2025-06"}
        assert all(isinstance(v, HalfLifeEstimate) for v in out.values())

    def test_half_life_ordering_reflects_phi(self):
        """Higher phi (0.9) target should have a longer half-life than phi=0.5."""
        panel = _make_panel(seed=3)
        out = half_life_by_target(panel, rng=0, n_resamples=400)
        hl = out.set_index("target_period")["half_life"]
        assert hl["2025-06"] > hl["2025-03"]

    def test_does_not_mutate_panel(self):
        panel = _make_panel(seed=4)
        before = panel.to_dataframe()
        _ = half_life_by_target(panel, rng=0)
        after = panel.to_dataframe()
        pd.testing.assert_frame_equal(before, after)

    def test_reproducible_fixed_seed(self):
        panel = _make_panel(seed=5)
        a = half_life_by_target(panel, rng=123, n_resamples=300)
        b = half_life_by_target(panel, rng=123, n_resamples=300)
        pd.testing.assert_frame_equal(a, b)

    def test_bad_value_col_raises(self):
        panel = _make_panel(seed=6)
        with pytest.raises(ConfigurationError):
            half_life_by_target(panel, value_col="not_a_column")

    def test_no_qualifying_groups_raises(self):
        panel = _make_panel(seed=7)
        with pytest.raises(InsufficientDataError):
            half_life_by_target(panel, min_obs=1000)
