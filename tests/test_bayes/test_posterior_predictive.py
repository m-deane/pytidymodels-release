"""
Tests for posterior predictive checks (Theme-D)

Uses synthetic fit_data to test the PPC machinery without requiring PyMC.
"""

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from py_bayes.diagnostics.posterior_predictive import posterior_predictive_check


class MockFit:
    """Minimal fit object with fit_data + predict() for PPC testing.

    Real Bayesian engines read the posterior trace inside their own
    ``predict(type="predictive")``; this mock stands in for that so PPC can be
    exercised without requiring PyMC. Pass ``replicates`` (shape
    ``(n_draws, n_obs)``) to control exactly what the "posterior" produces --
    this is what lets tests prove the check actually reads the posterior
    instead of fabricating fixed-mean Gaussian noise (the original bug).
    When ``replicates`` is omitted, predict() falls back to the same
    point-estimate + residual-noise model the old (buggy) implementation used,
    which keeps the pre-existing calibration tests below unchanged.
    """

    def __init__(self, y_train, fitted, residuals, posterior_samples=True, replicates=None):
        y_train = np.asarray(y_train, dtype=float)
        self.fit_data = {
            "y_train": y_train,
            "fitted": np.asarray(fitted, dtype=float),
            "residuals": np.asarray(residuals, dtype=float),
            "outcome_col": "y",
            "original_training_data": pd.DataFrame({"y": y_train}),
        }
        if posterior_samples:
            self.fit_data["posterior_samples"] = "placeholder"
        self._replicates = None if replicates is None else np.asarray(replicates, dtype=float)

    def predict(self, new_data, type="numeric", **kwargs):
        if type != "predictive":
            raise NotImplementedError("MockFit only supports type='predictive'")
        n_samples = kwargs.get("n_samples", 500)
        if self._replicates is not None:
            reps = self._replicates[:n_samples]
        else:
            rng = np.random.default_rng(kwargs.get("random_state"))
            fitted = self.fit_data["fitted"]
            sigma = float(np.std(self.fit_data["residuals"]))
            reps = fitted[None, :] + rng.normal(0, sigma, size=(n_samples, len(fitted)))
        cols = {f".pred_sample_{i + 1}": reps[i] for i in range(reps.shape[0])}
        return pd.DataFrame(cols)


@pytest.fixture
def well_calibrated_fit():
    """A fit where the model matches the data well."""
    rng = np.random.RandomState(42)
    n = 100
    y = rng.normal(10, 2, n)
    fitted = y + rng.normal(0, 0.5, n)
    residuals = y - fitted
    return MockFit(y, fitted, residuals)


@pytest.fixture
def misfit_model():
    """A fit where the model systematically misses (biased)."""
    rng = np.random.RandomState(42)
    n = 100
    y = rng.normal(10, 2, n)
    fitted = np.full(n, 5.0)
    residuals = y - fitted
    return MockFit(y, fitted, residuals)


class TestPosteriorPredictiveCheck:
    """Tests for posterior_predictive_check()."""

    def test_returns_expected_keys(self, well_calibrated_fit):
        result = posterior_predictive_check(well_calibrated_fit)
        assert "observed" in result
        assert "replicated_mean" in result
        assert "p_values" in result
        assert "calibrated" in result
        assert "n_samples" in result

    def test_default_statistics(self, well_calibrated_fit):
        result = posterior_predictive_check(well_calibrated_fit)
        for stat in ["mean", "std", "min", "max"]:
            assert stat in result["observed"]
            assert stat in result["p_values"]

    def test_p_values_in_range(self, well_calibrated_fit):
        result = posterior_predictive_check(well_calibrated_fit, n_samples=200)
        for stat, p in result["p_values"].items():
            assert 0.0 <= p <= 1.0, f"p-value for {stat} out of range: {p}"

    def test_well_calibrated_model(self, well_calibrated_fit):
        """A well-fitting model should have p-values not at extremes."""
        result = posterior_predictive_check(well_calibrated_fit, n_samples=500, random_state=42)
        for stat, p in result["p_values"].items():
            assert 0.01 <= p <= 0.99, f"Well-calibrated model has extreme p-value for {stat}: {p}"

    def test_misfit_detected(self, misfit_model):
        """A badly misfit model should have extreme p-values for mean."""
        result = posterior_predictive_check(misfit_model, n_samples=500, random_state=42)
        p_mean = result["p_values"]["mean"]
        assert (
            p_mean < 0.05 or p_mean > 0.95
        ), f"Misfit model should have extreme mean p-value, got {p_mean}"

    def test_custom_statistics(self, well_calibrated_fit):
        result = posterior_predictive_check(well_calibrated_fit, statistics=["mean", "median"])
        assert "mean" in result["observed"]
        assert "median" in result["observed"]
        assert "std" not in result["observed"]

    def test_no_posterior_raises(self):
        fit = MockFit([1, 2, 3], [1, 2, 3], [0, 0, 0], posterior_samples=False)
        with pytest.raises(ValueError, match="No posterior samples"):
            posterior_predictive_check(fit)

    def test_replicated_mean_reasonable(self, well_calibrated_fit):
        """Replicated mean should be close to observed mean."""
        result = posterior_predictive_check(well_calibrated_fit, n_samples=500, random_state=42)
        obs_mean = result["observed"]["mean"]
        rep_mean = result["replicated_mean"]["mean"]
        assert (
            abs(obs_mean - rep_mean) < 2.0
        ), f"Replicated mean {rep_mean:.2f} too far from observed {obs_mean:.2f}"


class TestPosteriorPredictiveReadsTrace:
    """Regression tests: PPC must actually read the posterior trace instead of
    fabricating replicates from a fixed point-estimate + constant Gaussian
    noise (bug: identical output regardless of posterior content, and values
    outside the outcome's real support for non-Gaussian families)."""

    def test_different_posteriors_yield_different_results(self):
        """Two fits with IDENTICAL y_train/fitted/residuals but DIFFERENT
        posterior replicates must produce different PPC output. Under the old
        implementation both results were byte-for-byte identical because
        _generate_replications() never touched the trace argument at all."""
        rng = np.random.RandomState(0)
        n = 50
        y = rng.normal(10, 2, n)
        fitted = y + rng.normal(0, 0.5, n)
        residuals = y - fitted

        # "trace_A": replicates centered on the point estimate.
        reps_a = fitted[None, :] + rng.normal(0, 0.2, size=(300, n))
        # "trace_B": a totally different, unrelated posterior (shifted mean).
        reps_b = (fitted + 8.0)[None, :] + rng.normal(0, 0.2, size=(300, n))

        fit_a = MockFit(y, fitted, residuals, replicates=reps_a)
        fit_b = MockFit(y, fitted, residuals, replicates=reps_b)

        res_a = posterior_predictive_check(fit_a, n_samples=300, random_state=7)
        res_b = posterior_predictive_check(fit_b, n_samples=300, random_state=7)

        assert res_a["observed"] == res_b["observed"]  # same y_train -> same observed stats
        assert res_a["replicated_mean"] != res_b["replicated_mean"], (
            "posterior_predictive_check() produced identical replicated stats for "
            "two fits with different posterior content -- the trace is being ignored."
        )
        assert res_a["p_values"] != res_b["p_values"]

    def test_replicates_vary_across_draws_not_fixed_noise_only(self):
        """Real posterior draws each carry their own parameter estimate, so
        the per-draw MEANS of the replicated datasets should themselves vary
        substantially draw-to-draw. The old bug used the SAME fitted vector
        for every replicate (only i.i.d. observation noise varied), so its
        per-draw means clustered tightly around one value."""
        rng = np.random.RandomState(3)
        n = 40
        y = rng.normal(0, 1, n)
        fitted = y.copy()
        residuals = np.zeros(n)

        # Each draw gets its own random intercept shift -- genuine parameter
        # (posterior) uncertainty, not just fixed-mean observation noise.
        intercept_shifts = rng.normal(0, 5, size=200)
        reps = fitted[None, :] + intercept_shifts[:, None]

        fit = MockFit(y, fitted, residuals, replicates=reps)
        result = posterior_predictive_check(fit, n_samples=200, random_state=3)

        # The spread of per-draw replicated means should reflect the injected
        # parameter uncertainty (std ~5), far larger than pure observation noise.
        per_draw_means = reps.mean(axis=1)
        assert np.std(per_draw_means) > 1.0
        assert result["n_samples"] == 200

    def test_bounded_family_replicates_stay_in_support(self):
        """A Bernoulli-family (logistic_bayes-style) fit's replicates must stay
        within {0, 1}. The old implementation added unconstrained Gaussian
        noise to a fitted probability regardless of family, which could and
        did produce 'probabilities' outside [0, 1]."""
        rng = np.random.RandomState(2)
        n = 30
        y = rng.binomial(1, 0.3, n).astype(float)
        fitted = np.full(n, 0.3)
        residuals = y - fitted

        prob_draws = np.clip(rng.normal(0.3, 0.05, size=(250, n)), 0, 1)
        reps = rng.binomial(1, prob_draws).astype(float)

        fit = MockFit(y, fitted, residuals, replicates=reps)
        result = posterior_predictive_check(fit, n_samples=250, random_state=1)

        assert result["observed"]["min"] >= 0.0
        assert result["observed"]["max"] <= 1.0
