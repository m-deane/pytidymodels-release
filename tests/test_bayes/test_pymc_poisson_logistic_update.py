"""
Tests for sequential/online Bayesian posterior updating on the poisson_bayes
and logistic_bayes PyMC engines.

Mirrors test_pymc_update.py's coverage for linear_reg's update() -- same
moment-matched-posterior-as-new-prior approach, adapted to each engine's own
likelihood (Poisson log-link / Bernoulli logit-link, neither has a separate
`sigma` parameter to moment-match).

Uses small synthetic datasets for fast MCMC sampling:
- N = 80 observations per batch
- chains = 2
- draws = 400
- tune = 300
"""

import pytest
import pandas as pd
import numpy as np

pytestmark = pytest.mark.slow

try:
    import pymc as pm
    import arviz as az

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_parsnip import poisson_bayes, logistic_bayes


def _poisson_batch(seed, n=80):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    y = rng.poisson(np.exp(log_lambda))
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _logistic_batch(seed, n=80):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    logit_p = 0.5 + 1.0 * x1 - 0.5 * x2
    p = 1 / (1 + np.exp(-logit_p))
    y = rng.binomial(1, p)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _poisson_spec():
    return poisson_bayes().set_engine(
        "pymc", chains=2, draws=400, tune=300, progressbar=False, random_seed=0
    )


def _logistic_spec():
    return logistic_bayes().set_engine(
        "pymc", chains=2, draws=400, tune=300, progressbar=False, random_seed=0
    )


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestPoissonBayesUpdate:
    def test_update_accumulates_observations(self):
        batch1, batch2 = _poisson_batch(1), _poisson_batch(2)
        fit1 = _poisson_spec().fit(batch1, "y ~ x1 + x2")
        assert fit1.fit_data["n_obs"] == len(batch1)
        assert fit1.fit_data["n_updates"] == 0

        fit2 = fit1.update(batch2)
        assert fit2.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert fit2.fit_data["n_updates"] == 1
        assert fit1.fit_data["n_obs"] == len(batch1)  # original unchanged

    def test_update_narrows_posterior_uncertainty(self):
        batch1, batch2 = _poisson_batch(1), _poisson_batch(2)
        fit1 = _poisson_spec().fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        std1 = fit1.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        std2 = fit2.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        assert np.all(std2["beta"].values < std1["beta"].values)

    def test_update_preserves_variable_names_predict_still_works(self):
        batch1, batch2 = _poisson_batch(1), _poisson_batch(2)
        fit1 = _poisson_spec().fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        preds = fit2.predict(batch2[["x1", "x2"]])
        assert len(preds) == len(batch2)

    def test_update_rejects_negative_outcomes(self):
        batch1 = _poisson_batch(1)
        fit1 = _poisson_spec().fit(batch1, "y ~ x1 + x2")
        bad_batch = batch1.copy()
        bad_batch["y"] = -1
        with pytest.raises(ValueError, match="non-negative"):
            fit1.update(bad_batch)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestLogisticBayesUpdate:
    def test_update_accumulates_observations(self):
        batch1, batch2 = _logistic_batch(1), _logistic_batch(2)
        fit1 = _logistic_spec().fit(batch1, "y ~ x1 + x2")
        assert fit1.fit_data["n_obs"] == len(batch1)
        assert fit1.fit_data["n_updates"] == 0

        fit2 = fit1.update(batch2)
        assert fit2.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert fit2.fit_data["n_updates"] == 1
        assert fit1.fit_data["n_obs"] == len(batch1)  # original unchanged

    def test_update_narrows_posterior_uncertainty(self):
        batch1, batch2 = _logistic_batch(1), _logistic_batch(2)
        fit1 = _logistic_spec().fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        std1 = fit1.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        std2 = fit2.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        assert np.all(std2["beta"].values < std1["beta"].values)

    def test_update_preserves_variable_names_predict_still_works(self):
        batch1, batch2 = _logistic_batch(1), _logistic_batch(2)
        fit1 = _logistic_spec().fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        preds = fit2.predict(batch2[["x1", "x2"]], type="prob")
        assert len(preds) == len(batch2)

    def test_update_rejects_non_binary_outcomes(self):
        batch1 = _logistic_batch(1)
        fit1 = _logistic_spec().fit(batch1, "y ~ x1 + x2")
        bad_batch = batch1.copy()
        bad_batch["y"] = 2
        with pytest.raises(ValueError, match="binary"):
            fit1.update(bad_batch)
