"""
Tests for sequential/online Bayesian posterior updating (linear_reg / pymc engine).

``ModelFit.update(new_data)`` / ``WorkflowFit.update(new_data)`` let a fitted
Bayesian model absorb a new batch of data by moment-matching the CURRENT
posterior into new priors and running a fresh MCMC fit on just the new
batch, instead of a full batch refit over the ever-growing combined history.
This file covers the PyMC ``linear_reg`` engine; see
test_pymc_poisson_logistic_update.py and test_pymc_hierarchical_update.py
for the other 3 py_bayes engines. Non-Bayesian engines (e.g. sklearn) still
raise ``NotImplementedError``.

Uses small synthetic datasets for fast MCMC sampling:
- N = 60 observations per batch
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

from py_parsnip import linear_reg
from py_workflows import workflow


def _make_batch(seed, n=60):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 2.0 * x1 - 1.0 * x2 + rng.standard_normal(n) * 0.3
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def batch1():
    return _make_batch(seed=1)


@pytest.fixture
def batch2():
    return _make_batch(seed=2)


def _pymc_spec():
    return linear_reg().set_engine(
        "pymc", chains=2, draws=400, tune=300, progressbar=False, random_seed=0
    )


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestModelFitUpdate:
    def test_update_returns_new_modelfit_with_more_observations(self, batch1, batch2):
        spec = _pymc_spec()
        fit1 = spec.fit(batch1, "y ~ x1 + x2")
        assert fit1.fit_data["n_obs"] == len(batch1)
        assert fit1.fit_data["n_updates"] == 0

        fit2 = fit1.update(batch2)
        assert fit2.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert fit2.fit_data["n_obs_this_update"] == len(batch2)
        assert fit2.fit_data["n_updates"] == 1

        # Original fit must be left unchanged (returns a NEW ModelFit).
        assert fit1.fit_data["n_obs"] == len(batch1)
        assert fit1.fit_data["n_updates"] == 0

    def test_update_narrows_posterior_uncertainty(self, batch1, batch2):
        """More data -> tighter posterior (the core signal that the update
        is actually incorporating the new batch's information)."""
        spec = _pymc_spec()
        fit1 = spec.fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        std1 = fit1.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        std2 = fit2.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])

        assert np.all(std2["beta"].values < std1["beta"].values)
        assert float(std2["Intercept"].values) < float(std1["Intercept"].values)

    def test_update_tracks_full_batch_reference_fit(self, batch1, batch2):
        """The sequentially-updated posterior mean should be close to a
        single joint MCMC fit over the combined data (the ground truth this
        moment-matched approximation is trying to track)."""
        spec = _pymc_spec()
        fit1 = spec.fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        combined = pd.concat([batch1, batch2], ignore_index=True)
        fit_full = _pymc_spec().fit(combined, "y ~ x1 + x2")

        mean_seq = fit2.fit_data["posterior_samples"].posterior.mean(dim=["chain", "draw"])
        mean_full = fit_full.fit_data["posterior_samples"].posterior.mean(dim=["chain", "draw"])

        np.testing.assert_allclose(mean_seq["beta"].values, mean_full["beta"].values, atol=0.15)
        assert (
            abs(float(mean_seq["Intercept"].values) - float(mean_full["Intercept"].values)) < 0.15
        )

    def test_update_preserves_variable_names_predict_still_works(self, batch1, batch2):
        spec = _pymc_spec()
        fit1 = spec.fit(batch1, "y ~ x1 + x2")
        fit2 = fit1.update(batch2)

        preds = fit2.predict(batch2[["x1", "x2"]])
        assert len(preds) == len(batch2)
        assert ".pred" in preds.columns

    def test_update_resets_evaluation_data(self, batch1, batch2):
        spec = _pymc_spec()
        fit1 = spec.fit(batch1, "y ~ x1 + x2")
        fit1.evaluation_data["stale"] = "from before the update"

        fit2 = fit1.update(batch2)
        assert fit2.evaluation_data == {}

    def test_update_raises_not_implemented_for_unsupported_engine(self, batch1):
        spec = linear_reg().set_engine("sklearn").set_mode("regression")
        fit = spec.fit(batch1, "y ~ x1 + x2")
        with pytest.raises(NotImplementedError, match="Sequential updating is not supported"):
            fit.update(batch1)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestWorkflowFitUpdate:
    def test_workflow_update_end_to_end(self, batch1, batch2):
        spec = _pymc_spec()
        wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
        wf_fit1 = wf.fit(batch1)

        wf_fit2 = wf_fit1.update(batch2)
        assert wf_fit2.fit.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert wf_fit1.fit.fit_data["n_obs"] == len(batch1)  # original unchanged

        preds = wf_fit2.predict(batch2[["x1", "x2"]])
        assert len(preds) == len(batch2)

    def test_workflow_update_raises_for_unsupported_engine(self, batch1):
        spec = linear_reg().set_engine("sklearn").set_mode("regression")
        wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
        wf_fit = wf.fit(batch1)
        with pytest.raises(NotImplementedError):
            wf_fit.update(batch1)
