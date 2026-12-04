"""
Regression tests for chain-major slicing bias in posterior/predictive sampling.

``trace.posterior[param].values.flatten()`` arranges samples in chain-major
order (all of chain 0's draws first, then chain 1's, ...). Slicing the first
``n_samples`` entries therefore draws exclusively from the earliest chain(s)
whenever ``n_samples <= draws_per_chain`` -- silently discarding every other
chain and understating predictive uncertainty.

``py_bayes/utils/__init__.py``'s ``posterior_sample_indices()`` exists
specifically to fix this (random, not positional, subsampling). It was
originally wired up only inside ``pymc_linear_reg.py``'s ``predict()``.
This file constructs a synthetic 2-chain ``ArviZ`` ``InferenceData`` with
badly-separated (unmixed) chains -- mirroring the bug report's own repro --
and asserts that ``PymcHierarchicalEngine``, ``PymcPoissonEngine``, and
``PymcLogisticEngine`` draw samples from BOTH chains, not just chain 0.

Uses hand-built ``InferenceData`` instead of a real MCMC fit so the test is
fast and deterministic (no ``pytest.mark.slow``).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

try:
    import pymc as pm  # noqa: F401
    import arviz as az

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_hardhat.blueprint import MoldedData
from py_parsnip.model_spec import ModelFit

pytestmark = pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC/ArviZ not installed")


N_DRAWS = 100  # per chain; 2 chains => 200 total, all well above n_samples below
N_SAMPLES = 50  # < N_DRAWS, so a naive [:n_samples] slice hits only chain 0


def _two_chain_trace(**pinned_vars):
    """Build an InferenceData where chain 0 and chain 1 are pinned to different
    constants for every variable in ``pinned_vars`` (name -> (chain0_value, chain1_value)).
    """
    posterior = {}
    for name, (chain0_value, chain1_value) in pinned_vars.items():
        chain0 = np.full(N_DRAWS, chain0_value)
        chain1 = np.full(N_DRAWS, chain1_value)
        posterior[name] = np.stack([chain0, chain1], axis=0)  # (chain, draw)
    return az.from_dict(posterior=posterior)


class TestPymcLogisticChainMixing:
    """PymcLogisticEngine.predict(type='posterior') must sample all chains."""

    def test_posterior_samples_include_both_chains(self):
        from py_bayes.engines.pymc_logistic import PymcLogisticEngine

        trace = _two_chain_trace(Intercept=(-5.0, 5.0))
        # Single dummy feature with beta pinned at 0 in both chains so the
        # feature has no effect -- isolates the intercept's chain-major bias.
        trace.posterior["beta"] = trace.posterior["Intercept"].copy(deep=True) * 0.0
        trace.posterior["beta"] = trace.posterior["beta"].expand_dims(beta_dim_0=1, axis=-1)

        fit = ModelFit(
            spec=SimpleNamespace(args={}),
            fit_data={
                "posterior_samples": trace,
                "feature_names": ["x1"],
                "prior_coefs_dict": False,
                "_predict_kwargs": {"n_samples": N_SAMPLES},
            },
            blueprint=None,
        )
        molded = MoldedData(outcomes=None, predictors=pd.DataFrame({"x1": [0.0]}), blueprint=None)

        out = PymcLogisticEngine().predict(fit, molded, type="posterior")
        vals = out.iloc[0].values

        low = 1 / (1 + np.exp(5))  # sigmoid(-5), chain 0
        high = 1 / (1 + np.exp(-5))  # sigmoid(+5), chain 1

        n_low = np.sum(np.isclose(vals, low, atol=1e-6))
        n_high = np.sum(np.isclose(vals, high, atol=1e-6))

        assert n_low > 0, "chain 0 (Intercept=-5) is entirely missing from posterior samples"
        assert n_high > 0, (
            "chain 1 (Intercept=+5) is entirely missing from posterior samples -- "
            "predict() is drawing exclusively from chain 0 (chain-major slicing bias)"
        )
        assert n_low + n_high == len(vals)


class TestPymcPoissonChainMixing:
    """PymcPoissonEngine.predict() must sample all chains for 'posterior' and 'predictive'."""

    def _build_fit_and_molded(self):
        trace = _two_chain_trace(Intercept=(0.0, 3.0))
        trace.posterior["beta"] = trace.posterior["Intercept"].copy(deep=True) * 0.0
        trace.posterior["beta"] = trace.posterior["beta"].expand_dims(beta_dim_0=1, axis=-1)

        fit = ModelFit(
            spec=SimpleNamespace(args={}),
            fit_data={
                "posterior_samples": trace,
                "feature_names": ["x1"],
                "prior_coefs_dict": False,
                "_predict_kwargs": {"n_samples": N_SAMPLES},
            },
            blueprint=None,
        )
        molded = MoldedData(outcomes=None, predictors=pd.DataFrame({"x1": [0.0]}), blueprint=None)
        return fit, molded

    def test_posterior_samples_include_both_chains(self):
        from py_bayes.engines.pymc_poisson import PymcPoissonEngine

        fit, molded = self._build_fit_and_molded()
        out = PymcPoissonEngine().predict(fit, molded, type="posterior")
        vals = out.iloc[0].values

        low = np.exp(0.0)  # expected count under chain 0 (Intercept=0)
        high = np.exp(3.0)  # expected count under chain 1 (Intercept=3)

        n_low = np.sum(np.isclose(vals, low, atol=1e-6))
        n_high = np.sum(np.isclose(vals, high, atol=1e-6))

        assert n_low > 0, "chain 0 (Intercept=0) is entirely missing from posterior samples"
        assert n_high > 0, (
            "chain 1 (Intercept=3) is entirely missing from posterior samples -- "
            "predict() is drawing exclusively from chain 0 (chain-major slicing bias)"
        )
        assert n_low + n_high == len(vals)

    def test_predictive_samples_include_both_chains(self):
        from py_bayes.engines.pymc_poisson import PymcPoissonEngine

        fit, molded = self._build_fit_and_molded()
        out = PymcPoissonEngine().predict(fit, molded, type="predictive")
        vals = out.iloc[0].values

        # Poisson noise is added on top of lambda=1 (chain 0) vs lambda=20 (chain 1),
        # so use a threshold that cleanly separates the two regimes rather than
        # exact equality.
        n_low_regime = np.sum(vals <= 5)
        n_high_regime = np.sum(vals >= 10)

        assert n_low_regime > 0, "chain 0 (lambda=1) is entirely missing from predictive samples"
        assert n_high_regime > 0, (
            "chain 1 (lambda=20) is entirely missing from predictive samples -- "
            "predict() is drawing exclusively from chain 0 (chain-major slicing bias)"
        )


class TestPymcHierarchicalChainMixing:
    """PymcHierarchicalEngine.predict() must sample all chains for 'posterior' and 'predictive'."""

    def _build_fit_and_molded(self):
        trace = _two_chain_trace(alpha=(-5.0, 5.0), sigma=(0.01, 0.01))

        fit = ModelFit(
            spec=SimpleNamespace(args={}),
            fit_data={
                "posterior_samples": trace,
                "feature_names": [],
                "group_varying_intercept": False,
                "group_varying_slopes": [],
                "group_col": "group",
                "group_mapping": {"A": 0, "B": 1},
                "_predict_kwargs": {"n_samples": N_SAMPLES},
            },
            blueprint=None,
        )
        molded = MoldedData(outcomes=None, predictors=pd.DataFrame(index=[0]), blueprint=None)
        prediction_data = pd.DataFrame({"group": ["A"]})
        return fit, molded, prediction_data

    def test_posterior_samples_include_both_chains(self):
        from py_bayes.engines.pymc_hierarchical import PymcHierarchicalEngine

        fit, molded, prediction_data = self._build_fit_and_molded()
        out = PymcHierarchicalEngine().predict(
            fit, molded, type="posterior", prediction_data=prediction_data
        )
        vals = out.iloc[0].values

        n_low = np.sum(np.isclose(vals, -5.0, atol=1e-8))
        n_high = np.sum(np.isclose(vals, 5.0, atol=1e-8))

        assert n_low > 0, "chain 0 (alpha=-5) is entirely missing from posterior samples"
        assert n_high > 0, (
            "chain 1 (alpha=+5) is entirely missing from posterior samples -- "
            "predict() is drawing exclusively from chain 0 (chain-major slicing bias)"
        )
        assert n_low + n_high == len(vals)

    def test_predictive_samples_include_both_chains(self):
        from py_bayes.engines.pymc_hierarchical import PymcHierarchicalEngine

        fit, molded, prediction_data = self._build_fit_and_molded()
        out = PymcHierarchicalEngine().predict(
            fit, molded, type="predictive", prediction_data=prediction_data
        )
        vals = out.iloc[0].values

        # sigma is tiny (0.01), so the added Gaussian error term barely
        # perturbs the -5 / +5 regimes -- a sign split cleanly separates them.
        n_low_regime = np.sum(vals < 0)
        n_high_regime = np.sum(vals > 0)

        assert n_low_regime > 0, "chain 0 (alpha=-5) is entirely missing from predictive samples"
        assert n_high_regime > 0, (
            "chain 1 (alpha=+5) is entirely missing from predictive samples -- "
            "predict() is drawing exclusively from chain 0 (chain-major slicing bias)"
        )
