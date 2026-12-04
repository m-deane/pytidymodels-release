"""
Tests for sequential/online Bayesian posterior updating on the hierarchical
(pymc_hierarchical) engine -- the most involved of the 4 py_bayes engines,
since group-level effects mean an update batch may introduce brand-new
groups never seen in the original fit.

Design (see py_bayes/engines/pymc_hierarchical.py's update() docstring):
- Non-varying (fixed) parameters and `sigma`: moment-matched exactly like
  pymc_linear_reg's update().
- Group-varying parameters (alpha / group-varying slopes): each PREVIOUSLY
  SEEN group's own per-group posterior becomes that group's new prior
  directly; the shared HYPERPRIOR (mu_alpha/sigma_alpha, etc.) is ALSO
  moment-matched and used as the prior for any BRAND-NEW group in the
  update batch -- mirroring how a hierarchical model treats an unseen group
  at fit time (drawing from the population-level distribution).

Uses small synthetic datasets for fast MCMC sampling:
- 3-4 groups x 50 observations per batch
- chains = 2
- draws = 500
- tune = 500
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

from py_workflows import workflow
from py_parsnip import linear_reg

GROUP_EFFECTS = {"A": 2.0, "B": -1.0, "C": 0.5, "D": 3.0}


def _make_batch(seed, group_list, n_per_group=50):
    rng = np.random.default_rng(seed)
    frames = []
    for g in group_list:
        x1 = rng.standard_normal(n_per_group)
        y = GROUP_EFFECTS[g] + 1.5 * x1 + rng.standard_normal(n_per_group) * 0.3
        frames.append(pd.DataFrame({"group": g, "x1": x1, "y": y}))
    return pd.concat(frames, ignore_index=True)


def _hier_spec(**overrides):
    args = dict(chains=2, draws=500, tune=500, progressbar=False, random_seed=0)
    args.update(overrides)
    return linear_reg().set_engine("pymc_hierarchical", **args)


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestHierarchicalUpdateSameGroups:
    def test_update_accumulates_observations_and_keeps_group_count(self):
        batch1 = _make_batch(10, ["A", "B", "C"])
        batch2 = _make_batch(20, ["A", "B", "C"])

        wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
        wf_fit1 = wf.fit_global(batch1, group_col="group")
        assert wf_fit1.fit.fit_data["n_obs"] == len(batch1)
        assert wf_fit1.fit.fit_data["n_groups"] == 3
        assert wf_fit1.fit.fit_data["n_updates"] == 0

        wf_fit2 = wf_fit1.update(batch2)
        assert wf_fit2.fit.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert wf_fit2.fit.fit_data["n_groups"] == 3
        assert wf_fit2.fit.fit_data["n_new_groups_this_update"] == 0
        assert wf_fit2.fit.fit_data["n_updates"] == 1
        # Original fit left unchanged.
        assert wf_fit1.fit.fit_data["n_obs"] == len(batch1)

    def test_update_narrows_group_posterior_uncertainty(self):
        batch1 = _make_batch(10, ["A", "B", "C"])
        batch2 = _make_batch(20, ["A", "B", "C"])

        wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
        wf_fit1 = wf.fit_global(batch1, group_col="group")
        wf_fit2 = wf_fit1.update(batch2)

        std1 = wf_fit1.fit.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        std2 = wf_fit2.fit.fit_data["posterior_samples"].posterior.std(dim=["chain", "draw"])
        assert np.all(std2["alpha"].values < std1["alpha"].values)

    def test_update_predict_and_extract_outputs_still_work(self):
        batch1 = _make_batch(10, ["A", "B", "C"])
        batch2 = _make_batch(20, ["A", "B", "C"])

        wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
        wf_fit1 = wf.fit_global(batch1, group_col="group")
        wf_fit2 = wf_fit1.update(batch2)

        preds = wf_fit2.predict(batch2[["x1", "group"]])
        assert len(preds) == len(batch2)

        outputs, coefficients, stats = wf_fit2.fit.extract_outputs()
        assert len(outputs) == len(batch1) + len(batch2)
        assert not coefficients.empty
        assert not stats.empty


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
class TestHierarchicalUpdateNewGroup:
    def test_brand_new_group_is_added_and_estimated_sensibly(self):
        """The core claim: a group that never appeared in the original fit
        must (a) not crash update(), (b) be added to group_mapping/
        unique_groups, and (c) get a sensible estimate from its own new
        batch of data + the population-level hyperprior fallback."""
        batch1 = _make_batch(10, ["A", "B", "C"])
        batch2 = _make_batch(20, ["A", "B", "C", "D"])  # D is brand new

        wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
        wf_fit1 = wf.fit_global(batch1, group_col="group")
        assert wf_fit1.fit.fit_data["n_groups"] == 3

        wf_fit2 = wf_fit1.update(batch2)
        assert wf_fit2.fit.fit_data["n_obs"] == len(batch1) + len(batch2)
        assert wf_fit2.fit.fit_data["n_groups"] == 4
        assert wf_fit2.fit.fit_data["n_new_groups_this_update"] == 1
        assert wf_fit2.fit.fit_data["unique_groups"] == ["A", "B", "C", "D"]

        alpha_mean = (
            wf_fit2.fit.fit_data["posterior_samples"]
            .posterior["alpha"]
            .mean(dim=["chain", "draw"])
            .values
        )
        group_mapping = wf_fit2.fit.fit_data["group_mapping"]
        d_estimate = alpha_mean[group_mapping["D"]]
        # D's true intercept is 3.0; 50 obs + hyperprior fallback should get
        # reasonably close (loose tolerance -- this is a stochastic MCMC fit).
        assert abs(d_estimate - GROUP_EFFECTS["D"]) < 1.0

    def test_predict_works_for_the_new_group_after_update(self):
        batch1 = _make_batch(10, ["A", "B", "C"])
        batch2 = _make_batch(20, ["A", "B", "C", "D"])

        wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
        wf_fit1 = wf.fit_global(batch1, group_col="group")
        wf_fit2 = wf_fit1.update(batch2)

        new_group_rows = batch2[batch2["group"] == "D"][["x1", "group"]]
        preds = wf_fit2.predict(new_group_rows)
        assert len(preds) == len(new_group_rows)
        assert preds[".pred"].notna().all()


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_update_raises_without_original_training_data():
    """Hierarchical models require original_training_data (with the group
    column) for update(), same contract as fit()/fit_global()."""
    from py_bayes.engines.pymc_hierarchical import PymcHierarchicalEngine
    from py_hardhat import mold

    batch1 = _make_batch(10, ["A", "B", "C"])
    wf = workflow().add_formula("y ~ x1").add_model(_hier_spec())
    wf_fit1 = wf.fit_global(batch1, group_col="group")

    engine = PymcHierarchicalEngine()
    molded = mold("y ~ x1", batch1)
    with pytest.raises(ValueError, match="original_training_data"):
        engine.update(wf_fit1.fit.spec, molded, wf_fit1.fit.fit_data, original_training_data=None)
