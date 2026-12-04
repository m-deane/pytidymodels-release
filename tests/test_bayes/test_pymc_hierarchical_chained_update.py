"""update() on the hierarchical PyMC engine must be applicable repeatedly."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from py_parsnip import linear_reg
from py_workflows import workflow

GROUP_EFFECTS = {"A": 2.0, "B": -1.0, "C": 0.5}


def _batch(seed, groups, n=40):
    rng = np.random.default_rng(seed)
    frames = []
    for g in groups:
        x1 = rng.standard_normal(n)
        y = GROUP_EFFECTS[g] + 1.5 * x1 + rng.standard_normal(n) * 0.3
        frames.append(pd.DataFrame({"group": g, "x1": x1, "y": y}))
    return pd.concat(frames, ignore_index=True)


def test_second_chained_update_succeeds_and_accumulates():
    spec = linear_reg().set_engine(
        "pymc_hierarchical", chains=2, draws=200, tune=200, progressbar=False, random_seed=0
    )
    wf = workflow().add_formula("y ~ x1").add_model(spec)
    b1, b2, b3 = (_batch(s, ["A", "B", "C"]) for s in (1, 2, 3))

    fit1 = wf.fit_global(b1, group_col="group")
    fit2 = fit1.update(b2)
    fit3 = fit2.update(b3)  # used to raise KeyError: 'mu_alpha'

    assert fit3.fit.fit_data["n_updates"] == 2
    assert fit3.fit.fit_data["n_obs"] == len(b1) + len(b2) + len(b3)
    assert "mu_alpha" in fit3.fit.fit_data["hyper_carry"]
    assert fit1.fit.fit_data["n_obs"] == len(b1)  # original untouched
