"""PFI: n_jobs invariance under a fixed seed, and the survival_reg support boundary.

Real data only: Rossi recidivism (lifelines) for the survival model and
statsmodels' macrodata for the regression model.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_sensitivity.exceptions import SensitivityError


@pytest.fixture(scope="module")
def macro():
    sm = pytest.importorskip("statsmodels.api")
    d = sm.datasets.macrodata.load_pandas().data
    return d[["realgdp", "realcons", "unemp", "infl"]].reset_index(drop=True)


@pytest.mark.parametrize("perturb", ["baked", "raw"])
def test_pfi_n_jobs_matches_sequential_same_seed(macro, perturb):
    fit = linear_reg().fit(macro, "realgdp ~ realcons + unemp + infl")
    kw = dict(
        method="pfi", data=macro, target="realgdp", n_repeats=5, random_state=7, perturb=perturb
    )
    seq = fit.sensitivity(n_jobs=1, **kw).scores.sort_values("feature").reset_index(drop=True)
    par = fit.sensitivity(n_jobs=2, **kw).scores.sort_values("feature").reset_index(drop=True)
    assert list(seq["feature"]) == list(par["feature"])
    np.testing.assert_array_equal(seq["importance"].to_numpy(), par["importance"].to_numpy())
    np.testing.assert_array_equal(
        seq["importance_std"].to_numpy(), par["importance_std"].to_numpy()
    )
    assert (seq["importance"].abs() > 0).any()


@pytest.fixture(scope="module")
def rossi_noise():
    pytest.importorskip("lifelines")
    from lifelines.datasets import load_rossi

    rossi = load_rossi()
    rng = np.random.default_rng(0)
    rossi = rossi.assign(noise=rng.normal(size=len(rossi)))
    return rossi


def test_pfi_survival_reg_concordance(rossi_noise):
    """PFI on survival_reg permutes predictors and scores by concordance index.

    `prio` (prior convictions) is a strong Cox predictor on Rossi; a pure-noise
    column must matter less. Importance is baseline C-index minus permuted C-index.
    """
    from py_parsnip import survival_reg

    fit = survival_reg().fit(rossi_noise, "Surv(week, arrest) ~ fin + age + prio + noise")
    res = fit.sensitivity(
        method="pfi", data=rossi_noise, target="week", n_repeats=10, random_state=1
    )
    scores = res.scores.set_index("feature")
    assert set(scores.index) == {"fin", "age", "prio", "noise"}
    assert np.isfinite(scores["importance"]).all()
    assert scores.loc["prio", "importance"] > 0
    assert scores.loc["prio", "importance"] > scores.loc["noise", "importance"]
    assert res.metadata["metric"] == "concordance"


def test_pfi_survival_reg_rejects_regression_metric(rossi_noise):
    from py_parsnip import survival_reg

    fit = survival_reg().fit(rossi_noise, "Surv(week, arrest) ~ fin + age + prio")
    with pytest.raises(SensitivityError, match="concordance"):
        fit.sensitivity(
            method="pfi",
            data=rossi_noise,
            target="week",
            n_repeats=2,
            random_state=1,
            metric="r2",
        )
