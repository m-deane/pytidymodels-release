"""fit_resamples must score logistic_bayes folds (it has no numeric predict type)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from py_parsnip import logistic_bayes
from py_rsample import vfold_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse, mae


@pytest.fixture(scope="module")
def binary_data():
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(0.5 + 1.0 * x1 - 0.8 * x2)))
    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": rng.binomial(1, p)})


@pytest.mark.slow
def test_fit_resamples_scores_every_logistic_bayes_fold(binary_data):
    cv = vfold_cv(binary_data, v=3, seed=42)
    wf = (
        workflow()
        .add_formula("outcome ~ x1 + x2")
        .add_model(logistic_bayes(chains=2, draws=200, tune=150, progressbar=False, random_seed=42))
    )
    res = fit_resamples(wf, cv, metrics=metric_set(rmse, mae))
    m = res.collect_metrics()
    assert set(m["metric"]) == {"rmse", "mae"}
    # one row per metric per fold, none lost to a failed fold
    assert len(m) == 2 * 3
    # estimates are probabilities scored against a 0/1 truth: values lie in (0, 1)
    assert m["value"].between(0.0, 1.0, inclusive="neither").all()
