"""
Review fix #6: ``estimate_ate`` confidence interval coverage.

The old CI resampled the fixed in-sample CATE vector, leaving out the
estimation variance of the fitted models; on a confounded DGP its nominal 95%
interval covered the true ATE about half the time. The CI now comes from a
bootstrap that refits the whole learner on every resample.

DGP (the reviewer's): two covariates, treatment confounded through
``e(x) = logistic(x_a)``, ``y = x_a + x_b + 1.0 * t + N(0, 1)``, true ATE 1.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from py_causal import estimate_ate, estimate_cate

TRUE_ATE = 1.0


def _data(seed, n=300):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    e = 1 / (1 + np.exp(-x[:, 0]))
    t = (rng.uniform(size=n) < e).astype(int)
    y = x[:, 0] + x[:, 1] + TRUE_ATE * t + rng.normal(0, 1, n)
    df = pd.DataFrame(x, columns=["a", "b"])
    df["t"] = t
    df["y"] = y
    return df


def _coverage(reps, method, base_model, n_bootstrap, n_jobs=1):
    hits, widths = [], []
    for seed in range(reps):
        est = estimate_ate(
            _data(seed),
            "y",
            "t",
            ["a", "b"],
            method=method,
            base_model=base_model,
            n_bootstrap=n_bootstrap,
            random_state=seed,
            n_jobs=n_jobs,
        )
        lo, hi = est.ate_ci
        hits.append(lo <= TRUE_ATE <= hi)
        widths.append(hi - lo)
    return float(np.mean(hits)), float(np.mean(widths))


def test_ci_coverage_linear_t_learner_fast():
    # Old code: coverage 0.10 here (the CATE vector of two linear fits is
    # nearly constant, so resampling it gives an almost zero-width interval).
    coverage, width = _coverage(40, "t-learner", LinearRegression(), n_bootstrap=50)
    assert coverage >= 0.85, (coverage, width)
    assert width > 0.2


def test_ci_reports_bootstrap_details():
    est = estimate_ate(
        _data(0), "y", "t", ["a", "b"], base_model=LinearRegression(), n_bootstrap=30
    )
    d = est.diagnostics
    assert d["ci_method"] == "bootstrap_refit"
    assert d["n_bootstrap_used"] == 30
    assert est.ate_ci[0] < est.ate < est.ate_ci[1]
    lo, hi = est.ate_ci
    assert hi - lo == pytest.approx(2 * 1.959964 * d["ate_se"], rel=1e-5)


def test_ci_is_reproducible_and_skippable():
    df = _data(3)
    kw = dict(base_model=LinearRegression(), n_bootstrap=20, random_state=7)
    a = estimate_ate(df, "y", "t", ["a", "b"], **kw)
    b = estimate_cate(df, "y", "t", ["a", "b"], **kw)
    assert a.ate_ci == b.ate_ci
    skipped = estimate_ate(df, "y", "t", ["a", "b"], base_model=LinearRegression(), n_bootstrap=0)
    assert np.isnan(skipped.ate_ci[0]) and np.isnan(skipped.ate_ci[1])
    assert skipped.diagnostics["ci_method"] == "none"
    assert skipped.ate == pytest.approx(a.ate)


def test_invalid_ci_arguments():
    df = _data(1)
    with pytest.raises(ValueError, match="alpha"):
        estimate_ate(df, "y", "t", ["a", "b"], base_model=LinearRegression(), alpha=1.5)
    with pytest.raises(ValueError, match="n_bootstrap"):
        estimate_ate(df, "y", "t", ["a", "b"], base_model=LinearRegression(), n_bootstrap=-1)


@pytest.mark.slow
def test_ci_coverage_default_gbr_monte_carlo():
    """100 replications with the default GradientBoosting base model.

    Observed (100 reps, 100 refits each): old interval 0.53 coverage, width
    0.24; refit bootstrap 0.87, width 0.53. The shortfall from 0.95 is the
    booster's small-sample bias (mean ATE error +0.07), which no variance
    estimate covers; the floor leaves room for Monte Carlo noise (se ~0.03).
    """
    coverage, width = _coverage(100, "t-learner", None, n_bootstrap=100, n_jobs=-1)
    assert coverage >= 0.80, (coverage, width)
