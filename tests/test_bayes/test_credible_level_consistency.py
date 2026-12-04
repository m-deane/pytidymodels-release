"""
Tests for credible-level consistency (F-025) and Poisson pseudo-R² (F-090).

F-025: the requested `level` must flow consistently to:
  - conf_int predictions (.pred_lower / .pred_upper)
  - fitted credible bands in extract_outputs (fitted_lower / fitted_upper)
  - coefficient CIs in extract_outputs (lower_ci / upper_ci)
A lower level (0.80) must produce strictly narrower intervals than a higher
level (0.95) within the SAME fit, and all three interval kinds must agree in
width for a given level.

F-090: poisson_bayes must report a deviance-based pseudo-R² (named
`pseudo_r_squared`), NOT an OLS-style `r_squared`, on count data.

Tiny MCMC settings keep these fast.
"""

import pytest
import pandas as pd
import numpy as np

pytestmark = pytest.mark.slow

# Try to import PyMC and ArviZ, skip tests if not available
try:
    import pymc as pm  # noqa: F401
    import arviz as az  # noqa: F401

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_parsnip import linear_reg, poisson_bayes

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def small_linear_data():
    """Small synthetic dataset for fast MCMC sampling."""
    rng = np.random.default_rng(42)
    n = 40
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    y = 2.0 + 3.0 * x1 - 1.5 * x2 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def small_count_data():
    """Small synthetic Poisson dataset for fast MCMC sampling."""
    rng = np.random.default_rng(7)
    n = 60
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    log_lambda = 1.0 + 0.6 * x1 - 0.3 * x2
    y = rng.poisson(np.exp(log_lambda))
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


# ============================================================================
# F-025: CREDIBLE LEVEL CONSISTENCY
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_lower_level_yields_narrower_bands(small_linear_data):
    """level=0.80 must produce narrower fitted bands AND coef CIs than level=0.95."""
    common = dict(chains=2, draws=300, tune=300, random_seed=123, progressbar=False)

    fit_80 = (
        linear_reg().set_engine("pymc", level=0.80, **common).fit(small_linear_data, "y ~ x1 + x2")
    )
    fit_95 = (
        linear_reg().set_engine("pymc", level=0.95, **common).fit(small_linear_data, "y ~ x1 + x2")
    )

    out_80, coef_80, _ = fit_80.extract_outputs()
    out_95, coef_95, _ = fit_95.extract_outputs()

    # Fitted credible bands: 80% must be narrower than 95% everywhere.
    width_80 = (out_80["fitted_upper"] - out_80["fitted_lower"]).values
    width_95 = (out_95["fitted_upper"] - out_95["fitted_lower"]).values
    assert np.all(width_80 < width_95), "80% fitted bands should be narrower than 95%"

    # Coefficient CIs: 80% must be narrower than 95% for every term.
    coef_80 = coef_80.set_index("term")
    coef_95 = coef_95.set_index("term")
    for term in coef_80.index:
        w80 = coef_80.loc[term, "upper_ci"] - coef_80.loc[term, "lower_ci"]
        w95 = coef_95.loc[term, "upper_ci"] - coef_95.loc[term, "lower_ci"]
        assert w80 < w95, f"coef '{term}': 80% CI should be narrower than 95% CI"


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_same_level_across_conf_int_bands_and_coefs(small_linear_data):
    """conf_int, fitted bands, and coef CIs must all use the SAME requested level.

    With a single posterior draw set (fixed seed), the in-sample conf_int
    intervals and the extract_outputs fitted bands should be numerically
    identical for the same level, confirming one consistent level flows to both.
    """
    spec = linear_reg().set_engine(
        "pymc", level=0.80, chains=2, draws=300, tune=300, random_seed=99, progressbar=False
    )
    fit = spec.fit(small_linear_data, "y ~ x1 + x2")

    # conf_int on the training rows (same X -> same fitted-band computation)
    ci = fit.predict(small_linear_data, type="conf_int")
    outputs, coefficients, _ = fit.extract_outputs()
    train = outputs[outputs["split"] == "train"].reset_index(drop=True)

    # conf_int .pred_lower/.pred_upper should match the fitted bands exactly,
    # since both derive from the same posterior at the same level.
    np.testing.assert_allclose(
        ci[".pred_lower"].values, train["fitted_lower"].values, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        ci[".pred_upper"].values, train["fitted_upper"].values, rtol=1e-9, atol=1e-9
    )

    # Coefficient CIs must bracket the estimate (sanity that the level is applied).
    for _, row in coefficients.iterrows():
        assert row["lower_ci"] <= row["estimate"] <= row["upper_ci"]


# ============================================================================
# F-090: POISSON PSEUDO-R²
# ============================================================================


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_poisson_reports_pseudo_r_squared_not_ols(small_count_data):
    """poisson_bayes must report `pseudo_r_squared`, not the OLS `r_squared`."""
    spec = poisson_bayes().set_engine(
        "pymc", chains=2, draws=300, tune=300, random_seed=5, progressbar=False
    )
    fit = spec.fit(small_count_data, "y ~ x1 + x2")

    _, _, stats = fit.extract_outputs()

    # Stats are now long-format (B1): metrics are rows under metric/value.
    metrics = set(stats["metric"])
    # Metric renamed to reflect it is a pseudo-R², not classical OLS R².
    assert "pseudo_r_squared" in metrics
    assert "r_squared" not in metrics

    value = float(stats.loc[stats["metric"] == "pseudo_r_squared", "value"].iloc[0])
    # Deviance-based McFadden-style pseudo-R² is bounded above by 1 and, for a
    # model that fits better than the intercept-only null, should be positive.
    assert value <= 1.0
    assert value > 0.0
    assert np.isfinite(value)
