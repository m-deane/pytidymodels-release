"""Regression tests for finding B1 (ultra-review 2026-06-12, High).

All four PyMC engines previously returned their ``stats`` DataFrame in WIDE
format (one row, with ``rmse``/``mae``/``r_squared``/``max_rhat``/... as
columns) instead of the contractual LONG format with ``metric``/``value``
columns. That violated the three-DataFrame contract: every Bayesian
``extract_outputs()`` triggered the validator's ``UserWarning`` and downstream
consumers (e.g. the dashboard's model-comparison callback, which indexes
``stats['metric']``) crashed.

These tests fit a small/fast real PyMC model for each of the four engines
(``pymc`` linear, ``pymc_poisson``, ``pymc_logistic``, ``pymc_hierarchical``)
and assert, for each:

  (a) ``stats`` exposes ``metric`` and ``value`` columns (long format);
  (b) ``stats`` does NOT carry top-level ``rmse``/``mae`` columns
      (i.e. it is not the old wide frame);
  (c) ``extract_outputs()`` emits NO three-DataFrame-contract ``UserWarning``;
  (d) the core training metrics (``rmse``/``mae``/``r_squared`` where
      applicable) are retrievable via
      ``stats.loc[stats['metric'] == 'rmse', 'value']``;
  (e) Bayesian-specific diagnostics (``max_rhat``/``min_ess_bulk``/
      ``min_ess_tail``/``n_divergences``) survive as their own metric rows.

Sampling is kept deliberately tiny (draws=50, tune=50, chains=1) for speed;
``conftest.py`` already forces single-core sampling for the whole bayes suite.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

# Skip the whole module if PyMC / ArviZ are not installed.
try:
    import pymc as pm  # noqa: F401
    import arviz as az  # noqa: F401

    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False

from py_parsnip import linear_reg, poisson_bayes, logistic_bayes
from py_workflows import workflow

# ---------------------------------------------------------------------------
# Fixtures — small, real data (no mocks).
# ---------------------------------------------------------------------------

# Tiny, fast sampling settings. conftest.py forces cores=1 for the suite.
FAST_SAMPLE = dict(chains=1, draws=50, tune=50, progressbar=False, random_seed=42)


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(0)
    n = 40
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 + 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def count_data():
    rng = np.random.default_rng(1)
    n = 40
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    log_lambda = 1.0 + 0.5 * x1 - 0.3 * x2
    count = rng.poisson(np.exp(log_lambda))
    return pd.DataFrame({"x1": x1, "x2": x2, "count": count})


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(2)
    n = 40
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    logit_p = 0.5 + 1.0 * x1 - 0.8 * x2
    p = 1.0 / (1.0 + np.exp(-logit_p))
    outcome = rng.binomial(1, p)
    return pd.DataFrame({"x1": x1, "x2": x2, "outcome": outcome})


@pytest.fixture
def grouped_data():
    rng = np.random.default_rng(3)
    groups = ["A", "B", "C"]
    n_per = 15
    frames = []
    intercepts = {"A": 1.0, "B": 3.0, "C": 5.0}
    slopes = {"A": 0.5, "B": 1.0, "C": 1.5}
    for g in groups:
        x1 = rng.normal(0, 1, n_per)
        x2 = rng.normal(0, 1, n_per)
        y = intercepts[g] + slopes[g] * x1 + 0.5 * x2 + rng.normal(0, 0.5, n_per)
        frames.append(pd.DataFrame({"group": g, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Shared assertions.
# ---------------------------------------------------------------------------

# Matches the validator's contract warning text for the stats frame.
_CONTRACT_STATS_WARN = re.compile(r"'stats' DataFrame is missing")


def _extract_outputs_no_contract_warning(fit):
    """Call extract_outputs() and assert no three-DataFrame-contract warning.

    Returns the (outputs, coefficients, stats) tuple so callers can make
    further assertions.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outputs, coefficients, stats = fit.extract_outputs()

    contract_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, UserWarning) and _CONTRACT_STATS_WARN.search(str(w.message))
    ]
    assert not contract_warnings, (
        "extract_outputs() emitted three-DataFrame-contract UserWarning(s) for "
        f"stats: {contract_warnings}"
    )
    return outputs, coefficients, stats


def _assert_long_stats(stats, *, expect_metrics):
    """Assert the stats frame is in long format and carries the expected metrics."""
    # (a) long-format columns present.
    assert "metric" in stats.columns, "stats missing 'metric' column (long format)"
    assert "value" in stats.columns, "stats missing 'value' column (long format)"

    # (b) NOT the old wide frame: rmse/mae must be metric rows, not columns.
    assert "rmse" not in stats.columns, "stats still has a top-level 'rmse' column (wide format)"
    assert "mae" not in stats.columns, "stats still has a top-level 'mae' column (wide format)"

    metrics = set(stats["metric"])

    # (d)/(e) expected metric rows present.
    for name in expect_metrics:
        assert name in metrics, f"missing metric row '{name}'; have {sorted(metrics)}"

    # Bayesian diagnostics survive as their own rows in every engine.
    for diag in ("max_rhat", "min_ess_bulk", "min_ess_tail", "n_divergences"):
        assert diag in metrics, f"missing Bayesian diagnostic metric row '{diag}'"


def _get_metric(stats, name):
    sel = stats.loc[stats["metric"] == name, "value"]
    assert len(sel) == 1, f"expected exactly one '{name}' row, found {len(sel)}"
    return float(sel.iloc[0])


# ---------------------------------------------------------------------------
# pymc (Bayesian linear regression)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_pymc_linear_stats_long_format(linear_data):
    spec = linear_reg().set_engine("pymc", **FAST_SAMPLE)
    fit = spec.fit(linear_data, "y ~ x1 + x2")

    _, _, stats = _extract_outputs_no_contract_warning(fit)

    _assert_long_stats(stats, expect_metrics=["rmse", "mae", "r_squared"])

    # (d) values retrievable via metric/value selection and sane.
    assert _get_metric(stats, "rmse") >= 0
    assert _get_metric(stats, "mae") >= 0
    assert np.isfinite(_get_metric(stats, "r_squared"))


# ---------------------------------------------------------------------------
# pymc_poisson (Bayesian Poisson regression)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_pymc_poisson_stats_long_format(count_data):
    spec = poisson_bayes(**FAST_SAMPLE)
    fit = spec.fit(count_data, "count ~ x1 + x2")

    _, _, stats = _extract_outputs_no_contract_warning(fit)

    # Poisson reports a deviance-based pseudo-R² rather than OLS r_squared.
    _assert_long_stats(stats, expect_metrics=["rmse", "mae", "pseudo_r_squared"])

    assert _get_metric(stats, "rmse") >= 0
    assert _get_metric(stats, "mae") >= 0
    # pseudo_r_squared is bounded above by 1 (may be NaN in degenerate fits).
    pr2 = _get_metric(stats, "pseudo_r_squared")
    assert np.isnan(pr2) or pr2 <= 1.0


# ---------------------------------------------------------------------------
# pymc_logistic (Bayesian logistic regression)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_pymc_logistic_stats_long_format(binary_data):
    spec = logistic_bayes(**FAST_SAMPLE)
    fit = spec.fit(binary_data, "outcome ~ x1 + x2")

    _, _, stats = _extract_outputs_no_contract_warning(fit)

    _assert_long_stats(stats, expect_metrics=["rmse", "mae", "accuracy"])

    assert _get_metric(stats, "rmse") >= 0
    assert _get_metric(stats, "mae") >= 0
    acc = _get_metric(stats, "accuracy")
    assert 0.0 <= acc <= 1.0


# ---------------------------------------------------------------------------
# pymc_hierarchical (Bayesian hierarchical / partial-pooling model)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not PYMC_AVAILABLE, reason="PyMC not installed")
def test_pymc_hierarchical_stats_long_format(grouped_data):
    spec = linear_reg().set_engine(
        "pymc_hierarchical",
        group_varying_intercept=True,
        group_varying_slopes=["x1"],
        **FAST_SAMPLE,
    )
    wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
    fit = wf.fit_global(grouped_data, group_col="group")

    _, _, stats = _extract_outputs_no_contract_warning(fit)

    _assert_long_stats(stats, expect_metrics=["rmse", "mae", "r_squared"])

    assert _get_metric(stats, "rmse") >= 0
    assert _get_metric(stats, "mae") >= 0
    assert np.isfinite(_get_metric(stats, "r_squared"))

    # n_groups is preserved as an identity column (broadcast across rows).
    assert "n_groups" in stats.columns
    assert stats["n_groups"].iloc[0] == 3
