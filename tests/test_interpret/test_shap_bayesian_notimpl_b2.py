"""Regression tests for B2 (P0 remediation 2026-06-14).

Running SHAP on a Bayesian / PyMC fit previously crashed deep inside the engine
with an opaque ``AttributeError`` — the PyMC engine stores a numpy ``X_train``
(no ``.columns``) and a ``pm.Model`` (no ``.predict``). The ``ShapEngine.explain``
docstring promises a clean ``NotImplementedError`` for unsupported model types.

Fix: detect Bayesian/PyMC engines (engine name starts with ``pymc`` or the
underlying model is a ``pymc`` Model) up front and raise a descriptive
``NotImplementedError``, mirroring the existing raw-path / time-series guard.

MCMC draws/tune are kept tiny — these tests only exercise the guard, not
inference quality.
"""

import pytest
import numpy as np
import pandas as pd

pytestmark = pytest.mark.slow

# Skip the whole module if PyMC is not installed.
pm = pytest.importorskip("pymc")

from py_parsnip import linear_reg, poisson_bayes
from py_interpret import ShapEngine


@pytest.fixture
def small_regression_data():
    np.random.seed(42)
    n = 40
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 2.0 + 3.0 * x1 - 1.5 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture
def small_count_data():
    np.random.seed(7)
    n = 40
    x1 = np.random.randn(n)
    rate = np.exp(0.5 + 0.3 * x1)
    y = np.random.poisson(rate)
    return pd.DataFrame({"x1": x1, "y": y})


class TestBayesianShapRaisesNotImplemented:
    def test_pymc_linear_reg_explain_raises_notimplemented(self, small_regression_data):
        """fit.explain on a pymc linear_reg fit must raise NotImplementedError."""
        spec = linear_reg().set_engine("pymc", draws=30, tune=30, chains=1, progressbar=False)
        fit = spec.fit(small_regression_data, "y ~ x1 + x2")

        with pytest.raises(NotImplementedError, match="Bayesian/PyMC"):
            fit.explain(small_regression_data.head(5))

    def test_pymc_linear_reg_does_not_raise_attributeerror(self, small_regression_data):
        """The crash must be a clean NotImplementedError, NOT an AttributeError."""
        spec = linear_reg().set_engine("pymc", draws=30, tune=30, chains=1, progressbar=False)
        fit = spec.fit(small_regression_data, "y ~ x1 + x2")

        with pytest.raises(NotImplementedError):
            fit.explain(small_regression_data.head(5))

        # Explicitly assert the old opaque failure mode is gone.
        with pytest.raises(Exception) as excinfo:
            ShapEngine.explain(fit, small_regression_data.head(5))
        assert not isinstance(excinfo.value, AttributeError)
        assert isinstance(excinfo.value, NotImplementedError)

    def test_poisson_bayes_explain_raises_notimplemented(self, small_count_data):
        """poisson_bayes (pymc_poisson engine) is also guarded."""
        spec = poisson_bayes().set_engine("pymc", draws=30, tune=30, chains=1, progressbar=False)
        fit = spec.fit(small_count_data, "y ~ x1")

        with pytest.raises(NotImplementedError, match="Bayesian/PyMC"):
            fit.explain(small_count_data.head(5))


class TestNonBayesianShapStillWorks:
    def test_sklearn_linear_reg_not_blocked_by_guard(self, small_regression_data):
        """Control: a normal sklearn linear_reg fit must NOT hit the Bayesian guard."""
        spec = linear_reg().set_engine("sklearn")
        fit = spec.fit(small_regression_data, "y ~ x1 + x2")

        shap_df = fit.explain(small_regression_data.head(5), method="linear")
        assert isinstance(shap_df, pd.DataFrame)
        assert len(shap_df) > 0
