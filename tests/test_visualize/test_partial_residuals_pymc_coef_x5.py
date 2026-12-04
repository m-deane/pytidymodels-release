"""Regression tests for Bug X5 — partial-residuals crash on PyMC coefficients.

``calculate_partial_residuals`` did unguarded ``coefficients['variable']`` /
``coefficients['coefficient']`` access. sklearn engines emit those columns, but
PyMC engines emit the coefficient frame in their own convention
(``term``/``estimate``/``lower_ci``/``upper_ci``). Against a PyMC frame the
unguarded access raised ``KeyError: 'variable'``, so the partial-residuals panel
silently failed for every Bayesian model.

The fix normalizes the column conventions (``term`` -> ``variable``,
``estimate`` -> ``coefficient``) before the access — mirroring the shim already
used elsewhere in the same file (~line 762) and in
``py_story/visualizations/coefficient_plots.py``.

These tests pass BOTH conventions through ``calculate_partial_residuals`` and
assert it does not raise and produces sensible output. Mirrors
``tests/test_visualize/test_dash/test_data_processing.py`` style; fixtures are
self-contained because that conftest lives in the ``test_dash/`` subdirectory.
"""

import pytest
import pandas as pd
import numpy as np

from py_visualize.dash.utils.data_processing import calculate_partial_residuals

# ---------------------------------------------------------------------------
# Fixtures (self-contained — independent of the test_dash/ conftest)
# ---------------------------------------------------------------------------


@pytest.fixture
def outputs():
    """Model outputs with residuals, date-aligned to processed_data."""
    np.random.seed(0)
    n = 60
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    actuals = np.random.randn(n) * 5 + 50
    fitted = actuals + np.random.randn(n)
    return pd.DataFrame(
        {
            "date": dates,
            "actuals": actuals,
            "fitted": fitted,
            "residuals": actuals - fitted,
            "split": ["train"] * 45 + ["test"] * 15,
            "model": ["bayes_model"] * n,
        }
    )


@pytest.fixture
def processed_data(outputs):
    """Baked predictor data sharing the same dates as outputs."""
    np.random.seed(1)
    n = len(outputs)
    return pd.DataFrame(
        {
            "date": outputs["date"].values,
            "x1": np.random.randn(n) * 2 + 3,
            "x2": np.random.randn(n) * 1.5 + 1,
            "y": outputs["actuals"].values,
        }
    )


@pytest.fixture
def sklearn_coefficients():
    """Coefficient frame in the sklearn convention (variable/coefficient)."""
    return pd.DataFrame(
        {
            "variable": ["(Intercept)", "x1", "x2"],
            "coefficient": [10.0, 2.5, -1.2],
            "std_error": [0.5, 0.1, 0.2],
            "p_value": [0.001, 0.01, 0.04],
        }
    )


@pytest.fixture
def pymc_coefficients():
    """Coefficient frame in the PyMC convention (term/estimate/lower_ci/upper_ci).

    This is the intentional divergence: PyMC engines emit term/estimate rather
    than variable/coefficient. Same numeric content as the sklearn fixture.
    """
    return pd.DataFrame(
        {
            "term": ["(Intercept)", "x1", "x2"],
            "estimate": [10.0, 2.5, -1.2],
            "std_error": [0.5, 0.1, 0.2],
            "lower_ci": [9.0, 2.3, -1.6],
            "upper_ci": [11.0, 2.7, -0.8],
        }
    )


# ---------------------------------------------------------------------------
# Bug X5 — PyMC coefficient convention must not crash partial residuals
# ---------------------------------------------------------------------------


class TestPartialResidualsCoefficientConventions:
    """Both sklearn (variable/coefficient) and PyMC (term/estimate) must work."""

    def test_sklearn_convention_works(self, outputs, sklearn_coefficients, processed_data):
        """Baseline: sklearn-convention coefficients produce partial residuals."""
        result = calculate_partial_residuals(outputs, sklearn_coefficients, processed_data, "x1")
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert "partial_residual" in result.columns
        assert "x1" in result.columns

    def test_pymc_convention_does_not_raise(self, outputs, pymc_coefficients, processed_data):
        """The core regression: PyMC term/estimate frame must NOT KeyError."""
        # Previously raised KeyError: 'variable'
        result = calculate_partial_residuals(outputs, pymc_coefficients, processed_data, "x1")
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert "partial_residual" in result.columns
        assert "x1" in result.columns

    def test_both_conventions_produce_equivalent_partial_residuals(
        self, outputs, sklearn_coefficients, pymc_coefficients, processed_data
    ):
        """Identical coefficient values yield identical partial residuals."""
        sk = calculate_partial_residuals(outputs, sklearn_coefficients, processed_data, "x1")
        pm = calculate_partial_residuals(outputs, pymc_coefficients, processed_data, "x1")
        assert not sk.empty and not pm.empty
        np.testing.assert_allclose(
            sk["partial_residual"].values,
            pm["partial_residual"].values,
            rtol=1e-9,
        )

    def test_pymc_partial_residual_value_correct(self, outputs, pymc_coefficients, processed_data):
        """partial_residual == residual + coef * x for the PyMC frame."""
        result = calculate_partial_residuals(outputs, pymc_coefficients, processed_data, "x1")
        coef = 2.5  # estimate for x1
        merged = result.copy()
        expected = merged["residuals"] + coef * merged["x1"]
        np.testing.assert_allclose(merged["partial_residual"].values, expected.values, rtol=1e-9)

    def test_pymc_missing_variable_returns_empty(self, outputs, pymc_coefficients, processed_data):
        """A variable absent from the (renamed) PyMC frame degrades gracefully."""
        result = calculate_partial_residuals(
            outputs, pymc_coefficients, processed_data, "nonexistent"
        )
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_frame_without_any_coef_columns_returns_empty(self, outputs, processed_data):
        """A coefficient frame lacking both conventions returns empty (no crash)."""
        bad = pd.DataFrame({"foo": ["x1"], "bar": [1.0]})
        result = calculate_partial_residuals(outputs, bad, processed_data, "x1")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
