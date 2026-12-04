"""
Engine output-contract column-drift regression tests (ultra-review 2026-06-12 §5).

Each engine's ``extract_outputs()`` must return the canonical three-DataFrame
contract:

- coefficients: ``variable``/``coefficient`` plus CI columns named
  ``ci_0.025``/``ci_0.975`` (NOT conf_low/conf_high) and ``t_stat``.
- outputs: ``model_group_name`` and ``group`` identity columns.
- stats: LONG ``metric``/``value`` rows including rmse/mae/r_squared so the
  model appears in rank_results / dashboard comparison.

A warn-only validator runs on every ``extract_outputs()`` (see
``Engine._validate_extract_outputs``). These tests fit tiny real models and
assert (a) the canonical columns are present and (b) NO three-DataFrame-contract
``UserWarning`` is emitted.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    bag_tree,
    bayesian_ridge,
    glm,
    huber_reg,
    poisson_reg,
    robust_reg,
)
from py_parsnip.models.varmax_reg import varmax_reg

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

# Substring that uniquely identifies a three-DataFrame-contract warning emitted
# by Engine._validate_extract_outputs (see engine_registry.py).
_CONTRACT_MARKER = "extract_outputs()"


def _contract_warnings(caught):
    """Return the captured warnings whose message comes from the contract
    validator (so unrelated library warnings don't fail the test)."""
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and _CONTRACT_MARKER in str(w.message)
    ]


@pytest.fixture
def tabular_data():
    """Small deterministic tabular regression dataset."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def count_data():
    """Small deterministic Poisson-style count dataset (non-negative integers)."""
    rng = np.random.default_rng(7)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    mu = np.exp(0.5 + 0.3 * x1 - 0.2 * x2)
    y = rng.poisson(mu)
    return pd.DataFrame({"y": y.astype(float), "x1": x1, "x2": x2})


@pytest.fixture
def classification_data():
    """Small deterministic binary classification dataset."""
    return pd.DataFrame(
        {
            "y": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
            "x1": [1, 5, 2, 6, 1.5, 5.5, 2.5, 6.5, 1.2, 5.2],
            "x2": [2, 8, 3, 9, 2.5, 8.5, 3.5, 9.5, 2.2, 8.2],
        }
    )


@pytest.fixture
def bivariate_ts_data():
    """Small bivariate time series for VARMAX."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=50, freq="D")
    t = np.arange(50)
    y1 = 100 + 0.5 * t + rng.normal(0, 5, 50)
    y2 = 50 + 0.3 * t + 0.5 * y1 + rng.normal(0, 3, 50)
    return pd.DataFrame({"date": dates, "y1": y1, "y2": y2})


# ---------------------------------------------------------------------------
# statsmodels_glm — canonical CI columns + t_stat (+ vif)
# ---------------------------------------------------------------------------


class TestGLMColumnDrift:
    def test_coefficients_canonical_ci_and_tstat(self, tabular_data):
        spec = glm()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()

        for col in (
            "variable",
            "coefficient",
            "std_error",
            "t_stat",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ):
            assert col in coefficients.columns, f"missing {col}"
        # Old (drifted) names must be gone.
        assert "conf_low" not in coefficients.columns
        assert "conf_high" not in coefficients.columns

    def test_no_contract_warning(self, tabular_data):
        spec = glm()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# statsmodels_robust_reg — canonical CI columns + t_stat (+ vif)
# ---------------------------------------------------------------------------


class TestRobustRegColumnDrift:
    def test_coefficients_canonical_ci_and_tstat(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()

        for col in (
            "variable",
            "coefficient",
            "std_error",
            "t_stat",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ):
            assert col in coefficients.columns, f"missing {col}"
        assert "conf_low" not in coefficients.columns
        assert "conf_high" not in coefficients.columns

    def test_no_contract_warning(self, tabular_data):
        spec = robust_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# statsmodels_varmax — stats must contain rmse/mae/r_squared metric rows
# ---------------------------------------------------------------------------


class TestVARMAXColumnDrift:
    def test_stats_contains_core_metrics(self, bivariate_ts_data):
        spec = varmax_reg()
        fit = spec.fit(bivariate_ts_data, formula="y1 + y2 ~ date")
        _, _, stats = fit.extract_outputs()

        assert "metric" in stats.columns and "value" in stats.columns
        metric_names = set(stats["metric"].tolist())
        for m in ("rmse", "mae", "r_squared"):
            assert m in metric_names, f"varmax stats missing canonical metric '{m}'"
        # aic/bic/order rows are still present.
        assert "aic" in metric_names
        assert "bic" in metric_names
        assert "order" in metric_names

    def test_no_contract_warning(self, bivariate_ts_data):
        spec = varmax_reg()
        fit = spec.fit(bivariate_ts_data, formula="y1 + y2 ~ date")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# sklearn_bayesian_ridge — outputs identity cols + NaN-padded coefficients
# ---------------------------------------------------------------------------


class TestBayesianRidgeColumnDrift:
    def test_outputs_have_identity_columns(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert "model_group_name" in outputs.columns
        assert "group" in outputs.columns

    def test_coefficients_padded_to_schema(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        for col in (
            "variable",
            "coefficient",
            "std_error",
            "t_stat",
            "p_value",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ):
            assert col in coefficients.columns, f"missing {col}"

    def test_no_contract_warning(self, tabular_data):
        spec = bayesian_ridge()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# sklearn_huber_reg — outputs identity cols + NaN-padded coefficients
# ---------------------------------------------------------------------------


class TestHuberRegColumnDrift:
    def test_outputs_have_identity_columns(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()
        assert "model_group_name" in outputs.columns
        assert "group" in outputs.columns

    def test_coefficients_padded_to_schema(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        for col in (
            "variable",
            "coefficient",
            "std_error",
            "t_stat",
            "p_value",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ):
            assert col in coefficients.columns, f"missing {col}"

    def test_no_contract_warning(self, tabular_data):
        spec = huber_reg()
        fit = spec.fit(tabular_data, "y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# sklearn_bag_tree (classification) — emit canonical fitted/forecast/residuals
# ---------------------------------------------------------------------------


class TestBagTreeClassificationColumnDrift:
    def test_classification_outputs_use_fitted(self, classification_data):
        spec = bag_tree(trees=10).set_mode("classification")
        fit = spec.fit(classification_data, formula="y ~ x1 + x2")
        outputs, _, _ = fit.extract_outputs()

        assert "fitted" in outputs.columns
        assert "forecast" in outputs.columns
        assert "residuals" in outputs.columns
        # Old (drifted) name must be gone.
        assert "predicted" not in outputs.columns

    def test_no_contract_warning(self, classification_data):
        spec = bag_tree(trees=10).set_mode("classification")
        fit = spec.fit(classification_data, formula="y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []


# ---------------------------------------------------------------------------
# statsmodels_poisson_reg — t_stat alias added alongside z_stat
# ---------------------------------------------------------------------------


class TestPoissonRegColumnDrift:
    def test_coefficients_have_tstat_alias(self, count_data):
        spec = poisson_reg()
        fit = spec.fit(count_data, "y ~ x1 + x2")
        _, coefficients, _ = fit.extract_outputs()
        # GLM z_stat retained, t_stat alias added for contract uniformity.
        assert "z_stat" in coefficients.columns
        assert "t_stat" in coefficients.columns
        assert "ci_0.025" in coefficients.columns
        assert "ci_0.975" in coefficients.columns

    def test_no_contract_warning(self, count_data):
        spec = poisson_reg()
        fit = spec.fit(count_data, "y ~ x1 + x2")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.extract_outputs()
        assert _contract_warnings(caught) == []
