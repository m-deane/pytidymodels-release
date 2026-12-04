"""Coefficient-extraction tests for the sklearn quantile_reg and PLS engines.

Covers the surgical fixes:
  - F-013: quantile_reg always emits an intercept row, even when the fitted
    intercept is exactly 0.0 (an exact 0 must not be conflated with "no
    intercept").
  - F-043: quantile_reg uses the standardized sklearn coefficient contract
    (``variable`` / ``coefficient``) shared by the other sklearn engines,
    not the PyMC ``term`` / ``estimate`` contract.
  - F-016: PLS coefficient extraction maps variable names to coefficient
    values with matching lengths and raises a clear error on shape mismatch.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import quantile_reg
from py_parsnip.models.pls import pls


@pytest.fixture
def centered_data():
    """Centered regression data so the median-regression intercept is ~0."""
    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(0, 0.05, n)
    # Center everything so the conditional median passes near the origin.
    return pd.DataFrame(
        {
            "x1": x1 - x1.mean(),
            "x2": x2 - x2.mean(),
            "y": y - y.mean(),
        }
    )


# ---------------------------------------------------------------------------
# quantile_reg: F-013 + F-043
# ---------------------------------------------------------------------------


def test_quantile_reg_uses_standardized_coef_columns(centered_data):
    """quantile_reg coefficients use the sklearn variable/coefficient contract."""
    fit = quantile_reg(quantile=0.5).fit(centered_data, "y ~ x1 + x2")
    _outputs, coefs, _stats = fit.extract_outputs()

    assert coefs is not None and not coefs.empty
    # Standardized sklearn columns (F-043) -- not the PyMC term/estimate.
    assert "variable" in coefs.columns
    assert "coefficient" in coefs.columns
    assert "term" not in coefs.columns
    assert "estimate" not in coefs.columns

    # Feature rows are present and keyed by name.
    assert {"x1", "x2"} <= set(coefs["variable"])


def test_quantile_reg_includes_intercept_row_when_near_zero(centered_data):
    """An intercept row is present even when the fitted intercept is ~0."""
    fit = quantile_reg(quantile=0.5).fit(centered_data, "y ~ x1 + x2")
    _outputs, coefs, _stats = fit.extract_outputs()

    assert "(Intercept)" in set(coefs["variable"])
    # 1 intercept + 2 features.
    assert len(coefs) == 3


def test_quantile_reg_includes_intercept_row_when_exactly_zero(centered_data):
    """An exact-0.0 intercept still yields an intercept row (F-013).

    Force the intercept to an exact 0.0 to exercise the boundary that the old
    ``intercept_ != 0`` guard would have silently dropped.
    """
    fit = quantile_reg(quantile=0.5).fit(centered_data, "y ~ x1 + x2")

    # Overwrite the fitted intercept with an exact zero.
    fit.fit_data["model"].intercept_ = 0.0

    _outputs, coefs, _stats = fit.extract_outputs()

    intercept_rows = coefs[coefs["variable"] == "(Intercept)"]
    assert len(intercept_rows) == 1
    assert intercept_rows["coefficient"].iloc[0] == 0.0
    # Intercept + both features are all present.
    assert len(coefs) == 3


# ---------------------------------------------------------------------------
# PLS: F-016
# ---------------------------------------------------------------------------


@pytest.fixture
def pls_data():
    """Simple multi-feature regression data for PLS."""
    rng = np.random.default_rng(7)
    n = 150
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    y = 2.0 * x1 - 1.5 * x2 + 0.5 * x3 + rng.normal(0, 0.1, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def test_pls_coef_names_match_values(pls_data):
    """PLS maps each variable name to exactly one coefficient (length matches)."""
    fit = pls(num_comp=2).fit(pls_data, "y ~ x1 + x2 + x3")
    _outputs, coefs, _stats = fit.extract_outputs()

    assert "variable" in coefs.columns
    assert "coefficient" in coefs.columns
    # One row per predictor, no truncation / no duplication.
    assert len(coefs) == 3
    assert list(coefs["variable"]) == ["x1", "x2", "x3"]
    # Coefficients are finite floats mapped to the right names.
    assert coefs["coefficient"].notna().all()
    assert np.isfinite(coefs["coefficient"].to_numpy(dtype=float)).all()


def test_pls_extract_outputs_handles_target_major_orientation(pls_data):
    """coef_ given as (n_targets, n_features) is mapped correctly to names."""
    fit = pls(num_comp=2).fit(pls_data, "y ~ x1 + x2 + x3")

    # sklearn >=1.1 single-target orientation: (n_targets, n_features) == (1, 3).
    fit.fit_data["model"].coef_ = np.array([[10.0, 20.0, 30.0]])

    _outputs, coefs, _stats = fit.extract_outputs()
    mapping = dict(zip(coefs["variable"], coefs["coefficient"]))
    assert mapping == {"x1": 10.0, "x2": 20.0, "x3": 30.0}


def test_pls_extract_outputs_handles_feature_major_orientation(pls_data):
    """coef_ given as (n_features, n_targets) is mapped correctly to names."""
    fit = pls(num_comp=2).fit(pls_data, "y ~ x1 + x2 + x3")

    # Older sklearn single-target orientation: (n_features, n_targets) == (3, 1).
    fit.fit_data["model"].coef_ = np.array([[10.0], [20.0], [30.0]])

    _outputs, coefs, _stats = fit.extract_outputs()
    mapping = dict(zip(coefs["variable"], coefs["coefficient"]))
    assert mapping == {"x1": 10.0, "x2": 20.0, "x3": 30.0}


def test_pls_extract_outputs_raises_on_shape_mismatch(pls_data):
    """A coef_ that cannot map onto the feature names raises a clear error."""
    fit = pls(num_comp=2).fit(pls_data, "y ~ x1 + x2 + x3")

    # 3 feature names but a (2, 2) coef_ -> ravel gives 4 != 3, no axis == 3.
    fit.fit_data["model"].coef_ = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="shape mismatch"):
        fit.extract_outputs()
