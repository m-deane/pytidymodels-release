"""
Conformal Prediction Coverage Validity Harness (Theme-B)

Verifies that conformal_predict() on WorkflowFit produces intervals whose
empirical coverage is within a reasonable tolerance of the nominal 1-alpha.

Small test sets have high variance, so we use a lenient ±20% tolerance
(e.g. alpha=0.05 → nominal 95% → accept ≥75%). The point is to catch
gross miscalibration (e.g. 0% or 100% coverage), not statistical precision.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, rand_forest
from py_recipes import Recipe
from py_rsample import initial_time_split
from py_workflows import Workflow
from py_yardstick.metrics import interval_coverage, interval_width


@pytest.fixture
def regression_data():
    """Synthetic regression dataset large enough for conformal calibration."""
    rng = np.random.RandomState(42)
    n = 300
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 5, n)
    noise = rng.normal(0, 1, n)
    y = 3 * x1 + 2 * x2 + noise

    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": y,
            "x1": x1,
            "x2": x2,
        }
    )


@pytest.fixture
def train_test(regression_data):
    """80/20 train-test split."""
    split = initial_time_split(regression_data, prop=0.8)
    return split.training(), split.testing()


ALPHA = 0.05
COVERAGE_FLOOR = 0.75


class TestConformalLinearReg:
    """Conformal coverage validity for linear_reg (sklearn engine)."""

    def test_conformal_coverage_above_floor(self, train_test):
        """Empirical coverage should be ≥ COVERAGE_FLOOR for alpha=0.05."""
        train, test = train_test

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        fit = wf.fit(train)

        conformal = fit.conformal_predict(test, alpha=ALPHA)

        assert ".pred_lower" in conformal.columns
        assert ".pred_upper" in conformal.columns
        assert ".pred" in conformal.columns

        cov = interval_coverage(
            test["y"].values,
            conformal[".pred_lower"],
            conformal[".pred_upper"],
        )
        coverage_value = cov["value"].iloc[0]
        assert coverage_value >= COVERAGE_FLOOR, (
            f"Conformal coverage {coverage_value:.3f} < floor {COVERAGE_FLOOR} "
            f"for linear_reg at alpha={ALPHA}"
        )

    def test_interval_width_positive(self, train_test):
        """All intervals should have positive width."""
        train, test = train_test

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        fit = wf.fit(train)

        conformal = fit.conformal_predict(test, alpha=ALPHA)

        widths = conformal[".pred_upper"] - conformal[".pred_lower"]
        assert (widths >= 0).all(), "Some intervals have negative width"

        width_result = interval_width(conformal[".pred_lower"], conformal[".pred_upper"])
        assert width_result["value"].iloc[0] > 0


class TestConformalRandForest:
    """Conformal coverage validity for rand_forest (sklearn engine)."""

    def test_conformal_coverage_above_floor(self, train_test):
        """Empirical coverage should be ≥ COVERAGE_FLOOR for rand_forest."""
        train, test = train_test

        wf = (
            Workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(rand_forest(trees=50).set_mode("regression"))
        )
        fit = wf.fit(train)

        conformal = fit.conformal_predict(test, alpha=ALPHA)

        cov = interval_coverage(
            test["y"].values,
            conformal[".pred_lower"],
            conformal[".pred_upper"],
        )
        coverage_value = cov["value"].iloc[0]
        assert coverage_value >= COVERAGE_FLOOR, (
            f"Conformal coverage {coverage_value:.3f} < floor {COVERAGE_FLOOR} "
            f"for rand_forest at alpha={ALPHA}"
        )


class TestConformalWithRecipe:
    """Conformal coverage validity with recipe preprocessing."""

    def test_conformal_coverage_with_normalize(self, train_test):
        """Coverage should hold even with recipe-based preprocessing."""
        train, test = train_test

        rec = Recipe("y ~ x1 + x2", train).step_normalize(["x1", "x2"])
        wf = Workflow().add_recipe(rec).add_model(linear_reg())
        fit = wf.fit(train)

        conformal = fit.conformal_predict(test, alpha=ALPHA)

        cov = interval_coverage(
            test["y"].values,
            conformal[".pred_lower"],
            conformal[".pred_upper"],
        )
        coverage_value = cov["value"].iloc[0]
        assert coverage_value >= COVERAGE_FLOOR, (
            f"Conformal coverage {coverage_value:.3f} < floor {COVERAGE_FLOOR} "
            f"for linear_reg + step_normalize at alpha={ALPHA}"
        )

    def test_stricter_alpha_gives_wider_intervals(self, train_test):
        """alpha=0.01 should produce wider intervals than alpha=0.20."""
        train, test = train_test

        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        fit = wf.fit(train)

        narrow = fit.conformal_predict(test, alpha=0.20)
        wide = fit.conformal_predict(test, alpha=0.01)

        narrow_width = interval_width(narrow[".pred_lower"], narrow[".pred_upper"])
        wide_width = interval_width(wide[".pred_lower"], wide[".pred_upper"])

        assert (
            wide_width["value"].iloc[0] >= narrow_width["value"].iloc[0]
        ), "alpha=0.01 intervals should be wider than alpha=0.20"
