"""NB-F2 regression tests: `decision_tree()` default mode = regression.

Commit ca33bb4b (H-S2 classification support) made the engine raise
ValueError when spec.mode == "unknown". Notebook NB34 and any other
caller that relied on the pre-v0.9.8 behaviour of constructing
``decision_tree(tree_depth=5)`` without a ``.set_mode()`` call broke.

Fix: flip the ModelSpec default from ``mode="unknown"`` to
``mode="regression"`` — matching linear_reg, boost_tree, svm_rbf, and
most of the codebase. Users who want classification still opt in
explicitly via ``.set_mode("classification")``. The sibling dual-mode
models rand_forest / bag_tree / rule_fit remain at ``mode="unknown"``
and are out of scope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from py_parsnip.models.decision_tree import decision_tree


def _regression_data(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2 * x1 - 0.5 * x2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _classification_data(n: int = 80, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = (x1 + x2 > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


class TestDecisionTreeDefaultMode:
    def test_default_mode_is_regression(self):
        spec = decision_tree()
        assert spec.mode == "regression"

    def test_fit_without_set_mode_works_on_regression_data(self):
        """NB-F2 key regression: decision_tree(tree_depth=5).fit(...) should
        succeed without an explicit .set_mode('regression') call."""
        df = _regression_data()
        spec = decision_tree(tree_depth=5)
        fit = spec.fit(df, "y ~ x1 + x2")
        # Three-DataFrame output contract
        outputs, coefficients, stats = fit.extract_outputs()
        assert "fitted" in outputs.columns
        assert "actuals" in outputs.columns
        # stats should have at least rmse or mae
        stat_names = set(stats["metric"]) if "metric" in stats.columns else set()
        assert stat_names & {
            "rmse",
            "mae",
            "rsq",
            "r_squared",
            "mape",
        }, f"expected a regression metric in stats; got {stat_names}"

    def test_classification_still_works_with_explicit_set_mode(self):
        """Classification users call .set_mode('classification') explicitly."""
        df = _classification_data()
        spec = decision_tree(tree_depth=5).set_mode("classification")
        assert spec.mode == "classification"
        fit = spec.fit(df, "y ~ x1 + x2")
        outputs, coefficients, stats = fit.extract_outputs()
        assert "fitted" in outputs.columns

    def test_three_dataframe_output_contract(self):
        df = _regression_data()
        fit = decision_tree(tree_depth=3).fit(df, "y ~ x1 + x2")
        out = fit.extract_outputs()
        assert len(out) == 3
        outputs, coefficients, stats = out
        assert isinstance(outputs, pd.DataFrame)
        assert isinstance(coefficients, pd.DataFrame)
        assert isinstance(stats, pd.DataFrame)
