"""
Tests for mold()/forge() parity when indicators='none' (FIX-9 / F-001).

When a Blueprint is molded with indicators='none' (tree-based models),
formulaic's one-hot columns ``col[T.level]`` are dropped and replaced with a
single integer-label column. forge() must apply the IDENTICAL transform at
predict time, otherwise the prediction design matrix has different columns
than training, breaking the mold/forge identical-transform contract.

These tests assert that:
  (a) forge predictor columns == mold predictor columns EXACTLY (names + order)
  (b) the categorical column is a single integer-coded column, not one-hot
  (c) the SAME category value maps to the SAME integer code in mold and forge
"""

import pytest
import pandas as pd
import numpy as np

from py_hardhat import mold, forge


class TestIndicatorsNoneParity:
    """mold/forge parity for indicators='none' label encoding."""

    def _train_data(self):
        return pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "x": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
                "category": ["a", "b", "c", "a", "b", "c"],
            }
        )

    def test_forge_columns_match_mold_columns_exactly(self):
        """(a) forge predictor columns == mold predictor columns (names + order)."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="none")

        holdout = pd.DataFrame(
            {
                "x": [15.0, 25.0, 35.0],
                "category": ["a", "b", "c"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=False)

        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    def test_category_is_single_integer_column_not_onehot(self):
        """(b) 'category' is a single integer-coded column, not one-hot."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="none")

        # No one-hot columns should remain in either matrix.
        mold_cols = list(molded.predictors.columns)
        assert "category" in mold_cols
        assert not any(c.startswith("category[") for c in mold_cols)

        holdout = pd.DataFrame(
            {
                "x": [15.0, 25.0, 35.0],
                "category": ["a", "b", "c"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=False)
        forge_cols = list(forged.predictors.columns)
        assert "category" in forge_cols
        assert not any(c.startswith("category[") for c in forge_cols)

        # The collapsed column should be integer-valued label codes (codes + 1).
        mold_vals = molded.predictors["category"].to_numpy()
        forge_vals = forged.predictors["category"].to_numpy()
        assert np.all(mold_vals == mold_vals.astype(int))
        assert np.all(forge_vals == forge_vals.astype(int))
        # codes + 1, so all >= 1 for seen categories.
        assert np.all(mold_vals >= 1)
        assert np.all(forge_vals >= 1)

    def test_same_category_maps_to_same_integer_code(self):
        """(c) same category value -> same integer code in mold and forge."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="none")

        # Build mold's category->code mapping from training rows.
        mold_map = dict(zip(train["category"], molded.predictors["category"]))

        # Holdout rows in a DIFFERENT order to prove mapping is by value,
        # not by position.
        holdout = pd.DataFrame(
            {
                "x": [35.0, 15.0, 25.0],
                "category": ["c", "a", "b"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=False)
        forge_map = dict(zip(holdout["category"], forged.predictors["category"]))

        # Every category present in both must map to the same integer code.
        for cat in {"a", "b", "c"}:
            assert forge_map[cat] == mold_map[cat], (
                f"Category '{cat}' coded as {forge_map[cat]} in forge but "
                f"{mold_map[cat]} in mold"
            )

    def test_holdout_subset_of_categories_still_parity(self):
        """Forge with only a subset of training categories keeps codes stable."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="none")
        mold_map = dict(zip(train["category"], molded.predictors["category"]))

        # Only categories 'a' and 'c' appear at predict time.
        holdout = pd.DataFrame(
            {
                "x": [15.0, 35.0],
                "category": ["a", "c"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=False)

        # Columns still match training exactly.
        assert list(forged.predictors.columns) == list(molded.predictors.columns)

        forge_map = dict(zip(holdout["category"], forged.predictors["category"]))
        assert forge_map["a"] == mold_map["a"]
        assert forge_map["c"] == mold_map["c"]

    def test_traditional_indicators_unaffected(self):
        """Sanity: indicators='traditional' still produces one-hot columns."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="traditional")

        # One-hot columns should be present (reference level dropped).
        cols = list(molded.predictors.columns)
        assert any(c.startswith("category[") for c in cols)
        assert "category" not in cols

        holdout = pd.DataFrame(
            {
                "x": [15.0, 25.0],
                "category": ["a", "b"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=False)
        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    def test_forge_with_outcomes_parity(self):
        """Parity holds when forge is called with outcomes=True."""
        train = self._train_data()
        molded = mold("y ~ x + category", train, indicators="none")
        mold_map = dict(zip(train["category"], molded.predictors["category"]))

        holdout = pd.DataFrame(
            {
                "y": [7.0, 8.0, 9.0],
                "x": [15.0, 25.0, 35.0],
                "category": ["b", "c", "a"],
            }
        )
        forged = forge(holdout, molded.blueprint, outcomes=True)

        assert list(forged.predictors.columns) == list(molded.predictors.columns)
        forge_map = dict(zip(holdout["category"], forged.predictors["category"]))
        for cat in {"a", "b", "c"}:
            assert forge_map[cat] == mold_map[cat]
