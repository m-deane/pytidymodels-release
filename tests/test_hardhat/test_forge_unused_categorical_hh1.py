"""Regression tests for HH-1 (ultra review 2026-06-10).

mold() captures factor levels for EVERY object/category column in the training
frame regardless of the formula, and forge()'s ``_validate_columns`` added all
``factor_levels`` keys to the required-column set unconditionally — so
predicting with exactly the formula's columns raised
``ValueError: Required base columns missing from new_data: {'region'}``.

Fix: when ``model_spec.required_variables`` is available (the normal formulaic
path) it is authoritative; factor_levels keys are only added on the
no-model_spec fallback path.
"""

import numpy as np
import pandas as pd
import pytest

from py_hardhat import mold, forge


@pytest.fixture
def train_with_unused_categorical():
    return pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x1": [10.0, 20.0, 30.0, 40.0],
            "region": ["north", "south", "north", "south"],  # NOT in formula
        }
    )


class TestForgeIgnoresUnreferencedCategoricals:
    def test_predict_with_only_formula_columns(self, train_with_unused_categorical):
        """The review's live repro: forge must accept exactly the formula's columns."""
        bp = mold("y ~ x1", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0, 25.0]})
        forged = forge(new_data, bp)  # raised ValueError pre-fix
        assert len(forged.predictors) == 2

    def test_unused_categorical_with_new_levels_not_validated(self, train_with_unused_categorical):
        """A categorical not in the formula must not trigger level validation."""
        bp = mold("y ~ x1", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0], "region": ["east"]})  # unseen level
        forged = forge(new_data, bp)
        assert len(forged.predictors) == 1


class TestFormulaCategoricalsStillValidated:
    def test_missing_formula_categorical_still_raises(self, train_with_unused_categorical):
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0]})  # region IS in the formula
        with pytest.raises(ValueError, match="region"):
            forge(new_data, bp)

    def test_new_level_in_formula_categorical_still_raises(self, train_with_unused_categorical):
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0], "region": ["east"]})
        with pytest.raises(ValueError, match="New factor levels"):
            forge(new_data, bp)

    def test_formula_categorical_round_trip(self, train_with_unused_categorical):
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0, 25.0], "region": ["north", "south"]})
        forged = forge(new_data, bp)
        assert len(forged.predictors) == 2
        assert "region[T.south]" in forged.predictors.columns
