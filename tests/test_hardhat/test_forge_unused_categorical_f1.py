"""Regression tests for F1 (P0 remediation 2026-06-14).

``mold()`` previously captured factor levels for EVERY object/category column
in the training frame (``_extract_factor_levels`` ignored its ``design_matrix``
argument). On the no-``model_spec`` fallback path, ``forge._validate_columns``
adds all ``factor_levels`` keys to the required-column set, so predicting with
exactly the formula's columns raised
``ValueError: Required base columns missing from new_data: {'region'}`` for an
unused categorical.

The HH-1 fix repaired only the primary (``required_variables``) path. F1 fixes
the over-capture at the *source*: ``_extract_factor_levels`` now restricts
capture to categoricals whose base name appears in the design matrix (i.e. ones
the model actually references), so the fallback path no longer over-requires
either — while categoricals the model DOES use are still captured and required.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from py_hardhat import mold, forge
from py_hardhat.forge import _validate_columns


@pytest.fixture
def train_with_unused_categorical():
    return pd.DataFrame(
        {
            "y": np.arange(8, dtype=float),
            "x1": np.linspace(10.0, 80.0, 8),
            "region": ["north", "south"] * 4,  # NOT referenced by "y ~ x1"
        }
    )


def _strip_model_spec(blueprint):
    """Return a copy of the blueprint with model_spec removed (fallback path)."""
    bp = copy.copy(blueprint)
    object.__setattr__(bp, "model_spec", None)
    return bp


class TestUnusedCategoricalNotCaptured:
    def test_unused_categorical_absent_from_factor_levels(self, train_with_unused_categorical):
        """Source-level fix: an unused categorical is never captured at mold()."""
        bp = mold("y ~ x1", train_with_unused_categorical).blueprint
        assert "region" not in bp.factor_levels

    def test_used_categorical_present_in_factor_levels(self, train_with_unused_categorical):
        """A categorical the formula references is still captured."""
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        assert "region" in bp.factor_levels
        assert set(bp.factor_levels["region"]) == {"north", "south"}


class TestForgeWithoutUnusedCategorical:
    def test_primary_path_predict_without_unused_categorical(self, train_with_unused_categorical):
        """forge must accept exactly the formula's columns (primary path)."""
        bp = mold("y ~ x1", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0, 25.0]})
        forged = forge(new_data, bp)  # raised "Required base columns missing" pre-fix
        assert len(forged.predictors) == 2

    def test_fallback_path_predict_without_unused_categorical(self, train_with_unused_categorical):
        """Fallback path (model_spec=None) must not demand the unused categorical.

        This is the half-fixed mode: HH-1 only repaired the primary path, so the
        fallback still over-required ``region`` until the source-level F1 fix.
        """
        bp = _strip_model_spec(mold("y ~ x1", train_with_unused_categorical).blueprint)
        new_data = pd.DataFrame({"x1": [15.0, 25.0]})
        # Pre-fix this raised "Required base columns missing from new_data: {'region'}"
        _validate_columns(new_data, bp)


class TestUsedCategoricalStillRequired:
    def test_primary_path_missing_used_categorical_raises(self, train_with_unused_categorical):
        """Control: a categorical the model DOES use is still required."""
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0]})
        with pytest.raises(ValueError, match="region"):
            forge(new_data, bp)

    def test_fallback_path_missing_used_categorical_raises(self, train_with_unused_categorical):
        """Control on the fallback path too."""
        bp = _strip_model_spec(mold("y ~ x1 + region", train_with_unused_categorical).blueprint)
        new_data = pd.DataFrame({"x1": [15.0]})
        with pytest.raises(ValueError, match="region"):
            _validate_columns(new_data, bp)

    def test_used_categorical_round_trip(self, train_with_unused_categorical):
        """A used categorical present in new_data still forges cleanly."""
        bp = mold("y ~ x1 + region", train_with_unused_categorical).blueprint
        new_data = pd.DataFrame({"x1": [15.0, 25.0], "region": ["north", "south"]})
        forged = forge(new_data, bp)
        assert len(forged.predictors) == 2
        assert "region[T.south]" in forged.predictors.columns
