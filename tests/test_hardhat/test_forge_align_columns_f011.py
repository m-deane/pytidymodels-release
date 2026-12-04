"""Regression tests for F-011: forge()/_align_columns() column handling.

F-011: ``_align_columns`` previously zero-filled ANY expected design-matrix
column that was absent from the matrix built from ``new_data``. That is correct
for a categorical one-hot level that legitimately did not appear in ``new_data``
(its indicator column is genuinely all-zero), but it silently fabricated data
for a genuinely-missing NUMERIC predictor (e.g. a renamed or dropped column),
letting prediction proceed on an all-zero column instead of raising.

The fix distinguishes the two cases by base column name: a column whose base
name (the part before ``[``) is a key in ``blueprint.factor_levels`` is a
categorical-dummy-derived column and is safe to zero-fill; any other missing
column is a missing numeric/non-categorical predictor and raises a clear
``ValueError`` naming the offending column(s).
"""

import pandas as pd
import pytest

from py_hardhat import mold, forge
from py_hardhat.forge import _align_columns


@pytest.fixture
def categorical_blueprint():
    """Blueprint trained on a numeric predictor + a 2-level categorical."""
    df = pd.DataFrame(
        {
            "price": [1.0, 2.0, 3.0, 4.0],
            "cat": ["A", "B", "A", "B"],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    blueprint = mold("y ~ price + cat", df).blueprint
    return blueprint


class TestAlignColumnsF011:
    """Direct coverage of _align_columns dummy-vs-numeric discrimination."""

    def test_missing_categorical_level_is_zero_filled(self, categorical_blueprint):
        """An absent categorical one-hot level should be zero-filled, not raise."""
        bp = categorical_blueprint
        # cat[T.B] is absent (e.g. new_data only contained category "A"); price
        # (the numeric predictor) is present.
        x_mat = pd.DataFrame({"Intercept": [1.0, 1.0], "price": [5.0, 6.0]})

        result = _align_columns(x_mat.copy(), bp)

        # The categorical dummy was reconstructed as an all-zero indicator.
        assert "cat[T.B]" in result.columns
        assert (result["cat[T.B]"] == 0.0).all()
        # Columns are reordered to match the blueprint exactly.
        assert list(result.columns) == list(bp.column_order)

    def test_missing_numeric_predictor_raises(self, categorical_blueprint):
        """An absent numeric predictor must raise (no silent zero-fill)."""
        bp = categorical_blueprint
        # price (numeric predictor) is absent; the categorical dummy is present.
        x_mat = pd.DataFrame({"Intercept": [1.0, 1.0], "cat[T.B]": [0.0, 1.0]})

        with pytest.raises(ValueError, match="price"):
            _align_columns(x_mat.copy(), bp)

    def test_missing_numeric_predictor_error_names_column(self, categorical_blueprint):
        """The raised error should name the missing column so it is actionable."""
        bp = categorical_blueprint
        x_mat = pd.DataFrame({"Intercept": [1.0, 1.0], "cat[T.B]": [0.0, 1.0]})

        with pytest.raises(ValueError) as excinfo:
            _align_columns(x_mat.copy(), bp)

        assert "price" in str(excinfo.value)


class TestForgeF011EndToEnd:
    """End-to-end forge() behavior for the F-011 scenarios."""

    def test_forge_handles_absent_categorical_level(self):
        """forge() succeeds when new_data omits a categorical level seen in training."""
        train = pd.DataFrame(
            {
                "price": [1.0, 2.0, 3.0, 4.0],
                "cat": ["A", "B", "A", "B"],
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        )
        blueprint = mold("y ~ price + cat", train).blueprint

        # new_data contains only category "A" -> cat[T.B] level is legitimately absent.
        new_data = pd.DataFrame({"price": [5.0, 6.0], "cat": ["A", "A"]})
        result = forge(new_data, blueprint)

        assert "cat[T.B]" in result.predictors.columns
        # The legitimately-absent level is the all-zero indicator.
        assert (result.predictors["cat[T.B]"] == 0.0).all()
        # The numeric predictor carries the real supplied values (not fabricated).
        assert list(result.predictors["price"]) == [5.0, 6.0]
