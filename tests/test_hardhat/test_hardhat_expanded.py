"""
Expanded tests for py-hardhat (Blueprint, mold, forge)

Covers:
- Blueprint immutability (MappingProxyType deep-freeze)
- mold() with dot notation and datetime exclusion
- NaN in categoricals raising ValueError
- forge() type validation
- Column spaces in formula error messages
- All-NaN column warnings
- mold()/forge() isinstance checks
- Empty DataFrame edge cases
- Single-row edge cases
- I() transformations
- Multiple outcome columns
"""

import pytest
import pandas as pd
import numpy as np
import warnings
from types import MappingProxyType

from py_hardhat import mold, forge, Blueprint, MoldedData

# ============================================================================
# Blueprint Immutability Tests
# ============================================================================


class TestBlueprintImmutability:
    """Test that Blueprint is truly immutable with deep-frozen collections."""

    def test_roles_frozen_to_mapping_proxy(self):
        """Blueprint.roles should be MappingProxyType (immutable)."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        assert isinstance(molded.blueprint.roles, MappingProxyType)

    def test_factor_levels_frozen(self):
        """Blueprint.factor_levels should be MappingProxyType."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "cat": ["A", "B", "C"],
            }
        )
        molded = mold("y ~ x + cat", data)

        assert isinstance(molded.blueprint.factor_levels, MappingProxyType)

    def test_column_order_is_tuple(self):
        """Blueprint.column_order should be a tuple (immutable)."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        assert isinstance(molded.blueprint.column_order, tuple)

    def test_ptypes_frozen(self):
        """Blueprint.ptypes should be MappingProxyType."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        assert isinstance(molded.blueprint.ptypes, MappingProxyType)

    def test_cannot_mutate_roles(self):
        """Mutating Blueprint.roles should raise TypeError."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        with pytest.raises(TypeError):
            molded.blueprint.roles["new_role"] = ["z"]

    def test_cannot_mutate_factor_levels(self):
        """Mutating Blueprint.factor_levels should raise TypeError."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "cat": ["A", "B", "C"],
            }
        )
        molded = mold("y ~ x + cat", data)

        with pytest.raises(TypeError):
            molded.blueprint.factor_levels["cat_new"] = ("D",)

    def test_cannot_set_blueprint_attribute(self):
        """Setting attributes on frozen Blueprint should raise FrozenInstanceError."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        with pytest.raises(AttributeError):
            molded.blueprint.formula = "y ~ x2"

    def test_roles_values_are_tuples(self):
        """Lists in roles should be converted to tuples."""
        bp = Blueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x"]},
            factor_levels={},
            column_order=["x"],
            ptypes={"x": "float64"},
        )
        # The lists should have been converted to tuples
        assert isinstance(bp.roles["outcome"], tuple)
        assert isinstance(bp.roles["predictor"], tuple)

    def test_factor_levels_values_are_tuples(self):
        """Lists in factor_levels should be converted to tuples."""
        bp = Blueprint(
            formula="y ~ x + cat",
            roles={"outcome": ["y"], "predictor": ["x", "cat"]},
            factor_levels={"cat": ["A", "B", "C"]},
            column_order=["x"],
            ptypes={"x": "float64"},
        )
        assert isinstance(bp.factor_levels["cat"], tuple)

    def test_deep_freeze_with_dict_constructor(self):
        """Direct Blueprint construction with dicts should deep-freeze."""
        bp = Blueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x"]},
            factor_levels={},
            column_order=["x"],
            ptypes={"x": "float64"},
        )
        assert isinstance(bp.roles, MappingProxyType)
        assert isinstance(bp.ptypes, MappingProxyType)
        assert isinstance(bp.column_order, tuple)


# ============================================================================
# mold() Dot Notation Tests
# ============================================================================


class TestMoldDotNotation:
    """Test mold() with dot notation formula."""

    def test_dot_notation_basic(self):
        """Test 'y ~ .' selects all columns except outcome."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x1": [10, 20, 30],
                "x2": [100, 200, 300],
            }
        )
        molded = mold("y ~ .", data)

        assert "x1" in molded.predictors.columns
        assert "x2" in molded.predictors.columns
        assert "y" not in molded.predictors.columns

    def test_dot_notation_excludes_datetime(self):
        """Test that dot notation auto-excludes datetime columns."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "date": pd.date_range("2020-01-01", periods=3),
            }
        )
        molded = mold("y ~ .", data)

        # datetime should be excluded
        predictor_cols = [c for c in molded.predictors.columns if c != "Intercept"]
        assert "x" in predictor_cols
        assert "date" not in predictor_cols

    def test_dot_notation_with_mixed_types(self):
        """Test dot notation with numeric and categorical columns."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "x1": [10, 20, 30, 40],
                "cat": ["A", "B", "A", "B"],
            }
        )
        molded = mold("y ~ .", data)

        assert "x1" in molded.predictors.columns
        assert "cat" in molded.blueprint.factor_levels


# ============================================================================
# Datetime Resolution (regression: non-ns datetime64 dtypes, e.g. DuckDB's
# read_sql() which returns datetime64[us])
# ============================================================================


class TestMoldDatetimeResolutionRegression:
    """
    Regression test for silent corruption of datetime-derived numeric
    features on non-nanosecond datetime64 dtypes.

    Previously `_convert_datetime_columns()` computed
    `pd.to_datetime(col).astype('int64') // 10**9 // 86400`, which assumes
    the underlying datetime64 storage unit is nanoseconds. pandas 2.x does
    not guarantee ns resolution (e.g. DuckDB's `.df()` -> datetime64[us]),
    so on a [us] column the cast yielded microseconds-since-epoch, and
    dividing by 10**9 (meant for ns->s) mis-scaled the value by 1000x,
    collapsing distinct calendar dates into the same integer with no
    error/warning raised anywhere.
    """

    EXPECTED_EPOCH_DAYS = [19723.0, 19724.0, 19725.0, 19726.0, 19727.0]

    @pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
    def test_mold_datetime_epoch_days_resolution_agnostic(self, unit):
        """mold() must produce the same epoch-day values regardless of the
        datetime64 storage resolution of the input column."""
        dates = pd.to_datetime(
            ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        ).astype(f"datetime64[{unit}]")
        data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "d": dates})
        assert data["d"].dtype == f"datetime64[{unit}]"

        molded = mold("y ~ d", data)

        assert molded.predictors["d"].tolist() == self.EXPECTED_EPOCH_DAYS
        # distinct calendar dates must not collapse to a single value
        assert len(set(molded.predictors["d"].tolist())) == 5

    def test_mold_datetime_us_resolution_matches_ns_resolution(self):
        """The microsecond-resolution path (DuckDB's read_sql()) must agree
        exactly with the historically-correct nanosecond path."""
        raw_dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        data_ns = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "d": pd.to_datetime(raw_dates).astype("datetime64[ns]"),
            }
        )
        data_us = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "d": pd.to_datetime(raw_dates).astype("datetime64[us]"),
            }
        )

        molded_ns = mold("y ~ d", data_ns)
        molded_us = mold("y ~ d", data_us)

        assert molded_ns.predictors["d"].tolist() == molded_us.predictors["d"].tolist()

    def test_forge_datetime_us_resolution_matches_train_time_blueprint(self):
        """forge() (predict-time) must apply the same resolution-agnostic
        conversion mold() (train-time) used, even when new_data's datetime64
        resolution differs from what the blueprint was trained on."""
        train_data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "d": pd.to_datetime(
                    ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
                ).astype("datetime64[ns]"),
            }
        )
        molded = mold("y ~ d", train_data)

        new_data = pd.DataFrame(
            {
                "d": pd.to_datetime(["2024-02-01", "2024-02-02"]).astype("datetime64[us]"),
            }
        )
        forged = forge(new_data, molded.blueprint)

        assert forged.predictors["d"].tolist() == [19754.0, 19755.0]


# ============================================================================
# NaN in Categoricals
# ============================================================================


class TestMoldNaNValidation:
    """Test mold() validation of NaN values in categorical columns."""

    def test_nan_in_categorical_raises_error(self):
        """NaN in categorical column should raise ValueError."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "cat": ["A", None, "C"],
            }
        )
        with pytest.raises(ValueError, match="NaN"):
            mold("y ~ x + cat", data)

    def test_nan_in_object_column_raises_error(self):
        """NaN in object-type column should raise ValueError."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "cat": ["A", "B", np.nan, "D"],
            }
        )
        with pytest.raises(ValueError, match="NaN"):
            mold("y ~ cat", data)

    def test_nan_in_numeric_column_is_allowed(self):
        """NaN in numeric column should NOT raise for categoricals check."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4, 5],
                "x": [10, np.nan, 30, 40, 50],
            }
        )
        # Should NOT raise ValueError about categoricals - NaN in numeric is OK
        # (formulaic may drop NaN rows, but the categorical check doesn't trigger)
        molded = mold("y ~ x", data)
        # formulaic drops rows with NaN, so we get 4 rows
        assert len(molded.predictors) == 4
        assert "x" in molded.predictors.columns

    def test_error_message_includes_column_name(self):
        """Error message should name the column with NaN values."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "region": ["East", None, "West"],
            }
        )
        with pytest.raises(ValueError, match="region"):
            mold("y ~ x + region", data)

    def test_error_message_includes_nan_count(self):
        """Error message should include count of NaN values."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "cat": ["A", None, None, "D"],
            }
        )
        with pytest.raises(ValueError, match="2 NaN"):
            mold("y ~ cat", data)


# ============================================================================
# All-NaN Column Warnings
# ============================================================================


class TestMoldAllNaNWarning:
    """Test mold() warnings for all-NaN columns."""

    def test_all_nan_column_warns(self):
        """All-NaN column should produce a warning."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3],
                "x": [10, 20, 30],
                "empty": [np.nan, np.nan, np.nan],
            }
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mold("y ~ x", data)
            nan_warnings = [x for x in w if "NaN" in str(x.message)]
            assert len(nan_warnings) >= 1


# ============================================================================
# forge() Type Validation
# ============================================================================


class TestForgeTypeValidation:
    """Test forge() input type validation."""

    def test_forge_rejects_non_dataframe(self):
        """forge() should raise TypeError if new_data is not a DataFrame."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        with pytest.raises(TypeError, match="DataFrame"):
            forge({"x": [10]}, molded.blueprint)

    def test_forge_rejects_numpy_array(self):
        """forge() should raise TypeError if new_data is a numpy array."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        with pytest.raises(TypeError, match="DataFrame"):
            forge(np.array([[10], [20]]), molded.blueprint)

    def test_forge_rejects_series(self):
        """forge() should raise TypeError if new_data is a Series."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        with pytest.raises(TypeError, match="DataFrame"):
            forge(pd.Series([10, 20]), molded.blueprint)


# ============================================================================
# mold() Type Validation
# ============================================================================


class TestMoldTypeValidation:
    """Test mold() input type validation."""

    def test_mold_rejects_non_dataframe(self):
        """mold() should raise TypeError if data is not a DataFrame."""
        with pytest.raises(TypeError, match="DataFrame"):
            mold("y ~ x", {"y": [1, 2], "x": [10, 20]})

    def test_mold_rejects_numpy_array(self):
        """mold() should raise TypeError if data is a numpy array."""
        with pytest.raises(TypeError, match="DataFrame"):
            mold("y ~ x", np.array([[1, 10], [2, 20]]))


# ============================================================================
# Empty DataFrame Edge Cases (Task T6)
# ============================================================================


class TestEmptyDataFrameEdgeCases:
    """Test handling of empty DataFrames in mold() and forge()."""

    def test_mold_empty_dataframe_produces_empty_output(self):
        """mold() with empty DataFrame should produce empty outputs."""
        data = pd.DataFrame({"y": pd.Series(dtype="float64"), "x": pd.Series(dtype="float64")})
        molded = mold("y ~ x", data)
        assert len(molded.predictors) == 0
        assert len(molded.outcomes) == 0
        assert "x" in molded.predictors.columns

    def test_forge_empty_dataframe(self):
        """forge() with empty DataFrame should handle gracefully."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        empty_test = pd.DataFrame({"x": pd.Series(dtype="float64")})
        forged = forge(empty_test, molded.blueprint)
        assert len(forged.predictors) == 0
        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    def test_mold_single_row(self):
        """mold() with single-row DataFrame should work."""
        data = pd.DataFrame({"y": [1.0], "x1": [10.0], "x2": [5.0]})
        molded = mold("y ~ x1 + x2", data)

        assert len(molded.outcomes) == 1
        assert len(molded.predictors) == 1
        assert "x1" in molded.predictors.columns
        assert "x2" in molded.predictors.columns

    def test_forge_single_row(self):
        """forge() with single-row DataFrame should work."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        single = pd.DataFrame({"x": [15.0]})
        forged = forge(single, molded.blueprint)
        assert len(forged.predictors) == 1

    def test_mold_preserves_outcome_values(self):
        """mold() should preserve actual outcome values."""
        data = pd.DataFrame({"y": [10.5, 20.3, 30.7], "x": [1, 2, 3]})
        molded = mold("y ~ x", data)

        assert list(molded.outcomes["y"]) == [10.5, 20.3, 30.7]

    def test_forge_preserves_predictor_values(self):
        """forge() should preserve actual predictor values."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        test = pd.DataFrame({"x": [15.0, 25.0]})
        forged = forge(test, molded.blueprint)
        assert list(forged.predictors["x"]) == [15.0, 25.0]


# ============================================================================
# I() Transformations
# ============================================================================


class TestMoldTransformations:
    """Test mold() with I() transformations in formula."""

    def test_squared_term(self):
        """Test I(x**2) creates squared predictor."""
        data = pd.DataFrame({"y": [1, 4, 9, 16], "x": [1.0, 2.0, 3.0, 4.0]})
        molded = mold("y ~ x + I(x**2)", data)

        # Should have Intercept, x, and I(x**2)
        assert "x" in molded.predictors.columns
        assert len(molded.predictors.columns) >= 3  # Intercept + x + x^2

    def test_interaction_term(self):
        """Test I(x1*x2) creates interaction predictor."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "x1": [1.0, 2.0, 3.0, 4.0],
                "x2": [10.0, 20.0, 30.0, 40.0],
            }
        )
        molded = mold("y ~ x1 + x2 + I(x1*x2)", data)

        assert len(molded.predictors.columns) >= 4  # Intercept + x1 + x2 + interaction


# ============================================================================
# Multiple Predictors and Complex Formulas
# ============================================================================


class TestMoldComplexFormulas:
    """Test mold() with complex formula specifications."""

    def test_no_intercept_formula(self):
        """Test formula without intercept."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data, intercept=False)

        assert "Intercept" not in molded.predictors.columns
        assert "x" in molded.predictors.columns

    def test_multiple_categorical_variables(self):
        """Test mold() with multiple categorical predictors."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4, 5, 6],
                "x": [10, 20, 30, 40, 50, 60],
                "cat1": ["A", "B", "A", "B", "A", "B"],
                "cat2": ["X", "Y", "X", "Y", "X", "Y"],
            }
        )
        molded = mold("y ~ x + cat1 + cat2", data)

        assert "cat1" in molded.blueprint.factor_levels
        assert "cat2" in molded.blueprint.factor_levels

    def test_indicators_none_mode(self):
        """Test indicators='none' keeps categorical as label-encoded."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "x": [10, 20, 30, 40],
                "cat": ["A", "B", "A", "B"],
            }
        )
        molded = mold("y ~ x + cat", data, indicators="none")

        # Should have cat as single column (label-encoded), not one-hot
        assert "cat" in molded.predictors.columns

    def test_formula_with_plus(self):
        """Test formula with multiple terms joined by +."""
        data = pd.DataFrame(
            {
                "y": [1, 2, 3, 4, 5],
                "a": [10, 20, 30, 40, 50],
                "b": [5, 15, 25, 35, 45],
                "c": [100, 200, 300, 400, 500],
            }
        )
        molded = mold("y ~ a + b + c", data)

        assert "a" in molded.predictors.columns
        assert "b" in molded.predictors.columns
        assert "c" in molded.predictors.columns


# ============================================================================
# forge() Column Alignment
# ============================================================================


class TestForgeColumnAlignment:
    """Test forge() column alignment with blueprint."""

    def test_forge_matches_column_order(self):
        """Forged predictors must have same column order as molded."""
        train = pd.DataFrame(
            {
                "y": [1, 2, 3, 4],
                "x1": [10, 20, 30, 40],
                "x2": [100, 200, 300, 400],
            }
        )
        molded = mold("y ~ x1 + x2", train)

        # Provide test data with columns in different order
        test = pd.DataFrame({"x2": [150, 250], "x1": [15, 25]})
        forged = forge(test, molded.blueprint)

        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    def test_forge_with_extra_columns_in_data(self):
        """forge() should ignore extra columns not in blueprint."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        # Test data has extra column 'z'
        test = pd.DataFrame({"x": [15], "z": [999]})
        forged = forge(test, molded.blueprint)

        assert "z" not in forged.predictors.columns
        assert list(forged.predictors.columns) == list(molded.predictors.columns)

    def test_forge_outcomes_true(self):
        """forge() with outcomes=True extracts outcome column."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        test = pd.DataFrame({"y": [4, 5], "x": [40, 50]})
        forged = forge(test, molded.blueprint, outcomes=True)

        assert forged.outcomes is not None
        assert len(forged.outcomes) == 2
        assert list(forged.outcomes.columns) == ["y"]

    def test_forge_outcomes_false(self):
        """forge() with outcomes=False returns None for outcomes."""
        train = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", train)

        test = pd.DataFrame({"x": [15]})
        forged = forge(test, molded.blueprint, outcomes=False)

        assert forged.outcomes is None


# ============================================================================
# Blueprint Validation
# ============================================================================


class TestBlueprintValidation:
    """Test Blueprint validation rules."""

    def test_valid_roles_accepted(self):
        """All valid roles should be accepted."""
        for role_set in [
            {"outcome": ["y"], "predictor": ["x"]},
            {"outcome": ["y"], "predictor": ["x"], "time_index": ["date"]},
            {"outcome": ["y"], "predictor": ["x"], "group": ["g"]},
        ]:
            bp = Blueprint(
                formula="y ~ x",
                roles=role_set,
                factor_levels={},
                column_order=["x"],
                ptypes={"x": "float64"},
            )
            assert bp.formula == "y ~ x"

    def test_invalid_indicators_rejected(self):
        """Invalid indicators value should raise ValueError."""
        with pytest.raises(ValueError, match="indicators must be"):
            Blueprint(
                formula="y ~ x",
                roles={"outcome": ["y"], "predictor": ["x"]},
                factor_levels={},
                column_order=["x"],
                ptypes={"x": "float64"},
                indicators="one_hot",
            )

    def test_blueprint_stores_formula(self):
        """Blueprint should store the original formula."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)
        assert molded.blueprint.formula == "y ~ x"

    def test_blueprint_stores_intercept_flag(self):
        """Blueprint should store intercept setting."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})

        m1 = mold("y ~ x", data, intercept=True)
        m2 = mold("y ~ x", data, intercept=False)

        assert m1.blueprint.intercept is True
        assert m2.blueprint.intercept is False

    def test_blueprint_model_spec_not_none(self):
        """Blueprint.model_spec should be populated by mold()."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        assert molded.blueprint.model_spec is not None

    def test_blueprint_outcome_spec_not_none(self):
        """Blueprint.outcome_spec should be populated by mold()."""
        data = pd.DataFrame({"y": [1, 2, 3], "x": [10, 20, 30]})
        molded = mold("y ~ x", data)

        assert molded.blueprint.outcome_spec is not None


# ============================================================================
# MoldedData Validation
# ============================================================================


class TestMoldedDataValidation:
    """Test MoldedData dataclass validation."""

    def test_length_mismatch_raises(self):
        """MoldedData should reject outcomes/predictors length mismatch."""
        bp = Blueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x"]},
            factor_levels={},
            column_order=["x"],
            ptypes={"x": "float64"},
        )
        with pytest.raises(ValueError, match="same length"):
            MoldedData(
                outcomes=pd.DataFrame({"y": [1, 2, 3]}),
                predictors=pd.DataFrame({"x": [10, 20]}),
                blueprint=bp,
            )

    def test_none_outcomes_allowed(self):
        """MoldedData should allow None outcomes (prediction mode)."""
        bp = Blueprint(
            formula="y ~ x",
            roles={"outcome": ["y"], "predictor": ["x"]},
            factor_levels={},
            column_order=["x"],
            ptypes={"x": "float64"},
        )
        md = MoldedData(
            outcomes=None,
            predictors=pd.DataFrame({"x": [10, 20, 30]}),
            blueprint=bp,
        )
        assert md.outcomes is None
        assert len(md.predictors) == 3
