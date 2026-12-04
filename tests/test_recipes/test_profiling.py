"""Tests for py_recipes.profiling.DataProfile."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.profiling import DataProfile, ColumnProfile, ProfileWarning

# ------------------------------------------------------------------ #
#  Fixtures
# ------------------------------------------------------------------ #


@pytest.fixture
def mixed_df():
    """DataFrame with numeric, categorical, datetime, and missing values."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "num1": np.random.randn(n),
            "num2": np.random.rand(n) * 100,
            "cat1": np.random.choice(["a", "b", "c"], size=n),
            "cat2": np.random.choice(["x", "y"], size=n),
            "dt": pd.date_range("2020-01-01", periods=n, freq="D"),
            "with_na": np.where(np.random.rand(n) > 0.7, np.nan, np.random.randn(n)),
        }
    )


@pytest.fixture
def numeric_df():
    """All-numeric DataFrame."""
    np.random.seed(0)
    return pd.DataFrame(
        {
            "a": np.random.randn(50),
            "b": np.random.randn(50) * 10 + 5,
            "c": np.random.exponential(2, 50),
        }
    )


@pytest.fixture
def categorical_heavy_df():
    """Mostly categorical DataFrame."""
    np.random.seed(1)
    return pd.DataFrame(
        {
            "cat_low": np.random.choice(["yes", "no"], size=80),
            "cat_high": [f"val_{i}" for i in range(80)],
            "cat_med": np.random.choice([f"g{i}" for i in range(15)], size=80),
        }
    )


@pytest.fixture
def timeseries_df():
    """Time series DataFrame."""
    dates = pd.date_range("2023-01-01", periods=60, freq="MS")
    return pd.DataFrame(
        {
            "date": dates,
            "value": np.sin(np.arange(60) * 0.3) * 10 + 50,
        }
    )


# ------------------------------------------------------------------ #
#  Tests
# ------------------------------------------------------------------ #


class TestDataProfileBasics:
    def test_init_with_valid_df(self, mixed_df):
        profile = DataProfile(mixed_df)
        assert profile.n_rows == 100
        assert profile.n_cols == 6

    def test_init_rejects_non_dataframe(self):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            DataProfile([1, 2, 3])

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        profile = DataProfile(df)
        assert profile.n_rows == 0
        assert profile.n_cols == 0
        assert len(profile.columns) == 0

    def test_single_column(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        profile = DataProfile(df)
        assert profile.n_cols == 1
        assert "x" in profile.columns

    def test_column_profiles_populated(self, mixed_df):
        profile = DataProfile(mixed_df)
        assert len(profile.columns) == 6
        for col in mixed_df.columns:
            assert col in profile.columns
            assert isinstance(profile.columns[col], ColumnProfile)


class TestNumericProfiling:
    def test_numeric_stats(self, numeric_df):
        profile = DataProfile(numeric_df)
        p = profile.columns["a"]
        assert p.inferred_type == "numeric"
        assert p.mean is not None
        assert p.std is not None
        assert p.min is not None
        assert p.max is not None
        assert p.median is not None
        assert p.q25 is not None
        assert p.q75 is not None
        assert p.skewness is not None
        assert p.kurtosis is not None

    def test_numeric_stats_values(self, numeric_df):
        profile = DataProfile(numeric_df)
        p = profile.columns["a"]
        actual_mean = numeric_df["a"].mean()
        assert abs(p.mean - actual_mean) < 1e-10

    def test_missing_stats(self, mixed_df):
        profile = DataProfile(mixed_df)
        p = profile.columns["with_na"]
        assert p.missing_count > 0
        assert p.missing_pct > 0

    def test_no_missing(self, numeric_df):
        profile = DataProfile(numeric_df)
        for col in numeric_df.columns:
            assert profile.columns[col].missing_count == 0
            assert profile.columns[col].missing_pct == 0.0


class TestCategoricalProfiling:
    def test_categorical_detection(self, categorical_heavy_df):
        profile = DataProfile(categorical_heavy_df)
        assert profile.columns["cat_low"].inferred_type == "categorical"

    def test_high_cardinality_categorical(self, categorical_heavy_df):
        profile = DataProfile(categorical_heavy_df)
        # cat_high has 80 unique values in 80 rows, detected as id
        p = profile.columns["cat_high"]
        assert p.inferred_type == "id"

    def test_top_values(self, categorical_heavy_df):
        profile = DataProfile(categorical_heavy_df)
        p = profile.columns["cat_low"]
        assert p.top_values is not None
        assert "yes" in p.top_values or "no" in p.top_values

    def test_cardinality(self, categorical_heavy_df):
        profile = DataProfile(categorical_heavy_df)
        p = profile.columns["cat_low"]
        assert p.cardinality == 2


class TestDatetimeProfiling:
    def test_datetime_detection(self, timeseries_df):
        profile = DataProfile(timeseries_df)
        p = profile.columns["date"]
        assert p.inferred_type == "datetime"

    def test_datetime_range(self, timeseries_df):
        profile = DataProfile(timeseries_df)
        p = profile.columns["date"]
        assert p.min_date is not None
        assert p.max_date is not None

    def test_frequency_detection(self, timeseries_df):
        profile = DataProfile(timeseries_df)
        p = profile.columns["date"]
        assert p.frequency_detected == "monthly"


class TestTypeInference:
    def test_boolean_detection(self):
        df = pd.DataFrame({"flag": [True, False, True, False, True]})
        profile = DataProfile(df)
        assert profile.columns["flag"].inferred_type == "boolean"

    def test_id_detection_numeric(self):
        df = pd.DataFrame({"id": list(range(20))})
        profile = DataProfile(df)
        assert profile.columns["id"].inferred_type == "id"

    def test_small_int_not_id(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        profile = DataProfile(df)
        # Only 3 rows, not enough to flag as id
        assert profile.columns["x"].inferred_type == "numeric"


class TestCorrelations:
    def test_correlations_computed(self, numeric_df):
        profile = DataProfile(numeric_df)
        assert profile.correlations is not None
        assert isinstance(profile.correlations, pd.DataFrame)
        assert "a" in profile.correlations.columns

    def test_correlations_none_for_single_numeric(self):
        df = pd.DataFrame({"x": [1, 2, 3], "cat": ["a", "b", "c"]})
        profile = DataProfile(df)
        assert profile.correlations is None

    def test_diagonal_is_one(self, numeric_df):
        profile = DataProfile(numeric_df)
        for col in profile.correlations.columns:
            assert abs(profile.correlations.loc[col, col] - 1.0) < 1e-10


class TestWarnings:
    def test_high_missing_warning(self):
        df = pd.DataFrame(
            {
                "x": [1.0] * 20 + [np.nan] * 80,
            }
        )
        profile = DataProfile(df)
        warning_cols = [w.column for w in profile.warnings if w.category == "missing"]
        assert "x" in warning_cols

    def test_constant_column_warning(self):
        df = pd.DataFrame({"const": [5] * 50, "vary": range(50)})
        profile = DataProfile(df)
        warning_cols = [w.column for w in profile.warnings if w.category == "constant"]
        assert "const" in warning_cols

    def test_skewness_warning(self):
        np.random.seed(99)
        df = pd.DataFrame({"skewed": np.random.exponential(0.5, 200) ** 3})
        profile = DataProfile(df)
        dist_warnings = [w for w in profile.warnings if w.category == "distribution"]
        assert len(dist_warnings) > 0

    def test_no_warnings_for_clean_data(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "x": np.random.randn(50),
                "y": np.random.randn(50),
            }
        )
        profile = DataProfile(df)
        # May have some distribution warnings but no missing/constant/cardinality
        severe_warnings = [
            w
            for w in profile.warnings
            if w.category in ("missing", "constant", "cardinality", "id")
        ]
        assert len(severe_warnings) == 0


class TestSummary:
    def test_summary_returns_dataframe(self, mixed_df):
        profile = DataProfile(mixed_df)
        summary = profile.summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 6

    def test_summary_columns(self, mixed_df):
        profile = DataProfile(mixed_df)
        summary = profile.summary()
        expected_cols = [
            "column",
            "dtype",
            "inferred_type",
            "count",
            "missing_count",
            "missing_pct",
            "unique_count",
            "unique_pct",
            "mean",
            "std",
            "min",
            "max",
            "median",
            "q25",
            "q75",
            "skewness",
            "kurtosis",
        ]
        for col in expected_cols:
            assert col in summary.columns, f"Missing column: {col}"


class TestSerialization:
    def test_to_dict(self, mixed_df):
        profile = DataProfile(mixed_df)
        d = profile.to_dict()
        assert isinstance(d, dict)
        assert d["n_rows"] == 100
        assert d["n_cols"] == 6
        assert "columns" in d
        assert "warnings" in d
        assert len(d["columns"]) == 6

    def test_to_html(self, mixed_df):
        profile = DataProfile(mixed_df)
        html = profile.to_html()
        assert isinstance(html, str)
        assert "<html>" in html
        assert "Data Profile" in html
        assert "Column Summary" in html

    def test_to_dict_has_correlations(self, numeric_df):
        profile = DataProfile(numeric_df)
        d = profile.to_dict()
        assert "correlations" in d


class TestEdgeCases:
    def test_all_missing_column(self):
        df = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
        profile = DataProfile(df)
        p = profile.columns["x"]
        assert p.missing_count == 3
        assert p.missing_pct == 100.0

    def test_single_row(self):
        df = pd.DataFrame({"a": [1], "b": ["x"]})
        profile = DataProfile(df)
        assert profile.n_rows == 1
        assert profile.columns["a"].mean == 1.0

    def test_mixed_types_in_object_column(self):
        df = pd.DataFrame({"mixed": [1, "two", 3.0, None, "five"]})
        profile = DataProfile(df)
        assert profile.columns["mixed"].inferred_type in ("categorical", "datetime")
