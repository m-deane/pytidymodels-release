"""
Tests for MCP data management tools (load_dataset, explore_dataset,
profile_for_modeling, transform_dataset, list_registered_datasets,
list_datasets_info).
"""

import os

import numpy as np
import pandas as pd
import pytest


from py_mcp.tools.data import (
    load_dataset,
    explore_dataset,
    profile_for_modeling,
    transform_dataset,
    list_registered_datasets,
    list_datasets_info,
)
from py_mcp.errors import MCPToolError

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10)


# ---------------------------------------------------------------------------
# load_dataset tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestLoadDataset:
    """Tests for the load_dataset tool."""

    def test_load_from_csv_string(self):
        ctx = make_mock_ctx()
        result = load_dataset(ctx=ctx, csv_data="a,b\n1,2\n3,4", name="test")

        assert "Dataset loaded" in result
        assert "2 rows x 2 columns" in result
        assert "a" in result
        assert "b" in result

    def test_load_from_file_path(self):
        ctx = make_mock_ctx()
        path = os.path.join(FIXTURES_DIR, "regression.csv")
        result = load_dataset(ctx=ctx, file_path=path, name="regression")

        assert "Dataset loaded" in result
        assert "30 rows x 4 columns" in result
        assert "y" in result
        assert "x1" in result

    def test_load_timeseries_file(self):
        ctx = make_mock_ctx()
        path = os.path.join(FIXTURES_DIR, "timeseries.csv")
        result = load_dataset(ctx=ctx, file_path=path, name="ts")

        assert "Dataset loaded" in result
        assert "30 rows x 4 columns" in result
        assert "date" in result
        assert "value" in result

    def test_error_neither_source(self):
        ctx = make_mock_ctx()
        with pytest.raises(Exception, match="No data source provided"):
            load_dataset(ctx=ctx)

    def test_error_both_sources(self):
        ctx = make_mock_ctx()
        path = os.path.join(FIXTURES_DIR, "regression.csv")
        with pytest.raises(Exception, match="not both"):
            load_dataset(ctx=ctx, csv_data="a,b\n1,2", file_path=path)

    def test_error_file_not_found(self):
        ctx = make_mock_ctx()
        inside_missing = os.path.join(FIXTURES_DIR, "does_not_exist.csv")
        with pytest.raises(Exception, match="File not found"):
            load_dataset(ctx=ctx, file_path=inside_missing)

    def test_rejects_csv_outside_data_root(self, tmp_path):
        """A real CSV outside MCP_DATA_ROOT is refused, never loaded."""
        from py_mcp.errors import MCPToolError

        outside = tmp_path / "secret.csv"
        outside.write_text("a,b\n1,2\n3,4\n")
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError) as existing:
            load_dataset(ctx=ctx, file_path=str(outside))
        assert len(ctx.lifespan_context.datasets) == 0

        # The message must be identical for a path that does not exist, so the
        # error never reveals whether a file outside the root exists.
        with pytest.raises(MCPToolError) as missing:
            load_dataset(ctx=ctx, file_path=str(tmp_path / "nope.csv"))
        assert str(existing.value) == str(missing.value)
        assert str(outside) not in str(existing.value)

    def test_rejects_traversal_and_symlink_escape(self, tmp_path):
        from py_mcp.errors import MCPToolError

        outside = tmp_path / "secret.csv"
        outside.write_text("a,b\n1,2\n")
        link = os.path.join(FIXTURES_DIR, "_escape_link.csv")
        os.symlink(outside, link)
        try:
            ctx = make_mock_ctx()
            with pytest.raises(MCPToolError):
                load_dataset(ctx=ctx, file_path=link)
            with pytest.raises(MCPToolError):
                load_dataset(
                    ctx=ctx,
                    file_path=os.path.join(FIXTURES_DIR, "..", "..", "..", "pyproject.toml"),
                )
        finally:
            os.unlink(link)

    def test_date_column_parsing(self):
        ctx = make_mock_ctx()
        csv = "date,val\n2024-01-01,10\n2024-01-02,20"
        result = load_dataset(ctx=ctx, csv_data=csv, name="dated", date_columns=["date"])

        assert "Dataset loaded" in result
        # Date column should be parsed as datetime
        dataset_id = _extract_dataset_id(result)
        df = ctx.lifespan_context.datasets.get(dataset_id)
        assert str(df["date"].dtype).startswith("datetime")

    def test_dataset_id_returned_and_retrievable(self):
        ctx = make_mock_ctx()
        result = load_dataset(ctx=ctx, csv_data="x,y\n1,2\n3,4", name="check")

        dataset_id = _extract_dataset_id(result)
        assert dataset_id is not None

        # Should be retrievable from registry
        df = ctx.lifespan_context.datasets.get(dataset_id)
        assert len(df) == 2
        assert list(df.columns) == ["x", "y"]


# ---------------------------------------------------------------------------
# explore_dataset tests
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestExploreDataset:
    """Tests for the explore_dataset tool."""

    def _load_regression(self, ctx):
        """Helper: load regression fixture and return dataset_id."""
        path = os.path.join(FIXTURES_DIR, "regression.csv")
        result = load_dataset(ctx=ctx, file_path=path, name="reg")
        return _extract_dataset_id(result)

    def test_explore_valid_dataset(self):
        ctx = make_mock_ctx()
        did = self._load_regression(ctx)

        result = explore_dataset(ctx=ctx, dataset_id=did)

        assert "30 rows x 4 columns" in result
        assert "Column Types" in result
        assert "Numeric Summary" in result
        assert "y" in result
        assert "x1" in result

    def test_explore_invalid_dataset_id(self):
        ctx = make_mock_ctx()
        with pytest.raises(Exception, match="not found"):
            explore_dataset(ctx=ctx, dataset_id="nonexistent_id")

    def test_explore_with_correlations(self):
        ctx = make_mock_ctx()
        did = self._load_regression(ctx)

        result = explore_dataset(ctx=ctx, dataset_id=did, include_correlations=True)

        assert "Correlation Matrix" in result

    def test_explore_without_correlations(self):
        ctx = make_mock_ctx()
        did = self._load_regression(ctx)

        result = explore_dataset(ctx=ctx, dataset_id=did, include_correlations=False)

        assert "Correlation Matrix" not in result

    def test_explore_shows_null_counts(self):
        ctx = make_mock_ctx()
        # Load data with no nulls
        did = self._load_regression(ctx)
        result = explore_dataset(ctx=ctx, dataset_id=did)

        # Should show null column in the dtypes table
        assert "Nulls" in result


# ---------------------------------------------------------------------------
# New tests: load_dataset edge cases
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestLoadDatasetEdgeCases:
    """Edge case tests for load_dataset."""

    def test_load_csv_string_multiline(self):
        """Load from a multi-line CSV string with various data types."""
        ctx = make_mock_ctx()
        csv = "name,age,score\nalice,30,95.5\nbob,25,88.0\ncharlie,35,92.3"
        result = load_dataset(ctx=ctx, csv_data=csv, name="multi")

        assert "Dataset loaded" in result
        assert "3 rows x 3 columns" in result
        assert "name" in result
        assert "age" in result
        assert "score" in result

    def test_load_csv_string_single_column(self):
        """Load CSV with a single column."""
        ctx = make_mock_ctx()
        csv = "values\n10\n20\n30"
        result = load_dataset(ctx=ctx, csv_data=csv, name="single_col")

        assert "Dataset loaded" in result
        assert "3 rows x 1 columns" in result


# ---------------------------------------------------------------------------
# New tests: explore_dataset with NaN
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestExploreWithNans:
    """Test explore_dataset with NaN-containing data."""

    def test_explore_with_nan_columns(self):
        """Explore dataset that has NaN values in some columns."""
        ctx = make_mock_ctx()
        df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, np.nan, 4.0, 5.0],
                "x2": [10.0, np.nan, 30.0, np.nan, 50.0],
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="nan_data")

        result = explore_dataset(ctx=ctx, dataset_id=did)

        assert "5 rows x 3 columns" in result
        assert "Column Types" in result
        assert "Nulls" in result
        # Should show non-zero null counts
        assert "1" in result  # x1 has 1 NaN
        assert "2" in result  # x2 has 2 NaNs

    def test_explore_all_nan_column(self):
        """Explore dataset with an all-NaN column shows warning."""
        ctx = make_mock_ctx()
        df = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0, 4.0],
                "all_nan": [np.nan, np.nan, np.nan, np.nan],
                "y": [1.0, 2.0, 3.0, 4.0],
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="all_nan_data")

        result = explore_dataset(ctx=ctx, dataset_id=did)

        assert "4 rows x 3 columns" in result
        # Should warn about all-NaN columns
        assert "all_nan" in result
        assert "Warning" in result or "4" in result  # 4 NaN count for all_nan column


# ---------------------------------------------------------------------------
# New tests: profile_for_modeling
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestProfileForModeling:
    """Tests for profile_for_modeling tool."""

    def test_profile_timeseries(self):
        """Profile detects time series data from date column."""
        ctx = make_mock_ctx()
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "value": np.random.randn(50) + 10,
                "x1": np.random.randn(50),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="ts_profile")

        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="value")

        assert "Data Profile" in result
        assert "time_series" in result
        assert "value" in result
        assert "Recommendations" in result
        # Should recommend TS-specific steps and models
        assert "arima_reg" in result or "time_series_cv" in result

    def test_profile_panel(self):
        """Profile detects panel data with group + date columns."""
        ctx = make_mock_ctx()
        groups = ["A"] * 25 + ["B"] * 25
        dates = list(pd.date_range("2020-01-01", periods=25, freq="D")) * 2
        df = pd.DataFrame(
            {
                "date": dates,
                "group": groups,
                "value": np.random.randn(50) + 10,
                "x1": np.random.randn(50),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="panel_profile")

        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="value")

        assert "Data Profile" in result
        assert "panel" in result
        assert "Group columns" in result or "group" in result.lower()

    def test_profile_cross_sectional(self):
        """Profile detects cross-sectional data (no date column)."""
        ctx = make_mock_ctx()
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "y": np.random.randn(40),
                "x1": np.random.randn(40),
                "x2": np.random.randn(40),
            }
        )
        did = ctx.lifespan_context.datasets.register(df, name="cross_profile")

        result = profile_for_modeling(ctx=ctx, dataset_id=did, target="y")

        assert "Data Profile" in result
        assert "cross_sectional" in result
        assert "y" in result


# ---------------------------------------------------------------------------
# New tests: transform_dataset
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestTransformDataset:
    """Tests for transform_dataset tool."""

    def test_transform_cast_type(self):
        """Cast a column from string to float."""
        ctx = make_mock_ctx()
        csv = "val_str,y\n1.5,10\n2.5,20\n3.5,30"
        load_result = load_dataset(ctx=ctx, csv_data=csv, name="cast_data")
        did = _extract_dataset_id(load_result)

        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            cast_types={"val_str": "float64"},
            name="cast_result",
        )

        assert "Transformed dataset" in result
        assert "Cast 1 columns" in result

    def test_transform_filter(self):
        """Filter rows using a query expression."""
        ctx = make_mock_ctx()
        csv = "x,y\n1,10\n2,20\n3,30\n4,40\n5,50"
        load_result = load_dataset(ctx=ctx, csv_data=csv, name="filter_data")
        did = _extract_dataset_id(load_result)

        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            filter_expr="x > 2",
            name="filtered",
        )

        assert "Transformed dataset" in result
        assert "Filtered" in result
        # Should go from 5 to 3 rows
        assert "5" in result  # original rows
        assert "3" in result  # filtered rows

    def test_transform_drop_columns(self):
        """Drop specific columns."""
        ctx = make_mock_ctx()
        csv = "a,b,c\n1,2,3\n4,5,6"
        load_result = load_dataset(ctx=ctx, csv_data=csv, name="drop_data")
        did = _extract_dataset_id(load_result)

        result = transform_dataset(
            ctx=ctx,
            dataset_id=did,
            drop_columns=["c"],
            name="dropped",
        )

        assert "Transformed dataset" in result
        assert "Dropped 1 columns" in result


# ---------------------------------------------------------------------------
# New tests: list_datasets_info
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestListDatasetsInfo:
    """Tests for list_datasets_info tool."""

    def test_list_datasets_info_multiple(self):
        """Register 3 datasets and verify all shown in info output."""
        ctx = make_mock_ctx()

        # Register three datasets
        df1 = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        df2 = pd.DataFrame({"x": [10, 20], "y": [30, 40]})
        df3 = pd.DataFrame({"col1": [1.0], "col2": [2.0], "col3": [3.0]})

        did1 = ctx.lifespan_context.datasets.register(df1, name="ds_one")
        did2 = ctx.lifespan_context.datasets.register(df2, name="ds_two")
        did3 = ctx.lifespan_context.datasets.register(df3, name="ds_three")

        result = list_datasets_info(ctx=ctx)

        assert "Registered Datasets (3)" in result
        assert did1 in result
        assert did2 in result
        assert did3 in result
        # Check column names are present
        assert "a" in result
        assert "x" in result
        assert "col1" in result

    def test_list_datasets_info_empty(self):
        """When no datasets registered, return informative message."""
        ctx = make_mock_ctx()

        result = list_datasets_info(ctx=ctx)

        assert "No datasets registered" in result

    def test_list_registered_datasets_multiple(self):
        """Register datasets and verify list output."""
        ctx = make_mock_ctx()

        df1 = pd.DataFrame({"a": [1, 2]})
        df2 = pd.DataFrame({"b": [3, 4]})
        ctx.lifespan_context.datasets.register(df1, name="first")
        ctx.lifespan_context.datasets.register(df2, name="second")

        result = list_registered_datasets(ctx=ctx)

        assert "Registered Datasets (2)" in result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_dataset_id(load_result: str) -> str:
    """Extract dataset_id from load_dataset markdown output."""
    # Pattern: **Dataset loaded**: `<id>`
    for line in load_result.split("\n"):
        if "Dataset loaded" in line and "`" in line:
            parts = line.split("`")
            if len(parts) >= 2:
                return parts[1]
    raise ValueError(f"Could not extract dataset_id from: {load_result[:200]}")
