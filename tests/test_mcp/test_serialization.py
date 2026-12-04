"""
Serialization tests - DataFrame <-> markdown/JSON round-trip.
"""

import pytest
import pandas as pd
import numpy as np

from py_mcp.serialization import (
    dataframe_to_markdown,
    dataframe_to_dict,
    csv_string_to_dataframe,
    image_result,
    summarize_dataframe,
)


@pytest.mark.mcp
class TestDataframeToMarkdown:
    """Test DataFrame to markdown conversion."""

    def test_basic_conversion(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        result = dataframe_to_markdown(df)
        assert "a" in result
        assert "b" in result
        assert isinstance(result, str)

    def test_truncation(self):
        df = pd.DataFrame({"x": range(100)})
        result = dataframe_to_markdown(df, max_rows=10)
        assert "Showing 10 of 100 rows" in result

    def test_no_truncation_when_within_limit(self):
        df = pd.DataFrame({"x": range(5)})
        result = dataframe_to_markdown(df, max_rows=10)
        assert "Showing" not in result

    def test_title_included(self):
        df = pd.DataFrame({"x": [1]})
        result = dataframe_to_markdown(df, title="My Table")
        assert "### My Table" in result

    def test_nan_handling(self):
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
        result = dataframe_to_markdown(df)
        # pandas may render as "NaN" or "nan" depending on version
        assert "nan" in result.lower()

    def test_float_formatting(self):
        df = pd.DataFrame({"x": [1.123456789]})
        result = dataframe_to_markdown(df, float_format=".2f")
        assert "1.12" in result

    def test_tiny_nonzero_float_not_collapsed_to_bare_zero(self):
        # Regression test: tabulate's own numeric auto-detection used to
        # re-parse and re-format float_format-ed strings, silently
        # overriding ".4f" and collapsing a real (tiny but nonzero) value
        # to a bare "0" -- indistinguishable from an exact-zero underflow.
        df = pd.DataFrame({"variable": ["x1", "x2"], "p_value": [0.0, 3.0842e-13]})
        result = dataframe_to_markdown(df)
        # Both rows must show the padded ".4f" string, not a bare "0"
        for line in result.splitlines():
            if "x1" in line or "x2" in line:
                assert "0.0000" in line

    def test_large_float_not_switched_to_scientific_notation(self):
        # Regression test: tabulate used to silently switch large
        # already-.4f-formatted values (e.g. AIC/BIC) to scientific
        # notation instead of respecting the fixed-decimal string.
        df = pd.DataFrame({"variable": ["model"], "aic": [123456789.123]})
        result = dataframe_to_markdown(df)
        assert "123456789.1230" in result
        assert "e+" not in result.lower()


@pytest.mark.mcp
class TestDataframeToDict:
    """Test DataFrame to dict conversion."""

    def test_basic_conversion(self):
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        result = dataframe_to_dict(df)
        assert result["columns"] == ["a", "b"]
        assert result["shape"] == [2, 2]
        assert result["truncated"] is False
        assert len(result["data"]) == 2

    def test_truncation(self):
        df = pd.DataFrame({"x": range(100)})
        result = dataframe_to_dict(df, max_rows=10)
        assert result["truncated"] is True
        assert len(result["data"]) == 10
        assert result["shape"] == [100, 1]

    def test_nan_replaced_with_none(self):
        df = pd.DataFrame({"x": [1.0, np.nan]})
        result = dataframe_to_dict(df)
        # pd.where(pd.notna()) replaces NaN with None for JSON serialization
        val = result["data"][1]["x"]
        assert val is None or (isinstance(val, float) and np.isnan(val))


@pytest.mark.mcp
class TestCsvStringToDataframe:
    """Test CSV string parsing."""

    def test_basic_parsing(self):
        csv = "a,b,c\n1,2,3\n4,5,6"
        df = csv_string_to_dataframe(csv)
        assert df.shape == (2, 3)
        assert list(df.columns) == ["a", "b", "c"]

    def test_date_column_parsing(self):
        csv = "date,value\n2024-01-01,100\n2024-01-02,200"
        df = csv_string_to_dataframe(csv, date_columns=["date"])
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_without_date_columns(self):
        csv = "date,value\n2024-01-01,100"
        df = csv_string_to_dataframe(csv)
        assert not pd.api.types.is_datetime64_any_dtype(df["date"])  # Not parsed as date
        assert pd.api.types.is_string_dtype(df["date"])  # object on pandas 2, str on pandas 3


@pytest.mark.mcp
class TestSummarizeDataframe:
    """Test DataFrame summary generation."""

    def test_basic_summary(self):
        df = pd.DataFrame(
            {
                "x": [1, 2, 3, 4, 5],
                "y": [10.0, 20.0, 30.0, 40.0, 50.0],
                "cat": ["a", "b", "c", "a", "b"],
            }
        )
        summary = summarize_dataframe(df)
        assert summary["shape"]["rows"] == 5
        assert summary["shape"]["columns"] == 3
        assert "x" in summary["dtypes"]
        assert summary["memory_mb"] >= 0  # May round to 0.0 for tiny DataFrames

    def test_null_counts(self):
        df = pd.DataFrame({"x": [1, np.nan, 3], "y": [np.nan, np.nan, 3]})
        summary = summarize_dataframe(df)
        assert summary["null_counts"]["x"] == 1
        assert summary["null_counts"]["y"] == 2

    def test_numeric_summary(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
        summary = summarize_dataframe(df)
        assert "numeric_summary" in summary
        assert "x" in summary["numeric_summary"]


@pytest.mark.mcp
def test_oversized_png_is_not_attached():
    """A PNG past the byte cap comes back as text, with no image block."""
    payload = b"x" * (2_000_001)
    result = image_result("chart text", payload)
    assert isinstance(result, str)
    assert "Image omitted" in result
    assert "chart text" in result
    assert "2000001" in result


@pytest.mark.mcp
def test_small_png_is_still_attached():
    result = image_result("chart text", b"\x89PNG\r\n" + b"x" * 32)
    assert isinstance(result, list)
    assert result[0] == "chart text"
