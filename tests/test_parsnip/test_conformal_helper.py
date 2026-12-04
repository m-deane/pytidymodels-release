"""
Tests for conformal prediction helper function: add_conformal_intervals()
"""

import pytest
import pandas as pd
import numpy as np
from py_parsnip.utils.conformal_utils import add_conformal_intervals


class TestAddConformalIntervalsBasic:
    """Test basic functionality of add_conformal_intervals()."""

    def test_add_conformal_intervals_index_merge(self):
        """Test index-based merge."""
        # Create outputs DataFrame (from extract_outputs)
        outputs = pd.DataFrame(
            {
                "model": ["linear_reg"] * 10,
                "model_group_name": ["global"] * 10,
                "group": ["global"] * 10,
                "split": ["train"] * 5 + ["test"] * 5,
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
                "residuals": np.random.randn(10),
            }
        )

        # Create conformal predictions (from conformal_predict)
        conformal_preds = pd.DataFrame(
            {
                ".pred": outputs["fitted"],
                ".pred_lower": outputs["fitted"] - 1.0,
                ".pred_upper": outputs["fitted"] + 1.0,
                ".conf_method": ["split"] * 10,
                ".conf_alpha": [0.05] * 10,
                ".conf_coverage": [0.95] * 10,
            }
        )

        # Merge
        combined = add_conformal_intervals(outputs, conformal_preds)

        # Assertions
        assert len(combined) == len(outputs)
        assert "model" in combined.columns
        assert "model_group_name" in combined.columns
        assert "group" in combined.columns
        assert "split" in combined.columns
        assert "actuals" in combined.columns
        assert "fitted" in combined.columns
        assert ".pred_lower" in combined.columns
        assert ".pred_upper" in combined.columns
        assert ".conf_method" in combined.columns
        assert ".conf_alpha" in combined.columns
        assert ".conf_coverage" in combined.columns

    def test_add_conformal_intervals_date_merge(self):
        """Test date column merge."""
        dates = pd.date_range("2020-01-01", periods=10)

        # Create outputs DataFrame
        outputs = pd.DataFrame(
            {
                "date": dates,
                "model": ["linear_reg"] * 10,
                "split": ["train"] * 5 + ["test"] * 5,
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        # Create conformal predictions
        conformal_preds = pd.DataFrame(
            {
                "date": dates,
                ".pred": outputs["fitted"],
                ".pred_lower": outputs["fitted"] - 1.0,
                ".pred_upper": outputs["fitted"] + 1.0,
                ".conf_method": ["split"] * 10,
            }
        )

        # Merge on date
        combined = add_conformal_intervals(outputs, conformal_preds, on="date")

        # Assertions
        assert len(combined) == len(outputs)
        assert "date" in combined.columns
        assert ".pred_lower" in combined.columns
        assert ".pred_upper" in combined.columns
        pd.testing.assert_series_equal(combined["date"], outputs["date"], check_names=False)

    def test_add_conformal_intervals_date_group_merge(self):
        """Test multi-column merge (date + group) for nested models."""
        dates = pd.date_range("2020-01-01", periods=10)
        groups = ["A"] * 5 + ["B"] * 5

        # Create outputs DataFrame
        outputs = pd.DataFrame(
            {
                "date": dates,
                "group": groups,
                "model": ["linear_reg"] * 10,
                "split": ["train"] * 5 + ["test"] * 5,
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        # Create conformal predictions
        conformal_preds = pd.DataFrame(
            {
                "date": dates,
                "group": groups,
                ".pred": outputs["fitted"],
                ".pred_lower": outputs["fitted"] - 1.0,
                ".pred_upper": outputs["fitted"] + 1.0,
                ".conf_method": ["split"] * 10,
            }
        )

        # Merge on date + group
        combined = add_conformal_intervals(outputs, conformal_preds, on=["date", "group"])

        # Assertions
        assert len(combined) == len(outputs)
        assert "date" in combined.columns
        assert "group" in combined.columns
        assert ".pred_lower" in combined.columns
        assert ".pred_upper" in combined.columns
        pd.testing.assert_series_equal(combined["group"], outputs["group"], check_names=False)

    def test_add_conformal_intervals_multiple_alphas(self):
        """Test with multiple confidence levels."""
        # Create outputs DataFrame
        outputs = pd.DataFrame(
            {
                "model": ["linear_reg"] * 10,
                "split": ["train"] * 5 + ["test"] * 5,
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        # Create conformal predictions with multiple alphas
        conformal_preds = pd.DataFrame(
            {
                ".pred": outputs["fitted"],
                ".pred_lower_95": outputs["fitted"] - 2.0,
                ".pred_upper_95": outputs["fitted"] + 2.0,
                ".pred_lower_90": outputs["fitted"] - 1.5,
                ".pred_upper_90": outputs["fitted"] + 1.5,
                ".pred_lower_80": outputs["fitted"] - 1.0,
                ".pred_upper_80": outputs["fitted"] + 1.0,
                ".conf_method": ["split"] * 10,
            }
        )

        # Merge
        combined = add_conformal_intervals(outputs, conformal_preds)

        # Assertions
        assert len(combined) == len(outputs)
        assert ".pred_lower_95" in combined.columns
        assert ".pred_upper_95" in combined.columns
        assert ".pred_lower_90" in combined.columns
        assert ".pred_upper_90" in combined.columns
        assert ".pred_lower_80" in combined.columns
        assert ".pred_upper_80" in combined.columns
        assert ".conf_method" in combined.columns

        # Check interval widths
        width_95 = (combined[".pred_upper_95"] - combined[".pred_lower_95"]).mean()
        width_90 = (combined[".pred_upper_90"] - combined[".pred_lower_90"]).mean()
        width_80 = (combined[".pred_upper_80"] - combined[".pred_lower_80"]).mean()
        assert width_95 > width_90 > width_80

    def test_add_conformal_intervals_preserves_metadata(self):
        """Test that all metadata columns are preserved."""
        # Create outputs DataFrame with extensive metadata
        outputs = pd.DataFrame(
            {
                "model": ["linear_reg"] * 10,
                "model_group_name": ["global"] * 10,
                "group": ["global"] * 10,
                "date": pd.date_range("2020-01-01", periods=10),
                "split": ["train"] * 5 + ["test"] * 5,
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
                "forecast": np.random.randn(10),
                "residuals": np.random.randn(10),
                "custom_col": ["A"] * 10,  # Custom user column
            }
        )

        # Create conformal predictions
        conformal_preds = pd.DataFrame(
            {
                ".pred": outputs["fitted"],
                ".pred_lower": outputs["fitted"] - 1.0,
                ".pred_upper": outputs["fitted"] + 1.0,
                ".conf_method": ["split"] * 10,
            }
        )

        # Merge
        combined = add_conformal_intervals(outputs, conformal_preds)

        # Assertions - all original columns preserved
        for col in outputs.columns:
            assert col in combined.columns, f"Column {col} not preserved"

        # Conformal columns added
        assert ".pred_lower" in combined.columns
        assert ".pred_upper" in combined.columns
        assert ".conf_method" in combined.columns

    def test_add_conformal_intervals_left_merge(self):
        """Test left merge preserves all outputs rows."""
        # Create outputs DataFrame
        outputs = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10),
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        # Create conformal predictions (only 5 rows)
        conformal_preds = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-06", periods=5),  # Last 5 dates
                ".pred": np.random.randn(5),
                ".pred_lower": np.random.randn(5),
                ".pred_upper": np.random.randn(5),
                ".conf_method": ["split"] * 5,
            }
        )

        # Merge with left join
        combined = add_conformal_intervals(outputs, conformal_preds, on="date", how="left")

        # Assertions
        assert len(combined) == len(outputs)  # All outputs rows preserved
        assert combined[".pred_lower"].isna().sum() == 5  # First 5 rows have NA
        assert combined[".pred_lower"].notna().sum() == 5  # Last 5 rows have values

    def test_add_conformal_intervals_inner_merge(self):
        """Test inner merge keeps only matching rows."""
        # Create outputs DataFrame
        outputs = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=10),
                "actuals": np.random.randn(10),
                "fitted": np.random.randn(10),
            }
        )

        # Create conformal predictions (only 5 rows)
        conformal_preds = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-06", periods=5),  # Last 5 dates
                ".pred": np.random.randn(5),
                ".pred_lower": np.random.randn(5),
                ".pred_upper": np.random.randn(5),
                ".conf_method": ["split"] * 5,
            }
        )

        # Merge with inner join
        combined = add_conformal_intervals(outputs, conformal_preds, on="date", how="inner")

        # Assertions
        assert len(combined) == 5  # Only matching rows
        assert combined[".pred_lower"].notna().all()  # No NAs


class TestAddConformalIntervalsErrors:
    """Test error handling."""

    def test_empty_outputs_error(self):
        """Test error when outputs_df is empty."""
        outputs = pd.DataFrame()
        conformal_preds = pd.DataFrame(
            {".pred": [1, 2, 3], ".pred_lower": [0, 1, 2], ".pred_upper": [2, 3, 4]}
        )

        with pytest.raises(ValueError, match="outputs_df cannot be empty"):
            add_conformal_intervals(outputs, conformal_preds)

    def test_empty_conformal_error(self):
        """Test error when conformal_preds is empty."""
        outputs = pd.DataFrame({"actuals": [1, 2, 3], "fitted": [1.1, 2.1, 2.9]})
        conformal_preds = pd.DataFrame()

        with pytest.raises(ValueError, match="conformal_preds cannot be empty"):
            add_conformal_intervals(outputs, conformal_preds)

    def test_missing_conformal_columns_error(self):
        """Test error when conformal columns are missing."""
        outputs = pd.DataFrame({"actuals": [1, 2, 3], "fitted": [1.1, 2.1, 2.9]})
        conformal_preds = pd.DataFrame(
            {
                ".pred": [1.1, 2.1, 2.9]
                # Missing .pred_lower and .pred_upper
            }
        )

        with pytest.raises(ValueError, match="must have .pred_lower and .pred_upper"):
            add_conformal_intervals(outputs, conformal_preds)

    def test_missing_merge_column_in_outputs(self):
        """Test error when merge column missing in outputs."""
        outputs = pd.DataFrame({"actuals": [1, 2, 3], "fitted": [1.1, 2.1, 2.9]})
        conformal_preds = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=3),
                ".pred": [1.1, 2.1, 2.9],
                ".pred_lower": [0.5, 1.5, 2.5],
                ".pred_upper": [1.7, 2.7, 3.3],
            }
        )

        with pytest.raises(ValueError, match="not found in outputs_df"):
            add_conformal_intervals(outputs, conformal_preds, on="date")

    def test_missing_merge_column_in_conformal(self):
        """Test error when merge column missing in conformal_preds."""
        outputs = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=3),
                "actuals": [1, 2, 3],
                "fitted": [1.1, 2.1, 2.9],
            }
        )
        conformal_preds = pd.DataFrame(
            {
                ".pred": [1.1, 2.1, 2.9],
                ".pred_lower": [0.5, 1.5, 2.5],
                ".pred_upper": [1.7, 2.7, 3.3],
            }
        )

        with pytest.raises(ValueError, match="not found in conformal_preds"):
            add_conformal_intervals(outputs, conformal_preds, on="date")


class TestAddConformalIntervalsEdgeCases:
    """Test edge cases."""

    def test_single_row_merge(self):
        """Test merge with single row."""
        outputs = pd.DataFrame({"actuals": [1.0], "fitted": [1.1]})
        conformal_preds = pd.DataFrame(
            {".pred": [1.1], ".pred_lower": [0.5], ".pred_upper": [1.7], ".conf_method": ["split"]}
        )

        combined = add_conformal_intervals(outputs, conformal_preds)

        assert len(combined) == 1
        assert combined[".pred_lower"].iloc[0] == 0.5
        assert combined[".pred_upper"].iloc[0] == 1.7

    def test_length_mismatch_index_merge(self):
        """Test index merge with length mismatch."""
        outputs = pd.DataFrame({"actuals": [1, 2, 3, 4, 5], "fitted": [1.1, 2.1, 2.9, 4.2, 4.8]})
        conformal_preds = pd.DataFrame(
            {
                ".pred": [1.1, 2.1, 2.9],  # Only 3 rows
                ".pred_lower": [0.5, 1.5, 2.5],
                ".pred_upper": [1.7, 2.7, 3.3],
                ".conf_method": ["split"] * 3,
            }
        )

        # When lengths don't match with index merge, function fills with NA
        combined = add_conformal_intervals(outputs, conformal_preds)

        # Should handle gracefully
        assert len(combined) == len(outputs)

    def test_conformal_with_pred_column(self):
        """Test when conformal_preds has .pred column not in outputs."""
        outputs = pd.DataFrame(
            {
                "actuals": [1, 2, 3],
                "fitted": [1.1, 2.1, 2.9],
                # No .pred column
            }
        )
        conformal_preds = pd.DataFrame(
            {
                ".pred": [1.1, 2.1, 2.9],
                ".pred_lower": [0.5, 1.5, 2.5],
                ".pred_upper": [1.7, 2.7, 3.3],
                ".conf_method": ["split"] * 3,
            }
        )

        combined = add_conformal_intervals(outputs, conformal_preds)

        # .pred should be added from conformal_preds
        assert ".pred" in combined.columns
        assert (combined[".pred"] == conformal_preds[".pred"]).all()

    def test_conformal_without_metadata_columns(self):
        """Test when conformal_preds has no metadata columns."""
        outputs = pd.DataFrame({"actuals": [1, 2, 3], "fitted": [1.1, 2.1, 2.9]})
        conformal_preds = pd.DataFrame(
            {
                ".pred_lower": [0.5, 1.5, 2.5],
                ".pred_upper": [1.7, 2.7, 3.3],
                # No .conf_method, .conf_alpha, .conf_coverage
            }
        )

        combined = add_conformal_intervals(outputs, conformal_preds)

        # Should work without metadata
        assert len(combined) == len(outputs)
        assert ".pred_lower" in combined.columns
        assert ".pred_upper" in combined.columns
        assert ".conf_method" not in combined.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
