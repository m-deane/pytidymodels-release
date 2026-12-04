"""
Tests for SensitivityResult.confidence_intervals() (Theme-D)
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity.result import SensitivityResult


@pytest.fixture
def pfi_result():
    """A synthetic PFI SensitivityResult with importance_std values."""
    scores = pd.DataFrame(
        {
            "feature": ["x1", "x2", "x3"],
            "importance": [0.5, 0.3, 0.1],
            "importance_std": [0.05, 0.03, 0.02],
            "rank": [1, 2, 3],
        }
    )
    return SensitivityResult(
        method="pfi",
        perturb="baked",
        scores=scores,
        metadata={"n_repeats": 10, "random_state": 42},
    )


class TestConfidenceIntervals:
    """Tests for confidence_intervals() method."""

    def test_returns_ci_columns(self, pfi_result):
        """Result should have ci_lower and ci_upper columns."""
        ci_df = pfi_result.confidence_intervals()
        assert "ci_lower" in ci_df.columns
        assert "ci_upper" in ci_df.columns

    def test_ci_lower_less_than_upper(self, pfi_result):
        """ci_lower should always be less than ci_upper."""
        ci_df = pfi_result.confidence_intervals()
        assert (ci_df["ci_lower"] < ci_df["ci_upper"]).all()

    def test_importance_within_ci(self, pfi_result):
        """Point estimate should be between ci_lower and ci_upper."""
        ci_df = pfi_result.confidence_intervals()
        assert (ci_df["ci_lower"] <= ci_df["importance"]).all()
        assert (ci_df["importance"] <= ci_df["ci_upper"]).all()

    def test_narrower_at_higher_alpha(self, pfi_result):
        """alpha=0.20 intervals should be narrower than alpha=0.01."""
        narrow = pfi_result.confidence_intervals(alpha=0.20)
        wide = pfi_result.confidence_intervals(alpha=0.01)

        narrow_widths = narrow["ci_upper"] - narrow["ci_lower"]
        wide_widths = wide["ci_upper"] - wide["ci_lower"]

        assert (wide_widths >= narrow_widths - 1e-10).all()

    def test_preserves_original_columns(self, pfi_result):
        """Original scores columns should be preserved."""
        ci_df = pfi_result.confidence_intervals()
        assert "feature" in ci_df.columns
        assert "importance" in ci_df.columns
        assert "rank" in ci_df.columns

    def test_no_std_returns_nan_ci(self):
        """When importance_std is all NaN, CIs should be NaN."""
        scores = pd.DataFrame(
            {
                "feature": ["x1"],
                "importance": [0.5],
                "importance_std": [np.nan],
            }
        )
        result = SensitivityResult(method="pfi", perturb="baked", scores=scores, metadata={})
        ci_df = result.confidence_intervals()
        assert np.isnan(ci_df["ci_lower"].iloc[0])
        assert np.isnan(ci_df["ci_upper"].iloc[0])

    def test_does_not_mutate_scores(self, pfi_result):
        """confidence_intervals should not modify self.scores."""
        original_cols = set(pfi_result.scores.columns)
        pfi_result.confidence_intervals()
        assert set(pfi_result.scores.columns) == original_cols
