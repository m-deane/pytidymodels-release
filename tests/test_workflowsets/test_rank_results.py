"""
Tests for rank_results() multi-metric weighted ranking.

Tests cover:
- _is_lower_better utility
- _weighted_rank core function
- WorkflowSetResults.rank_results(metrics=...) weighted path
- WorkflowSetResults.rank_results(metric=...) single-metric backward compat
- WorkflowSetNestedResults.rank_results(metrics=...) weighted path
- WorkflowSetNestedResamples.rank_results(metrics=...) weighted path
- Edge cases: single workflow, identical scores, missing metrics, weight normalization
"""

import pytest
import pandas as pd
import numpy as np

from py_workflowsets.workflowset import (
    _is_lower_better,
    _weighted_rank,
)

# ============================================================
# _is_lower_better tests
# ============================================================


class TestIsLowerBetter:
    def test_rmse_is_lower_better(self):
        assert _is_lower_better("rmse") is True

    def test_mae_is_lower_better(self):
        assert _is_lower_better("mae") is True

    def test_mape_is_lower_better(self):
        assert _is_lower_better("mape") is True

    def test_smape_is_lower_better(self):
        assert _is_lower_better("smape") is True

    def test_log_loss_is_lower_better(self):
        assert _is_lower_better("log_loss") is True

    def test_brier_score_is_lower_better(self):
        assert _is_lower_better("brier_score") is True

    def test_crps_is_lower_better(self):
        assert _is_lower_better("crps") is True

    def test_mase_is_lower_better(self):
        """Regression: mase is a scale-free TS error metric (lower = better,
        <1 beats the naive forecast); it was missing from _MINIMIZE_METRICS
        and silently defaulted to 'higher is better', inverting rank_results()
        and pct_improvement_over_baseline() for this metric."""
        assert _is_lower_better("mase") is True

    def test_rmsse_is_lower_better(self):
        """Regression: same omission as mase (see test_mase_is_lower_better)."""
        assert _is_lower_better("rmsse") is True

    def test_r_squared_is_not_lower_better(self):
        assert _is_lower_better("r_squared") is False

    def test_mda_is_not_lower_better(self):
        assert _is_lower_better("mda") is False

    def test_accuracy_is_not_lower_better(self):
        assert _is_lower_better("accuracy") is False

    def test_case_insensitive(self):
        assert _is_lower_better("RMSE") is True
        assert _is_lower_better("Rmse") is True


# ============================================================
# _weighted_rank tests
# ============================================================


class TestWeightedRank:
    @pytest.fixture
    def sample_metrics_df(self):
        """Long-format metrics DataFrame for 3 workflows and 2 metrics."""
        return pd.DataFrame(
            {
                "wflow_id": ["wf1", "wf1", "wf2", "wf2", "wf3", "wf3"],
                "preprocessor": ["rec1", "rec1", "rec2", "rec2", "rec1", "rec1"],
                "model": ["lm", "lm", "rf", "rf", "xgb", "xgb"],
                "metric": ["rmse", "r_squared", "rmse", "r_squared", "rmse", "r_squared"],
                "mean": [10.0, 0.80, 5.0, 0.95, 8.0, 0.85],
            }
        )

    def test_basic_weighted_ranking(self, sample_metrics_df):
        """RMSE lower=better, r_squared higher=better. wf2 should rank #1."""
        result = _weighted_rank(
            sample_metrics_df,
            {"rmse": 0.5, "r_squared": 0.5},
            ["wflow_id", "preprocessor", "model"],
        )
        assert "rank" in result.columns
        assert "composite_score" in result.columns
        assert len(result) == 3
        # wf2 has lowest rmse (5) and highest r_squared (0.95)
        assert result.iloc[0]["wflow_id"] == "wf2"
        assert result.iloc[0]["rank"] == 1

    def test_weight_normalization(self, sample_metrics_df):
        """Weights that don't sum to 1 should be auto-normalized."""
        result_raw = _weighted_rank(
            sample_metrics_df,
            {"rmse": 50, "r_squared": 50},
            ["wflow_id", "preprocessor", "model"],
        )
        result_norm = _weighted_rank(
            sample_metrics_df,
            {"rmse": 0.5, "r_squared": 0.5},
            ["wflow_id", "preprocessor", "model"],
        )
        # Same ordering regardless of weight scale
        assert list(result_raw["wflow_id"]) == list(result_norm["wflow_id"])

    def test_single_metric_weight(self, sample_metrics_df):
        """With only one metric, ordering matches that metric."""
        result = _weighted_rank(
            sample_metrics_df,
            {"rmse": 1.0},
            ["wflow_id", "preprocessor", "model"],
        )
        # Lowest RMSE (wf2=5) should be rank 1
        assert result.iloc[0]["wflow_id"] == "wf2"
        # Highest RMSE (wf1=10) should be rank 3
        assert result.iloc[2]["wflow_id"] == "wf1"

    def test_composite_scores_between_0_and_1(self, sample_metrics_df):
        result = _weighted_rank(
            sample_metrics_df,
            {"rmse": 0.5, "r_squared": 0.5},
            ["wflow_id", "preprocessor", "model"],
        )
        scores = result["composite_score"]
        assert (scores >= 0).all()
        assert (scores <= 1).all()

    def test_missing_metric_raises(self, sample_metrics_df):
        """Requesting a metric that doesn't exist should raise ValueError."""
        with pytest.raises(ValueError, match="None of the requested metrics"):
            _weighted_rank(
                sample_metrics_df,
                {"nonexistent_metric": 1.0},
                ["wflow_id", "preprocessor", "model"],
            )

    def test_partial_metric_availability(self, sample_metrics_df):
        """If only some requested metrics are available, use only those."""
        result = _weighted_rank(
            sample_metrics_df,
            {"rmse": 0.7, "nonexistent": 0.3},
            ["wflow_id", "preprocessor", "model"],
        )
        # Should still produce results using just rmse
        assert len(result) == 3

    def test_zero_weight_sum_raises(self):
        """Weights summing to zero should raise ValueError."""
        df = pd.DataFrame(
            {
                "wflow_id": ["wf1"],
                "preprocessor": ["r1"],
                "model": ["m1"],
                "metric": ["rmse"],
                "mean": [5.0],
            }
        )
        with pytest.raises(ValueError, match="positive number"):
            _weighted_rank(df, {"rmse": 0}, ["wflow_id", "preprocessor", "model"])

    def test_identical_values(self):
        """All workflows with identical metrics get equal composite scores."""
        df = pd.DataFrame(
            {
                "wflow_id": ["wf1", "wf1", "wf2", "wf2"],
                "preprocessor": ["r1", "r1", "r1", "r1"],
                "model": ["lm", "lm", "lm", "lm"],
                "metric": ["rmse", "r_squared", "rmse", "r_squared"],
                "mean": [5.0, 0.9, 5.0, 0.9],
            }
        )
        result = _weighted_rank(
            df,
            {"rmse": 0.5, "r_squared": 0.5},
            ["wflow_id", "preprocessor", "model"],
        )
        scores = result["composite_score"].values
        assert abs(scores[0] - scores[1]) < 1e-10

    def test_inverts_lower_is_better_metrics(self):
        """Lower-is-better metrics should be inverted: lowest value gets score 1."""
        df = pd.DataFrame(
            {
                "wflow_id": ["wf_bad", "wf_good"],
                "preprocessor": ["r1", "r1"],
                "model": ["m1", "m1"],
                "metric": ["rmse", "rmse"],
                "mean": [100.0, 1.0],
            }
        )
        result = _weighted_rank(
            df,
            {"rmse": 1.0},
            ["wflow_id", "preprocessor", "model"],
        )
        # wf_good has lower rmse, should rank #1 with higher composite_score
        assert result.iloc[0]["wflow_id"] == "wf_good"
        assert result.iloc[0]["composite_score"] == 1.0
        assert result.iloc[1]["composite_score"] == 0.0

    def test_higher_is_better_metrics(self):
        """Higher-is-better metrics: highest value gets score 1."""
        df = pd.DataFrame(
            {
                "wflow_id": ["wf_bad", "wf_good"],
                "preprocessor": ["r1", "r1"],
                "model": ["m1", "m1"],
                "metric": ["r_squared", "r_squared"],
                "mean": [0.5, 0.99],
            }
        )
        result = _weighted_rank(
            df,
            {"r_squared": 1.0},
            ["wflow_id", "preprocessor", "model"],
        )
        assert result.iloc[0]["wflow_id"] == "wf_good"
        assert result.iloc[0]["composite_score"] == 1.0
        assert result.iloc[1]["composite_score"] == 0.0

    def test_single_workflow(self):
        """Single workflow should get rank 1 and score 0.5 (tied with itself)."""
        df = pd.DataFrame(
            {
                "wflow_id": ["wf1"],
                "preprocessor": ["r1"],
                "model": ["m1"],
                "metric": ["rmse"],
                "mean": [5.0],
            }
        )
        result = _weighted_rank(
            df,
            {"rmse": 1.0},
            ["wflow_id", "preprocessor", "model"],
        )
        assert len(result) == 1
        assert result.iloc[0]["rank"] == 1
        # Single value: min=max so gets 0.5
        assert result.iloc[0]["composite_score"] == 0.5
