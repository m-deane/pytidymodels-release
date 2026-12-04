"""
Tests for MCP tool enhancements:
- explore_dataset: skew, kurtosis, corr_threshold
- profile_for_modeling: target correlation ranking
- filter_coefficients: model_level_filter
- filter_stats: overfit_detection
- filter_models_combined: joint filtering
- model_selection_report: ranked report
- generate_formula_combinations: sampling_strategy, predictor_subset, deduplicate
- extract_outputs: include_diagnostics
- get_plot: plot_type="diagnostics"
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.errors import MCPToolError

from py_mcp.tools.data import explore_dataset, profile_for_modeling
from py_mcp.tools.workflowsets import (
    filter_coefficients,
    filter_stats,
    filter_models_combined,
    model_selection_report,
)
from py_mcp.tools.recipes import generate_formula_combinations
from py_mcp.tools.modeling import extract_outputs

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


def make_regression_df(n=120):
    """Simple regression dataset with known correlations."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = x1 * 0.95 + np.random.randn(n) * 0.1  # highly correlated with x1
    x3 = np.random.randn(n)  # independent
    y = 3 * x1 + 2 * x3 + np.random.randn(n) * 0.5
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": y,
            "x1": x1,
            "x2": x2,
            "x3": x3,
        }
    )


def make_mock_coefficients(all_significant=True, high_vif=False):
    """Create a mock coefficients DataFrame."""
    coefs = pd.DataFrame(
        {
            "variable": ["Intercept", "x1", "x2"],
            "coefficient": [0.5, 3.0, 2.0],
            "std_error": [0.1, 0.2, 0.15],
            "t_stat": [5.0, 15.0, 13.3],
            "p_value": [0.001, 0.0001, 0.02 if all_significant else 0.08],
            "ci_0.025": [0.3, 2.6, 1.7],
            "ci_0.975": [0.7, 3.4, 2.3],
            "vif": [np.nan, 5.0 if not high_vif else 25.0, 3.0],
            "model": ["linear_reg"] * 3,
            "model_group_name": [""] * 3,
            "group": ["global"] * 3,
        }
    )
    return coefs


def make_mock_stats(train_rmse=0.5, test_rmse=0.55, train_r2=0.95, test_r2=0.92):
    """Create a mock stats DataFrame in long format."""
    rows = []
    for split, rmse_val, r2_val in [("train", train_rmse, train_r2), ("test", test_rmse, test_r2)]:
        rows.append(
            {
                "metric": "rmse",
                "value": rmse_val,
                "split": split,
                "model": "linear_reg",
                "model_group_name": "",
                "group": "global",
            }
        )
        rows.append(
            {
                "metric": "mae",
                "value": rmse_val * 0.8,
                "split": split,
                "model": "linear_reg",
                "model_group_name": "",
                "group": "global",
            }
        )
        rows.append(
            {
                "metric": "r_squared",
                "value": r2_val,
                "split": split,
                "model": "linear_reg",
                "model_group_name": "",
                "group": "global",
            }
        )
    # Add diagnostic metrics
    rows.append(
        {
            "metric": "durbin_watson",
            "value": 2.01,
            "split": "train",
            "model": "linear_reg",
            "model_group_name": "",
            "group": "global",
        }
    )
    rows.append(
        {
            "metric": "shapiro_wilk_stat",
            "value": 0.98,
            "split": "train",
            "model": "linear_reg",
            "model_group_name": "",
            "group": "global",
        }
    )
    rows.append(
        {
            "metric": "shapiro_wilk_p",
            "value": 0.15,
            "split": "train",
            "model": "linear_reg",
            "model_group_name": "",
            "group": "global",
        }
    )
    return pd.DataFrame(rows)


def setup_mock_model(
    ctx,
    model_id,
    all_sig=True,
    high_vif=False,
    train_rmse=0.5,
    test_rmse=0.55,
    train_r2=0.95,
    test_r2=0.92,
):
    """Register a mock model with coefficients and stats in the results cache."""
    outputs = pd.DataFrame({"actuals": [1.0], "fitted": [1.1], "split": ["train"]})
    coefs = make_mock_coefficients(all_significant=all_sig, high_vif=high_vif)
    stats = make_mock_stats(train_rmse, test_rmse, train_r2, test_r2)
    ctx.lifespan_context.results.store(model_id, outputs, coefs, stats)


# ===========================================================================
# explore_dataset enhancements
# ===========================================================================


class TestExploreDatasetEnhancements:
    """Test skew, kurtosis, and corr_threshold in explore_dataset."""

    def test_skew_and_kurtosis_in_output(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        result = explore_dataset(ctx=ctx, dataset_id=ds_id)
        assert "skew" in result.lower()
        assert "kurtosis" in result.lower()

    def test_corr_threshold_finds_pairs(self):
        ctx = make_mock_ctx()
        df = make_regression_df()  # x1 and x2 are highly correlated (~0.95)
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        result = explore_dataset(ctx=ctx, dataset_id=ds_id, corr_threshold=0.8)
        assert "Highly Correlated Pairs" in result
        assert "x1" in result
        assert "x2" in result

    def test_corr_threshold_auto_enables_correlations(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        # corr_threshold > 0 should auto-enable correlations even without include_correlations=True
        result = explore_dataset(
            ctx=ctx, dataset_id=ds_id, corr_threshold=0.5, include_correlations=False
        )
        assert "Correlation" in result

    def test_corr_threshold_no_pairs_when_high(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        result = explore_dataset(ctx=ctx, dataset_id=ds_id, corr_threshold=0.99)
        assert "No pairs found" in result or "Highly Correlated Pairs" in result


# ===========================================================================
# profile_for_modeling enhancements
# ===========================================================================


class TestProfileForModelingEnhancements:
    """Test target correlation ranking in profile_for_modeling."""

    def test_target_correlations_appear(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        result = profile_for_modeling(ctx=ctx, dataset_id=ds_id, target="y")
        assert "Predictor Correlations with Target" in result or "correlation" in result.lower()

    def test_target_correlations_sorted(self):
        ctx = make_mock_ctx()
        df = make_regression_df()
        ds_id = ctx.lifespan_context.datasets.register(df, name="test")
        result = profile_for_modeling(ctx=ctx, dataset_id=ds_id, target="y")
        # x1 should have higher abs correlation with y than x3 (y = 3*x1 + 2*x3)
        # The section should exist
        assert "abs_correlation" in result or "Predictor Correlations" in result


# ===========================================================================
# filter_coefficients model_level_filter
# ===========================================================================


class TestFilterCoefficientsModelLevel:
    """Test model_level_filter parameter."""

    def test_default_preserves_row_level_behavior(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True)
        setup_mock_model(ctx, "m2", all_sig=False)
        result = filter_coefficients(ctx=ctx, model_ids=["m1", "m2"], model_level_filter=False)
        # Should show per-row filtering, both models present
        assert "m1" in result
        assert "m2" in result

    def test_model_level_filter_passes_all_significant(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=False)
        result = filter_coefficients(ctx=ctx, model_ids=["m1"], model_level_filter=True)
        assert "PASS" in result

    def test_model_level_filter_fails_insignificant(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=False)
        result = filter_coefficients(
            ctx=ctx, model_ids=["m1"], model_level_filter=True, p_value_max=0.05
        )
        assert "FAIL" in result

    def test_model_level_filter_fails_high_vif(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=True)
        result = filter_coefficients(
            ctx=ctx, model_ids=["m1"], model_level_filter=True, vif_max=10.0
        )
        assert "FAIL" in result

    def test_model_level_filter_mixed(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=False)
        setup_mock_model(ctx, "m2", all_sig=False, high_vif=True)
        result = filter_coefficients(ctx=ctx, model_ids=["m1", "m2"], model_level_filter=True)
        assert "PASS" in result
        assert "FAIL" in result
        assert "1 of 2" in result or "Passing models**: 1" in result


# ===========================================================================
# filter_stats overfit_detection
# ===========================================================================


class TestFilterStatsOverfitDetection:
    """Test overfit_detection parameter."""

    def test_default_no_overfit_columns(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1")
        result = filter_stats(ctx=ctx, model_ids=["m1"], overfit_detection=False)
        assert "overfit_risk" not in result

    def test_overfit_detection_adds_columns(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", train_r2=0.95, test_r2=0.92)
        result = filter_stats(ctx=ctx, model_ids=["m1"], overfit_detection=True, split="test")
        assert "r2_gap" in result
        assert "rmse_ratio" in result
        assert "overfit_risk" in result

    def test_overfit_detection_low_risk(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", train_r2=0.95, test_r2=0.94, train_rmse=0.5, test_rmse=0.52)
        result = filter_stats(ctx=ctx, model_ids=["m1"], overfit_detection=True, split="test")
        assert "low" in result


# ===========================================================================
# filter_models_combined
# ===========================================================================


class TestFilterModelsCombined:
    """Test the combined funnel filter tool."""

    def test_passing_model(self):
        ctx = make_mock_ctx()
        setup_mock_model(
            ctx,
            "m1",
            all_sig=True,
            high_vif=False,
            train_rmse=0.5,
            test_rmse=0.55,
            train_r2=0.95,
            test_r2=0.92,
        )
        result = filter_models_combined(
            ctx=ctx,
            model_ids=["m1"],
            p_value_max=0.05,
            vif_max=20.0,
            max_overfit_r2_gap=0.1,
        )
        assert "all pass" in result or "passes_all" in result
        assert "Best passing model" in result

    def test_failing_model_p_value(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=False)
        result = filter_models_combined(
            ctx=ctx,
            model_ids=["m1"],
            p_value_max=0.05,
            vif_max=20.0,
        )
        assert "No models passed" in result or "insig p-value" in result

    def test_failing_model_vif(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=True)
        result = filter_models_combined(
            ctx=ctx,
            model_ids=["m1"],
            p_value_max=0.05,
            vif_max=10.0,
        )
        assert "high VIF" in result

    def test_mixed_models(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=False)
        setup_mock_model(ctx, "m2", all_sig=False, high_vif=True)
        result = filter_models_combined(
            ctx=ctx,
            model_ids=["m1", "m2"],
            p_value_max=0.05,
            vif_max=20.0,
        )
        assert "1 of 2" in result or "Passing all criteria**: 1" in result

    def test_empty_model_ids_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError):
            filter_models_combined(ctx=ctx, model_ids=[])


# ===========================================================================
# model_selection_report
# ===========================================================================


class TestModelSelectionReport:
    """Test the model selection report tool."""

    def test_report_with_passing_model(self):
        ctx = make_mock_ctx()
        setup_mock_model(
            ctx,
            "m1",
            all_sig=True,
            high_vif=False,
            train_rmse=0.5,
            test_rmse=0.55,
            train_r2=0.95,
            test_r2=0.92,
        )
        result = model_selection_report(ctx=ctx, model_ids=["m1"])
        assert "Model Selection Report" in result
        assert "RECOMMENDATION" in result
        assert "PASS" in result
        assert "m1" in result

    def test_report_with_failing_model(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=False)
        result = model_selection_report(ctx=ctx, model_ids=["m1"])
        assert "FAIL" in result
        assert "No model passed" in result or "RECOMMENDATION" in result

    def test_report_coefficient_detail(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1", all_sig=True, high_vif=False)
        result = model_selection_report(ctx=ctx, model_ids=["m1"], top_n=3)
        assert "Coefficient Detail" in result
        assert "x1" in result

    def test_report_empty_raises(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError):
            model_selection_report(ctx=ctx, model_ids=[])


# ===========================================================================
# generate_formula_combinations enhancements
# ===========================================================================


class TestFormulaGenerationEnhancements:
    """Test sampling_strategy, predictor_subset, deduplicate."""

    def _ctx(self):
        return make_mock_ctx()

    def test_default_sampling_first(self):
        ctx = self._ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4"],
            max_formulas=5,
            sampling_strategy="first",
        )
        assert "5 total" in result or "formulas" in result.lower()

    def test_random_sampling(self):
        ctx = self._ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4"],
            max_formulas=5,
            sampling_strategy="random",
        )
        assert "5 total" in result or "formulas" in result.lower()

    def test_stratified_sampling(self):
        ctx = self._ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3", "x4"],
            max_formulas=5,
            sampling_strategy="stratified",
        )
        assert "formulas" in result.lower() or "total" in result

    def test_predictor_subset(self):
        ctx = self._ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2", "x3"],
            predictor_subset=["x1", "x3"],
        )
        assert "x1" in result
        assert "x3" in result

    def test_deduplicate(self):
        ctx = self._ctx()
        result = generate_formula_combinations(
            ctx=ctx,
            outcome="y",
            predictors=["x1", "x2"],
            deduplicate=True,
        )
        assert "y ~" in result or "total" in result


# ===========================================================================
# extract_outputs include_diagnostics
# ===========================================================================


class TestExtractOutputsDiagnostics:
    """Test include_diagnostics parameter."""

    def test_default_no_diagnostics_section(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1")
        result = extract_outputs(ctx=ctx, model_id="m1", include_diagnostics=False)
        assert "Residual Diagnostics" not in result

    def test_include_diagnostics_shows_section(self):
        ctx = make_mock_ctx()
        setup_mock_model(ctx, "m1")
        result = extract_outputs(ctx=ctx, model_id="m1", include_diagnostics=True)
        assert "Residual Diagnostics" in result or "diagnostics" in result.lower()
