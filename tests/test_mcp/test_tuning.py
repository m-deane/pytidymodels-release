"""
Tests for MCP tuning tools: tune_hyperparameters, compare_workflows.
"""

import pytest
import numpy as np
import pandas as pd


from py_mcp.tools.tuning import tune_hyperparameters, compare_workflows, _ensure_range_param_info

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx


def make_regression_df(n=80):
    """Deterministic regression dataset sized for fast tuning tests."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def make_ts_df(n=120):
    """Deterministic time series dataset."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(100, 150, n)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": dates,
            "value": trend + noise,
            "temperature": 15 + np.random.randn(n),
        }
    )


# ---------------------------------------------------------------------------
# tune_hyperparameters
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestTuneHyperparameters:
    """Tests for the tune_hyperparameters tool."""

    def test_linear_reg_default_grid(self):
        """Tune linear_reg with default parameter grid."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_data")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            cv_folds=3,
            metric="rmse",
        )

        assert "Tuning Results" in result
        assert "Best Parameters" in result
        assert "penalty" in result
        assert "Top 5" in result

    def test_custom_param_grid(self):
        """Tune with user-supplied param_grid."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_custom")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.01, 0.1]},
            cv_folds=3,
            metric="rmse",
        )

        assert "Tuning Results" in result
        assert "Best Parameters" in result
        assert "penalty" in result

    def test_boost_tree_default_grid(self):
        """Tune boost_tree with default grid and xgboost engine."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_bt")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="boost_tree",
            engine="xgboost",
            cv_folds=2,
            metric="rmse",
        )

        assert "Tuning Results" in result
        assert "boost_tree" in result
        assert "xgboost" in result

    def test_with_date_column_ts_cv(self):
        """Tune with time series cross-validation via date_column."""
        ctx = make_mock_ctx()
        df = make_ts_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_ts")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="value ~ temperature",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.01, 0.1]},
            cv_folds=3,
            metric="rmse",
            date_column="date",
        )

        assert "Tuning Results" in result
        assert "Best Parameters" in result

    def test_returns_best_params_and_metrics(self):
        """Result contains best parameters and metric values."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_check")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.01, 0.1, 1.0]},
            cv_folds=3,
            metric="rmse",
        )

        # Must have best params section
        assert "Best Parameters" in result
        # Must have the metric name in the output
        assert "rmse" in result.lower()
        # Must have configurations tested count
        assert "Configurations tested" in result

    def test_invalid_model_type(self):
        """Unknown model_type raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_bad")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown model_type"):
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="totally_fake_model",
                cv_folds=3,
            )

    def test_no_default_grid_model(self):
        """Model without default grid and no param_grid raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_no_grid")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="No default parameter grid"):
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="nearest_neighbor",
                engine="sklearn",
                cv_folds=3,
            )

    def test_invalid_method(self):
        """Unknown tuning method raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_badmethod")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown tuning method"):
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                param_grid={"penalty": [0.01, 0.1]},
                method="bayesian_magic",
                cv_folds=3,
            )

    def test_method_race_anova(self):
        """Tune with method='race_anova' (racing with ANOVA elimination)."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_race")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="boost_tree",
            engine="xgboost",
            param_grid={"trees": [50, 100], "tree_depth": [3, 5]},
            method="race_anova",
            cv_folds=3,
            metric="rmse",
            race_burn_in=2,
        )

        assert "Tuning Results" in result
        assert "race_anova" in result
        assert "Best Parameters" in result

    def test_method_bayes(self):
        """Tune with method='bayes' (Bayesian optimization)."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_bayes")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.001, 0.01, 0.1, 1.0]},
            method="bayes",
            cv_folds=3,
            metric="rmse",
            bayes_n_initial=3,
            bayes_n_iter=5,
        )

        assert "Tuning Results" in result
        assert "bayes" in result
        assert "Best Parameters" in result

    def test_method_resamples(self):
        """Tune with method='resamples' (CV evaluation without tuning)."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_resamp")

        result = tune_hyperparameters(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            method="resamples",
            cv_folds=3,
            metric="rmse",
        )

        assert "Cross-Validation Results" in result
        assert "resamples" in result
        assert "linear_reg" in result
        # resamples should NOT show best parameters (no tuning)
        assert "Best Parameters" not in result

    def test_invalid_method_lists_all_options(self):
        """Unknown method error message lists all 5 valid options."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="tune_err")

        from py_mcp.errors import MCPToolError

        with pytest.raises(
            MCPToolError, match="race_anova.*bayes.*resamples|resamples.*bayes.*race_anova"
        ):
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                param_grid={"penalty": [0.01, 0.1]},
                method="unknown_method",
                cv_folds=3,
            )


# ---------------------------------------------------------------------------
# _ensure_range_param_info helper
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestEnsureRangeParamInfo:
    """Tests for the _ensure_range_param_info helper used by Bayesian optimization."""

    def test_values_to_range(self):
        """Converts values-based param_info to range-based."""
        info = {"penalty": {"values": [0.01, 0.1, 1.0]}}
        result = _ensure_range_param_info(info)
        assert "range" in result["penalty"]
        assert result["penalty"]["range"] == (0.01, 1.0)

    def test_integer_detection(self):
        """Detects integer parameters and sets type='int'."""
        info = {"trees": {"values": [50, 100, 200]}}
        result = _ensure_range_param_info(info)
        assert result["trees"]["type"] == "int"
        assert result["trees"]["range"] == (50, 200)

    def test_range_passthrough(self):
        """Already range-based param_info passes through unchanged."""
        info = {"penalty": {"range": (0.001, 10.0)}}
        result = _ensure_range_param_info(info)
        assert result["penalty"]["range"] == (0.001, 10.0)

    def test_single_value_kept(self):
        """Single-value list is kept as-is (can't make a range)."""
        info = {"penalty": {"values": [0.5]}}
        result = _ensure_range_param_info(info)
        assert result["penalty"] == {"values": [0.5]}


# ---------------------------------------------------------------------------
# compare_workflows
# ---------------------------------------------------------------------------


@pytest.mark.mcp
@pytest.mark.mcp_slow
class TestCompareWorkflows:
    """Tests for the compare_workflows tool."""

    def test_two_models(self):
        """Compare two model types."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_data")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "decision_tree", "engine": "sklearn"},
            ],
            cv_folds=3,
        )

        assert "Comparison Results" in result
        assert "linear_reg" in result
        assert "decision_tree" in result
        assert "Rankings" in result

    def test_three_models(self):
        """Compare three model types."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare3")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg"},
                {"model_type": "decision_tree"},
                {"model_type": "nearest_neighbor"},
            ],
            cv_folds=3,
        )

        assert "Comparison Results" in result
        assert "Models compared**: 3" in result

    def test_shows_ranking(self):
        """Result contains ranking information."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_rank")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg"},
                {"model_type": "decision_tree"},
            ],
            cv_folds=3,
        )

        assert "Rankings" in result
        assert "All Metrics" in result

    def test_custom_metrics(self):
        """Compare with user-specified metrics."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_met")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg"},
                {"model_type": "decision_tree"},
            ],
            cv_folds=3,
            metrics=["rmse", "mae"],
        )

        assert "rmse" in result.lower()
        assert "mae" in result.lower()

    def test_model_with_params(self):
        """Compare models that include hyperparameters."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_params")

        result = compare_workflows(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_specs=[
                {"model_type": "linear_reg", "engine": "sklearn"},
                {"model_type": "boost_tree", "engine": "xgboost", "params": {"trees": 50}},
            ],
            cv_folds=2,
        )

        assert "Comparison Results" in result
        assert "boost_tree" in result

    def test_empty_model_specs_raises(self):
        """Empty model_specs raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_empty")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="at least one"):
            compare_workflows(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_specs=[],
            )

    def test_missing_model_type_raises(self):
        """model_spec without model_type raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_nomt")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="model_type"):
            compare_workflows(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_specs=[{"engine": "sklearn"}],
            )

    def test_invalid_model_type_raises(self):
        """Invalid model_type in model_specs raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="compare_bad")

        from py_mcp.errors import MCPToolError

        with pytest.raises(MCPToolError, match="Unknown model_type"):
            compare_workflows(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_specs=[{"model_type": "fake_model_xyz"}],
            )
