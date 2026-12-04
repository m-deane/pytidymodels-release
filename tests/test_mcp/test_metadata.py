"""
Tests for MCP metadata tools.

These tools are stateless - they query py-tidymodels registries and return
markdown-formatted strings. No server state or fixtures needed.
"""

import pytest

from py_mcp.tools.metadata import (
    list_models,
    list_engines,
    list_metrics,
    list_recipe_steps,
    list_conformal_methods,
    list_forecast_frequencies,
    list_automl_presets,
    list_feature_selection_steps,
    get_model_info,
    get_available_engines,
    MODEL_CATEGORIES,
    METRIC_INFO,
    STEP_CATEGORIES,
    FEATURE_SELECTION_STEPS,
)
from py_mcp.errors import MCPToolError

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.mcp


# ===================================================================
# Tool 1: list_models
# ===================================================================


class TestListModels:
    """Tests for list_models tool."""

    def test_list_models_default(self):
        """list_models() with no args returns all models."""
        result = list_models()
        assert isinstance(result, str)
        assert "# Available Models" in result
        # Check some models from different categories are present
        assert "linear_reg" in result
        assert "boost_tree" in result
        assert "arima_reg" in result
        assert "naive_bayes" in result

    def test_list_models_category_filter(self):
        """list_models(category=...) filters to that category."""
        result = list_models(category="timeseries")
        assert isinstance(result, str)
        assert "arima_reg" in result
        assert "prophet_reg" in result
        assert "exp_smoothing" in result
        # Should NOT include non-timeseries models
        assert "linear_reg" not in result
        assert "boost_tree" not in result

    def test_list_models_invalid_category(self):
        """Invalid category raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown model category"):
            list_models(category="nonexistent")

    def test_list_models_include_engines(self):
        """include_engines=True adds engine column."""
        result = list_models(category="linear", include_engines=True)
        assert "Engines" in result
        assert "sklearn" in result

    def test_list_models_include_params(self):
        """include_params=True adds default args column."""
        result = list_models(category="linear", include_params=True)
        assert "Default Args" in result

    def test_list_models_all_categories_valid(self):
        """Every category in MODEL_CATEGORIES returns a valid result."""
        for cat in MODEL_CATEGORIES:
            result = list_models(category=cat)
            assert isinstance(result, str)
            assert f"## {cat.title()}" in result.replace("_", " ").title() or cat.title() in result

    def test_list_models_total_count(self):
        """Total count in output matches sum of all category model lists."""
        result = list_models()
        total = sum(len(v) for v in MODEL_CATEGORIES.values())
        assert f"**Total: {total} models" in result


# ===================================================================
# Tool 2: get_model_info
# ===================================================================


class TestGetModelInfo:
    """Tests for get_model_info tool."""

    def test_get_model_info_linear_reg(self):
        """Linear reg returns engines, description, example."""
        result = get_model_info("linear_reg")
        assert isinstance(result, str)
        assert "# linear_reg" in result
        assert "sklearn" in result
        assert "statsmodels" in result
        assert "Example Usage" in result

    def test_get_model_info_boost_tree(self):
        """boost_tree shows all 3 gradient boosting engines."""
        result = get_model_info("boost_tree")
        assert "xgboost" in result
        assert "lightgbm" in result
        assert "catboost" in result

    def test_get_model_info_invalid_type(self):
        """Invalid model type raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown model type"):
            get_model_info("not_a_model")

    def test_get_model_info_has_category(self):
        """Output includes category info."""
        result = get_model_info("arima_reg")
        assert "timeseries" in result.lower()

    def test_get_model_info_has_default_config(self):
        """Output includes default engine and mode."""
        result = get_model_info("rand_forest")
        assert "engine" in result.lower()
        assert "mode" in result.lower()


# ===================================================================
# Tool 3: list_engines
# ===================================================================


class TestListEngines:
    """Tests for list_engines tool."""

    def test_list_engines_all(self):
        """list_engines() with no filter returns all engines."""
        result = list_engines()
        assert isinstance(result, str)
        assert "# All Registered Engines" in result
        assert "sklearn" in result
        assert "statsmodels" in result
        assert "xgboost" in result

    def test_list_engines_for_model(self):
        """list_engines(model_type=...) filters to that model."""
        result = list_engines(model_type="boost_tree")
        assert "xgboost" in result
        assert "lightgbm" in result
        assert "catboost" in result

    def test_list_engines_invalid_model(self):
        """Invalid model type raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown model type"):
            list_engines(model_type="fake_model")

    def test_list_engines_has_total_count(self):
        """Output includes total count summary."""
        result = list_engines()
        assert "Total:" in result

    def test_list_engines_model_with_single_engine(self):
        """Model with a single engine shows correct info."""
        result = list_engines(model_type="causal_forest")
        # causal_forest has econml engine registered
        assert "econml" in result or "No engines registered" in result


# ===================================================================
# Tool 4: list_recipe_steps
# ===================================================================


class TestListRecipeSteps:
    """Tests for list_recipe_steps tool."""

    def test_list_recipe_steps_default(self):
        """list_recipe_steps() with no args returns all steps."""
        result = list_recipe_steps()
        assert isinstance(result, str)
        assert "# Recipe Preprocessing Steps" in result
        assert "step_normalize" in result
        assert "step_lag" in result
        assert "step_dummy" in result

    def test_list_recipe_steps_category_filter(self):
        """Filtering by category returns only that category's steps."""
        result = list_recipe_steps(category="timeseries")
        assert "step_lag" in result
        assert "step_rolling" in result
        # Should not include non-timeseries steps in the table rows
        assert "| `step_dummy`" not in result
        assert "| `step_normalize`" not in result

    def test_list_recipe_steps_invalid_category(self):
        """Invalid category raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown step category"):
            list_recipe_steps(category="nonexistent")

    def test_list_recipe_steps_has_usage_example(self):
        """Output includes usage example."""
        result = list_recipe_steps()
        assert "Recipe" in result
        assert "```python" in result

    def test_list_recipe_steps_all_categories(self):
        """Every category returns a non-empty result."""
        for cat in STEP_CATEGORIES:
            result = list_recipe_steps(category=cat)
            assert isinstance(result, str)
            assert len(result) > 50  # Non-trivial content


# ===================================================================
# Tool 5: list_metrics
# ===================================================================


class TestListMetrics:
    """Tests for list_metrics tool."""

    def test_list_metrics_default(self):
        """list_metrics() returns all metrics."""
        result = list_metrics()
        assert isinstance(result, str)
        assert "# Evaluation Metrics" in result
        assert "rmse" in result
        assert "mae" in result
        assert "accuracy" in result

    def test_list_metrics_regression(self):
        """Regression category includes core regression metrics."""
        result = list_metrics(category="regression")
        assert "rmse" in result
        assert "mae" in result
        assert "r_squared" in result
        # Should not include classification-only metrics in table rows
        assert "| `accuracy`" not in result
        assert "| `precision`" not in result

    def test_list_metrics_classification(self):
        """Classification category includes classification metrics."""
        result = list_metrics(category="classification")
        assert "accuracy" in result
        assert "precision" in result
        assert "roc_auc" in result

    def test_list_metrics_invalid_category(self):
        """Invalid category raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown metric category"):
            list_metrics(category="nonexistent")

    def test_list_metrics_has_usage_example(self):
        """Output includes metric_set usage example."""
        result = list_metrics()
        assert "metric_set" in result
        assert "```python" in result

    def test_list_metrics_all_categories(self):
        """Every category returns valid content."""
        for cat in METRIC_INFO:
            result = list_metrics(category=cat)
            assert isinstance(result, str)
            assert cat.replace("_", " ").title() in result


# ===================================================================
# Tool 6: list_conformal_methods
# ===================================================================


class TestListConformalMethods:
    """Tests for list_conformal_methods tool."""

    def test_list_conformal_methods_returns_string(self):
        """Returns a non-empty markdown string."""
        result = list_conformal_methods()
        assert isinstance(result, str)
        assert "# Conformal Prediction Methods" in result

    def test_list_conformal_methods_all_five(self):
        """All 5 methods are listed."""
        result = list_conformal_methods()
        for method in ["split", "cv+", "jackknife+", "enbpi", "auto"]:
            assert f"`{method}`" in result

    def test_list_conformal_methods_has_complexity(self):
        """Each method shows complexity info."""
        result = list_conformal_methods()
        assert "O(1)" in result
        assert "O(K)" in result
        assert "O(n)" in result

    def test_list_conformal_methods_has_usage(self):
        """Output includes usage example."""
        result = list_conformal_methods()
        assert "conformal_predict" in result
        assert "```python" in result


# ===================================================================
# Tool 7: list_forecast_frequencies
# ===================================================================


class TestListForecastFrequencies:
    """Tests for list_forecast_frequencies tool."""

    def test_list_forecast_frequencies_returns_string(self):
        """Returns a non-empty markdown string."""
        result = list_forecast_frequencies()
        assert isinstance(result, str)
        assert "# Forecast Frequencies" in result

    def test_list_forecast_frequencies_all_codes(self):
        """All frequency codes are listed."""
        result = list_forecast_frequencies()
        for code in ["D", "W", "M", "Q", "Y", "H", "auto"]:
            assert f"`{code}`" in result

    def test_list_forecast_frequencies_has_pandas_freq(self):
        """Pandas frequency equivalents are shown."""
        result = list_forecast_frequencies()
        assert "pandas Freq" in result

    def test_list_forecast_frequencies_has_usage(self):
        """Output includes usage example."""
        result = list_forecast_frequencies()
        assert "forecast" in result
        assert "```python" in result

    def test_list_forecast_frequencies_usage_matches_forecast_signature(self):
        """Usage snippet uses the real forecast(horizon=...) signature.

        WorkflowFit.forecast signature is forecast(horizon, new_data=None,
        conf_level=None) — there is no 'h' or 'freq' parameter. Lock the
        generated copy-paste code against regressing to forecast(h=30, freq=...).
        """
        result = list_forecast_frequencies()
        assert "forecast(horizon=30)" in result
        assert "h=30" not in result
        assert "freq=" not in result


# ===================================================================
# Tool 8: list_automl_presets
# ===================================================================


class TestListAutoMLPresets:
    """Tests for list_automl_presets tool."""

    def test_list_automl_presets_returns_string(self):
        """Returns a non-empty markdown string."""
        result = list_automl_presets()
        assert isinstance(result, str)
        assert "# AutoML Presets" in result

    def test_list_automl_presets_all_five(self):
        """All 5 presets are listed."""
        result = list_automl_presets()
        for preset in ["quick", "interpretable", "full", "ts", "boosting"]:
            assert f"`{preset}`" in result

    def test_list_automl_presets_has_models(self):
        """Each preset lists its models."""
        result = list_automl_presets()
        assert "linear_reg" in result
        assert "boost_tree" in result
        assert "arima_reg" in result

    def test_list_automl_presets_has_timing(self):
        """Each preset includes estimated time."""
        result = list_automl_presets()
        assert "Estimated Time" in result

    def test_list_automl_presets_total_count(self):
        """Output includes total count."""
        result = list_automl_presets()
        assert "**Total: 5 presets" in result


# ===================================================================
# Tool 9: list_feature_selection_steps
# ===================================================================


class TestListFeatureSelectionSteps:
    """Tests for list_feature_selection_steps tool."""

    def test_returns_all_categories(self):
        """All 7 categories appear when no filter is applied."""
        result = list_feature_selection_steps()
        assert isinstance(result, str)
        assert "# Feature Selection Steps" in result
        for cat in FEATURE_SELECTION_STEPS:
            cat_title = cat.replace("_", " ").title()
            assert cat_title in result

    def test_supervised_steps_marked(self):
        """Supervised steps are marked with Yes in the Supervised column."""
        result = list_feature_selection_steps()
        # Boruta is supervised
        assert "step_boruta" in result
        # step_zv is unsupervised
        assert "step_zv" in result
        # Check that both "Yes" and "No" appear in supervised column
        assert "| Yes |" in result
        assert "| No |" in result

    def test_causal_steps_present(self):
        """Causal category lists PCMCI, VARLiNGAM, and Granger steps."""
        result = list_feature_selection_steps(category="causal")
        assert "step_select_pcmci" in result
        assert "step_select_varlingam" in result
        assert "step_select_granger" in result
        assert "Causal" in result

    def test_output_format_markdown_tables(self):
        """Output contains markdown tables with correct headers."""
        result = list_feature_selection_steps()
        assert "| Step |" in result
        assert "| Description |" in result
        assert "| Supervised |" in result
        assert "| Key Parameters |" in result
        assert "```python" in result

    def test_category_filter(self):
        """Filtering by category returns only that category's steps."""
        result = list_feature_selection_steps(category="genetic")
        assert "step_select_genetic_algorithm" in result
        # Should not include steps from other categories in table rows
        assert "| `step_boruta`" not in result
        assert "| `step_zv`" not in result

    def test_invalid_category_raises(self):
        """Invalid category raises MCPToolError."""
        with pytest.raises(MCPToolError, match="Unknown feature_selection category"):
            list_feature_selection_steps(category="nonexistent")

    def test_total_count_matches(self):
        """Total count in output matches the sum of all steps in the constant."""
        result = list_feature_selection_steps()
        total = sum(len(info["steps"]) for info in FEATURE_SELECTION_STEPS.values())
        assert f"**Total: {total} feature selection steps" in result

    def test_all_categories_individually(self):
        """Every category returns non-empty content when used as filter."""
        for cat in FEATURE_SELECTION_STEPS:
            result = list_feature_selection_steps(category=cat)
            assert isinstance(result, str)
            assert len(result) > 100


# ===================================================================
# Tool 10: get_available_engines
# ===================================================================


class TestGetAvailableEngines:
    """Tests for get_available_engines tool."""

    def test_linear_reg_engines(self):
        """linear_reg should list sklearn (and possibly statsmodels)."""
        result = get_available_engines("linear_reg")
        assert isinstance(result, str)
        assert "# Available Engines for `linear_reg`" in result
        assert "sklearn" in result

    def test_boost_tree_engines(self):
        """boost_tree should list xgboost, lightgbm, catboost."""
        result = get_available_engines("boost_tree")
        assert "xgboost" in result
        assert "lightgbm" in result
        assert "catboost" in result
        assert "hist_gradient" in result
        assert "**Engines:** 4" in result

    def test_unknown_model_type(self):
        """MCPToolError on unknown model type."""
        with pytest.raises(MCPToolError, match="Unknown model type"):
            get_available_engines("fake_model")

    def test_output_has_parameters(self):
        """Output contains parameter names for at least one engine."""
        result = get_available_engines("boost_tree")
        # boost_tree engines should have param_map entries like 'trees', 'tree_depth', etc.
        assert "Parameter" in result or "param" in result.lower()

    def test_single_engine_model(self):
        """Model with a single engine returns valid output."""
        result = get_available_engines("prophet_reg")
        assert "prophet" in result
        assert "**Engines:** 1" in result


@pytest.mark.mcp
def test_list_skills_lists_seeded_items_and_can_load_one():
    from py_mcp.tools.metadata import list_skills

    text = list_skills()
    assert "vintage_pit_safety" in text
    assert "mcp_host_usage" in text
    assert "fit_forecast" in text
    assert "run_workflow" not in text
    loaded = list_skills(name="mcp_host_usage")
    assert "mcp_host_usage" in loaded
    assert "name:" in loaded or "description" in loaded.lower()
    with pytest.raises(MCPToolError, match="unknown skill"):
        list_skills(name="not_a_skill")
