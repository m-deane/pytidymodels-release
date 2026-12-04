"""
MCP Prompts for py-tidymodels workflow guidance.

These prompts codify the recommended tool chains documented in the server
instructions. Each prompt returns a list of Message objects that guide the LLM
through a multi-step workflow using the available MCP tools.

Prompts are surfaced by hosts as selectable workflow templates. When chosen,
the returned messages seed the conversation with structured instructions for
completing the analysis pipeline.
"""

try:
    # fastmcp 3.x
    from fastmcp.prompts.prompt import Message
except ImportError:  # pragma: no cover - version-dependent import
    # fastmcp 4.0 moved Message out of prompts.prompt
    from fastmcp.prompts.base import Message

from py_mcp.server import mcp

# ---------------------------------------------------------------------------
# Prompt 1: quick_comparison
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="quick_comparison",
    description=(
        "Quick model comparison workflow. Load data, profile it, and compare "
        "multiple models with cross-validation in just a few steps."
    ),
)
def quick_comparison(
    target_column: str = "y",
    model_types: str = "linear_reg, boost_tree, rand_forest",
) -> list[Message]:
    """Quick model comparison: load, profile, compare models with CV."""
    models_list = [m.strip() for m in model_types.split(",")]
    models_formatted = ", ".join(f'"{m}"' for m in models_list)

    return [
        Message(
            role="user",
            content=(
                f"I want to quickly compare multiple models for predicting "
                f"'{target_column}'. Please follow these steps:\n\n"
                f"1. **Load**: Use `load_dataset` to load the data.\n"
                f"2. **Profile**: Use `profile_for_modeling` to detect data type, "
                f"NaN patterns, and get recommendations.\n"
                f"3. **Formula**: Use `generate_formula` with target='{target_column}' "
                f"and predictors='.' for all predictors.\n"
                f"4. **Compare**: Use `compare_workflows` with the formula and "
                f"model_types=[{models_formatted}] to evaluate with cross-validation.\n"
                f"5. **Summarize**: Report the best model by RMSE and R-squared, "
                f"and any notable findings from the profile.\n\n"
                f"If the data is time series, use time_series_cv; otherwise use vfold_cv."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 2: full_pipeline
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="full_pipeline",
    description=(
        "Complete analysis pipeline: load data, profile, generate formula "
        "combinations, create a WorkflowSet crossing formulas and models, "
        "fit all workflows, rank results, and extract the best model's "
        "coefficients and statistics."
    ),
)
def full_pipeline(
    target_column: str = "y",
) -> list[Message]:
    """Full analysis pipeline from data load to ranked model comparison."""
    return [
        Message(
            role="user",
            content=(
                f"I want a thorough model comparison for predicting "
                f"'{target_column}'. Please follow the full pipeline:\n\n"
                f"1. **Load**: Use `load_dataset` to load the data.\n"
                f"2. **Profile**: Use `profile_for_modeling` to detect data type "
                f"and get modeling recommendations.\n"
                f"3. **Formulas**: Use `generate_formula_combinations` to create "
                f"multiple formula variants (combination mode with the top predictors).\n"
                f"4. **WorkflowSet**: Use `from_cross_workflowset` to cross all "
                f"formulas with recommended models.\n"
                f"5. **Fit**: Use `fit_workflowset_models` to train all workflows.\n"
                f"6. **Rank**: Use `rank_workflowset` by RMSE to find the best.\n"
                f"7. **Filter stats**: Use `filter_stats` on the top-ranked workflow.\n"
                f"8. **Coefficients**: Use `filter_coefficients` to examine the best "
                f"model's parameters (check p-values < 0.05, VIF < 5).\n"
                f"9. **Summarize**: Provide a clear summary of findings including "
                f"the best model, key predictors, and any statistical concerns."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 3: time_series_forecast
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="time_series_forecast",
    description=(
        "Time series forecasting workflow. Load time series data, fit "
        "ARIMA or Prophet models, generate multi-step forecasts, and "
        "visualize the results."
    ),
)
def time_series_forecast(
    target_column: str = "y",
    date_column: str = "date",
    horizon: int = 30,
    model_type: str = "arima_reg",
) -> list[Message]:
    """Time series forecasting: load, fit, forecast, plot."""
    return [
        Message(
            role="user",
            content=(
                f"I want to forecast '{target_column}' for {horizon} steps ahead "
                f"using time series models. Please follow these steps:\n\n"
                f"1. **Load**: Use `load_dataset` with date_columns=['{date_column}'].\n"
                f"2. **Profile**: Use `profile_for_modeling` to confirm time series "
                f"data type and check for NaN patterns.\n"
                f"3. **Check the split (leakage)**: Training data must end before the "
                f"test data begins; never use random folds (`vfold_cv`) on time series. "
                f"Use `plan_resamples` with scheme='time_series_cv', "
                f"date_column='{date_column}' and target_horizon={horizon}, and fix every "
                f"error in its audit before fitting.\n"
                f"4. **Fit**: Use `build_and_fit_workflow` with model_type='{model_type}', "
                f"target='{target_column}', and date_column='{date_column}'.\n"
                f"5. **Forecast**: Use `generate_forecast` with h={horizon} to produce "
                f"multi-step ahead predictions.\n"
                f"6. **Plot**: Use `get_plot` with plot_type='forecast' to visualize "
                f"actual vs. forecasted values.\n"
                f"7. **Diagnostics**: Use `get_plot` with plot_type='residuals' to "
                f"check model adequacy, and plot_type='acf' for residual autocorrelation.\n"
                f"8. **Summarize**: Report the model's fit statistics (RMSE, MAE) and "
                f"any concerns from the diagnostics."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 4: panel_analysis
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="panel_analysis",
    description=(
        "Panel/grouped data analysis. Load panel data with group columns, "
        "fit nested or global models per group, generate per-group forecasts, "
        "and optionally reconcile hierarchical forecasts."
    ),
)
def panel_analysis(
    target_column: str = "y",
    date_column: str = "date",
    group_column: str = "group",
    horizon: int = 12,
) -> list[Message]:
    """Panel data analysis: load, fit nested/global, forecast, reconcile."""
    return [
        Message(
            role="user",
            content=(
                f"I have panel/grouped data with groups in '{group_column}'. "
                f"I want to model '{target_column}' per group. "
                f"Please follow these steps:\n\n"
                f"1. **Load**: Use `load_dataset` with date_columns=['{date_column}'].\n"
                f"2. **Profile**: Use `profile_for_modeling` to confirm panel data type "
                f"and identify group structure.\n"
                f"3. **Build WorkflowSet**: Use `from_cross_workflowset` with "
                f"recommended models (e.g., linear_reg, boost_tree).\n"
                f"4. **Fit nested**: Use `fit_workflowset_nested` with "
                f"group_column='{group_column}' to train per-group models.\n"
                f"5. **Forecast**: Use `forecast_nested` with h={horizon} to generate "
                f"per-group forecasts.\n"
                f"6. **Reconcile** (optional): If groups form a hierarchy, use "
                f"`reconcile_forecasts` to ensure coherent forecasts across levels.\n"
                f"7. **Compare**: Use `collect_workflowset_metrics` to compare "
                f"model performance across groups.\n"
                f"8. **Summarize**: Report which models work best for which groups, "
                f"and any groups with poor fit that need attention."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 5: uncertainty_quantification
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="uncertainty_quantification",
    description=(
        "Uncertainty quantification workflow. Fit a model, compute conformal "
        "prediction intervals with multiple methods, and compare their "
        "coverage and interval widths."
    ),
)
def uncertainty_quantification(
    target_column: str = "y",
    alpha: float = 0.05,
    model_type: str = "linear_reg",
) -> list[Message]:
    """Uncertainty quantification: fit, conformal intervals, compare methods."""
    coverage_pct = int((1 - alpha) * 100)
    return [
        Message(
            role="user",
            content=(
                f"I want prediction intervals for '{target_column}' with "
                f"{coverage_pct}% coverage. Please follow these steps:\n\n"
                f"1. **Load**: Use `load_dataset` to load the data.\n"
                f"2. **Profile**: Use `profile_for_modeling` to understand the data.\n"
                f"3. **Fit**: Use `build_and_fit_workflow` with model_type='{model_type}' "
                f"and target='{target_column}'.\n"
                f"4. **Conformal intervals**: Use `compute_conformal_intervals` with "
                f"alpha={alpha} and method='auto' to get prediction intervals.\n"
                f"5. **Compare methods**: Use `compare_conformal_methods` to evaluate "
                f"all 5 conformal methods (split, cv+, jackknife+, enbpi, auto) and "
                f"compare their interval widths and computation times.\n"
                f"6. **Summarize**: Report which method gives the tightest intervals "
                f"while maintaining the target {coverage_pct}% coverage, and recommend "
                f"the best method for the data size and type."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 6: smart_recipe
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="smart_recipe",
    description=(
        "Smart recipe building workflow. Load data, get AI-driven step "
        "recommendations based on data characteristics, build and prep "
        "a recipe, then inspect the results."
    ),
)
def smart_recipe(
    target_column: str = "y",
    intent: str = "prediction",
) -> list[Message]:
    """Smart recipe building: load, recommend steps, build, prep, inspect."""
    return [
        Message(
            role="user",
            content=(
                f"I want to build an optimal preprocessing recipe for predicting "
                f"'{target_column}' (intent: {intent}). Please follow these steps:\n\n"
                f"1. **Load**: Use `load_dataset` to load the data.\n"
                f"2. **Profile**: Use `profile_for_modeling` to understand data "
                f"characteristics, NaN patterns, and column types.\n"
                f"3. **Recommend**: Use `recommend_recipe_steps` with "
                f"target='{target_column}' and intent='{intent}' to get prioritized "
                f"step recommendations based on the data.\n"
                f"4. **Build**: Use `build_recipe` with the recommended steps to "
                f"create a recipe (preview mode).\n"
                f"5. **Validate**: Use `validate_recipe` to check for configuration "
                f"issues before prepping.\n"
                f"6. **Prep**: Use `prep_recipe` to fit the recipe to training data.\n"
                f"7. **Inspect**: Use `juice_recipe` to see the transformed data, "
                f"and `print_recipe` to see the step summary.\n"
                f"8. **Summarize**: Report what transformations were applied, "
                f"how many features were created/removed, and any warnings."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 7: split_planning
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="split_planning",
    description=(
        "Plan a leakage-free resampling scheme. Pick a scheme for the data type, "
        "build it, and fix every error in the leakage audit before any model is fit."
    ),
)
def split_planning(
    date_column: str = "date",
    group_column: str = "",
    horizon: int = 12,
) -> list[Message]:
    """Resampling plan with a leakage audit (nothing is fitted)."""
    group_hint = (
        f"The data are grouped by '{group_column}': use `time_series_nested_cv` (a "
        f"separate CV per group) or `time_series_global_cv` (same folds for all groups). "
        if group_column
        else "If the data hold several series, add group_column and use the nested or global scheme. "
    )
    return [
        Message(
            role="user",
            content=(
                f"I need a resampling plan that cannot leak the future into training. "
                f"Please follow these steps:\n\n"
                f"1. **Load and profile**: `load_dataset` then `profile_for_modeling` to "
                f"confirm the data type and that '{date_column}' is sorted.\n"
                f"2. **Choose a scheme**: time series -> `time_series_cv` (rolling or "
                f"expanding origin) or `purged_cv` when labels span several rows. {group_hint}"
                f"Random folds (`vfold_cv`) are NOT valid for time series.\n"
                f"3. **Build and audit**: call `plan_resamples` with the chosen scheme, "
                f"date_column='{date_column}', initial, assess, lag and "
                f"target_horizon={horizon}. Leakage rule: the last training date must be "
                f"before the first test date, and at least target_horizon rows must "
                f"separate them (use lag or purge/embargo).\n"
                f"4. **Fix**: every `error` finding must be resolved; investigate each "
                f"`warning` (usually raise lag, purge or embargo) and call "
                f"`plan_resamples` again until the audit is clean.\n"
                f"5. **Report**: the final arguments, the number of folds, the first and "
                f"last fold's date ranges, and any warnings you accepted and why."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 8: causal_analysis
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="causal_analysis",
    description=(
        "Estimate an average treatment effect with assumption checks. Verify the "
        "testable assumptions first, then estimate, and state what cannot be tested."
    ),
)
def causal_analysis(
    outcome: str = "y",
    treatment: str = "treated",
    covariates: str = "",
) -> list[Message]:
    """Treatment-effect estimation guarded by assumption checks."""
    cov_text = covariates or "the confounders you have identified"
    return [
        Message(
            role="user",
            content=(
                f"I want the average effect of '{treatment}' on '{outcome}', adjusting "
                f"for {cov_text}. Please follow these steps:\n\n"
                f"1. **Load**: `load_dataset`, then `explore_dataset` to confirm "
                f"'{treatment}' is 0/1 and covariates are numeric with no missing values "
                f"(use `transform_dataset` to fix).\n"
                f"2. **Check assumptions**: call `check_causal_assumptions`. Resolve every "
                f"`error`. Treat `imbalanced_covariate` and `poor_overlap` warnings as "
                f"limits on what you can claim.\n"
                f"3. **Estimate**: call `estimate_treatment_effect` with method='aipw' "
                f"(it refuses to run if the checks have errors). Optionally compare with "
                f"a meta-learner such as 't-learner'.\n"
                f"4. **Report**: the ATE, its 95% interval and p-value, the sample used, "
                f"and the assumption findings. State plainly that unconfoundedness and "
                f"collider/mediator status cannot be tested from the data, and which "
                f"covariates you assumed are valid confounders and why. Do not describe "
                f"the result as proof of causation."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 9: hierarchical_forecast
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="hierarchical_forecast",
    description=(
        "Hierarchical forecasting end to end: audit the split, fit per-group models, "
        "forecast, and reconcile so child forecasts add up to their parents."
    ),
)
def hierarchical_forecast(
    target_column: str = "y",
    date_column: str = "date",
    levels: str = "region,store",
    horizon: int = 12,
) -> list[Message]:
    """Hierarchical forecast: plan, fit nested, forecast, reconcile."""
    level_list = [lv.strip() for lv in levels.split(",") if lv.strip()]
    return [
        Message(
            role="user",
            content=(
                f"My data form a hierarchy {' > '.join(level_list)} (top to bottom). I "
                f"want coherent forecasts of '{target_column}' for {horizon} periods. "
                f"Please follow these steps:\n\n"
                f"1. **Load and profile**: `load_dataset` with date_columns="
                f"['{date_column}'], then `profile_for_modeling`.\n"
                f"2. **Audit the split**: `plan_resamples` with "
                f"scheme='time_series_nested_cv', date_column='{date_column}', "
                f"group_column='{level_list[-1] if level_list else 'group'}' and "
                f"target_horizon={horizon}; fix every error.\n"
                f"3. **Fit**: `fit_nested_workflow` with group_col set to the bottom "
                f"level.\n"
                f"4. **Forecast**: `forecast_nested` with h={horizon}.\n"
                f"5. **Reconcile**: `reconcile_forecasts` with group_columns="
                f"{level_list!r}. Methods: 'bottom_up' keeps the bottom-level forecasts "
                f"and sums upward (safe default); 'top_down' splits the top forecast "
                f"(smooth but ignores bottom detail); 'min_trace_ols'/'min_trace_wls'/"
                f"'optimal' combine all levels to minimise forecast error variance "
                f"(best accuracy, needs enough history).\n"
                f"6. **Check coherence and report**: confirm child forecasts sum to "
                f"their parents, compare accuracy before and after reconciling, and "
                f"state which method you chose and why."
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Prompt 10: reproducible_experiment
# ---------------------------------------------------------------------------


@mcp.prompt(
    name="reproducible_experiment",
    description=(
        "Record exactly which data an experiment used: snapshot the dataset with a "
        "content hash, then reload and verify it before modelling."
    ),
)
def reproducible_experiment(snapshot_name: str = "experiment_data") -> list[Message]:
    """Dataset lineage: snapshot, list, reload."""
    return [
        Message(
            role="user",
            content=(
                f"I want this experiment to be reproducible. Please follow these "
                f"steps:\n\n"
                f"1. **Load**: `load_dataset` and clean it with `transform_dataset` until "
                f"it is the data you will model.\n"
                f"2. **Freeze**: `snapshot_registered_dataset` with name='{snapshot_name}'. "
                f"Record the returned version and content_hash.\n"
                f"3. **Verify**: `list_dataset_snapshots` for '{snapshot_name}' and "
                f"confirm the hash matches.\n"
                f"4. **Model from the snapshot**: `load_dataset_snapshot` returns a new "
                f"dataset ID (the hash is re-checked on load); use that ID for "
                f"`profile_for_modeling`, `plan_resamples` and fitting.\n"
                f"5. **Report**: the snapshot name, version and content_hash, so the same "
                f"data can be reloaded and verified later."
            ),
        ),
    ]
