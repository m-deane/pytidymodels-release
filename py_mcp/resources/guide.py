"""
``guide://usage`` resource: the full usage guide for the py-tidymodels MCP server.

This text used to be the server ``instructions``. Claude Code truncates server
instructions at 2,048 characters, so the instructions now carry only a short
routing summary (``py_mcp.server.SERVER_INSTRUCTIONS``) and point here.
"""

from py_mcp.server import mcp

USAGE_GUIDE = """\
# py-tidymodels MCP usage guide

MCP server for py-tidymodels: a Python port of R's tidymodels ecosystem for time series regression and forecasting.

## Quick Reference — Tool Categories
- **Discovery**: `list_models`, `list_engines`, `get_model_info`, `get_available_engines`, `list_recipe_steps`, `list_feature_selection_steps`, `list_metrics`, `list_conformal_methods`, `list_forecast_frequencies`, `list_automl_presets`, `list_selectors`
- **Data**: `load_dataset`, `explore_dataset`, `profile_for_modeling`, `transform_dataset`, `list_registered_datasets`, `list_datasets_info`
- **Formulas**: `generate_formula`, `generate_formula_combinations`
- **Recipes**: `build_recipe`, `prep_recipe`, `juice_recipe`, `print_recipe`, `validate_recipe`, `recommend_recipe_steps`, `list_recipe_steps`
- **Single model**: `build_and_fit_workflow`, `predict_new_data`, `evaluate_model`, `extract_outputs`, `generate_forecast`, `set_model_engine`, `tidy_model`, `glance_model`, `augment_model`, `multi_predict_model`
- **Forecast table**: `forecast_table_model` lists registered fits. It does not predict.
- **Atomic workflow**: `create_workflow` → `add_formula`/`add_recipe` → `add_model`/`add_step` → `fit_workflow`, `bake_preview`, `extract_preprocessed_data`, `inspect_workflow`, `get_recipe_info`, `list_workflows`
- **Multi-model**: `create_workflowset`/`from_cross_workflowset` → `fit_workflowset` (CV) or `fit_workflowset_models` (full fit), `collect_predictions_workflowset`, `autoplot_workflowset`, `generate_recipe_grid`
- **Grouped/panel**: `fit_nested_workflow`, `fit_workflowset_nested`, `fit_workflowset_global`, `forecast_nested`, `reconcile_forecasts`, `extract_best_workflow_nested`
- **Comparison**: `rank_workflowset`, `collect_workflowset_metrics`, `extract_model_comparison`, `filter_coefficients`, `filter_stats`, `compare_workflows`
- **Tuning**: `tune_hyperparameters` (grid, random, race_anova, bayes, resamples, genetic, sim_anneal); `run_nested_tuning` (nested CV: unbiased estimate of the tune-then-select procedure, per-fold selections, agreement)
- **Formula search**: `run_formula_search` (multi-round, per-round progress, resumable by search_id), `cancel_formula_search` (stop after the current round; returns the partial result). Long tools send progress notifications and stop their worker when the request is cancelled.
- **Evaluation**: `export_results`, `compare_forecasts`, `compute_conformal_intervals`, `compare_conformal_methods`, `compare_conformal_workflowset`, `what_if_predict`
- **Interpretation**: `explain_with_shap`, `generate_model_story`, `variable_report` (one-page EDA pack)
- **Sensitivity**: `sensitivity_run` (full dispatcher), `sensitivity_importance` (PFI / Morris), `importance_stability` (PFI / LOFO / linear SHAP across resamples), `sensitivity_curves` (PDP / ICE / ALE / OAT), `sensitivity_scenario` (tornado / elasticity / OAT)
- **Visualization**: `get_plot` (residuals, forecast, acf, pacf, comparison)
- **Planning & assurance**: `plan_resamples` (build a CV scheme and audit it for leakage), `get_engine_capabilities` (JSON engine/param support), `check_causal_assumptions` and `estimate_treatment_effect` (ATE with assumption checks), `snapshot_registered_dataset` / `list_dataset_snapshots` / `load_dataset_snapshot` (content-hashed data lineage)
- **Advanced**: `fit_stacks`, `run_backtest` (rolling-origin), `run_vintage_backtest` (VintageCV), `compare_models_diebold_mariano`, `log_workflow_to_mlflow`, `generate_storyset`, `validate_workflow`

## Standard Workflow
1. **Load**: `load_dataset` (CSV string or file path under `MCP_DATA_ROOT`)
2. **Profile**: `profile_for_modeling` — detects data type (time_series / panel / cross_sectional), NaN patterns, model/recipe/CV recommendations
3. **Transform**: `transform_dataset` — rename, drop, cast, filter, fill NaN, sort
4. **Formulas**: `generate_formula` (single) or `generate_formula_combinations` (multiple: combination, leave_one_out, positional modes)
5. **Build**: `create_workflowset` or `from_cross_workflowset` (formulas x models)
6. **Fit**: `fit_workflowset` (CV evaluation) or `fit_workflowset_models` (full fits)
7. **Rank**: `rank_workflowset` or `filter_stats`
8. **Extract**: `extract_model_comparison` / `filter_coefficients`
9. **Interpret**: `explain_with_shap` or `generate_model_story`

## Recommended Tool Chains
**Quick model comparison**: `load_dataset` → `profile_for_modeling` → `generate_formula` → `compare_workflows` (evaluates 2+ models with CV)
**Full analysis pipeline**: `load_dataset` → `profile_for_modeling` → `generate_formula_combinations` → `from_cross_workflowset` → `fit_workflowset_models` → `filter_stats` → `filter_coefficients`
**Time series forecasting**: `load_dataset` → `build_and_fit_workflow` (arima_reg/prophet_reg) → `generate_forecast` → `get_plot(forecast)`
**Panel/grouped**: `load_dataset` → `fit_workflowset_nested` or `fit_workflowset_global` → `forecast_nested` → `reconcile_forecasts`
**Uncertainty quantification**: `build_and_fit_workflow` → `compute_conformal_intervals` or `compare_conformal_methods`
**Export**: `export_results(content='outputs'/'coefficients'/'stats', format='csv')`
**Smart recipe building**: `load_dataset` -> `recommend_recipe_steps` -> `build_recipe` (preview) -> `prep_recipe`
**Recipe inspection**: `build_recipe` → `validate_recipe` → `prep_recipe` → `juice_recipe` / `print_recipe` / `get_recipe_info`
**WorkflowSet analysis**: `from_cross_workflowset` → `fit_workflowset` → `collect_predictions_workflowset` / `autoplot_workflowset` / `collect_workflowset_metrics`

## Data Type Patterns
- **Time series**: Has date column. Models: `arima_reg`, `boost_tree`, `linear_reg`. Recipe: `step_lag`, `step_rolling`. CV: `time_series_cv`.
- **Panel/grouped**: Date + group columns. `fit_nested_workflow` (per-group) or `fit_workflowset_global` (pooled). Recipe: `step_lag` per group.
- **Cross-sectional**: No date column. Models: `linear_reg`, `boost_tree`, `rand_forest`. CV: `vfold_cv`.

## Common Pitfalls
- Always call `profile_for_modeling` first — it detects data type, NaN issues, and recommends models/recipes/CV strategies
- For time series: always pass `date_column=` to split/CV functions
- Check `list_engines(model_type)` before specifying an engine
- Use `step_lag(lags=[1,7,14])` not `step_lag(lag=1)` — the param is `lags` (list)
- Dot notation `y ~ .` auto-excludes datetime columns
- For statistical inference: check p_value < 0.05, VIF < 5 in coefficients
- For prediction: compare RMSE across models; R² > 0.7 is a reasonable baseline
- Use `list_registered_datasets` / `list_registered_models` to check what's loaded
- Use `validate_workflow` for dry-run validation before fitting
- For time series or panels run `plan_resamples` before tuning or comparing models: fix every error-level finding in its audit (read `guide://leakage` for the full checklist)
"""


@mcp.resource(
    "guide://usage",
    name="usage_guide",
    description=(
        "Full usage guide: tool categories, standard workflow, recommended tool "
        "chains, data-type patterns and common pitfalls."
    ),
    mime_type="text/markdown",
)
def usage_guide() -> str:
    """Return the full usage guide as Markdown."""
    return USAGE_GUIDE


LEAKAGE_GUIDE = """\
# Leakage checklist for py-tidymodels

Leakage = information from the test period or the outcome reaching the model during training.
It makes validation scores look better than real performance. Check each stage.

## Splits
- Time series: training data must end before the test data begins. Never use random folds (`vfold_cv`).
- Run `plan_resamples` and fix every `error` in its audit before fitting or tuning.
- If the label spans h periods (an h-step forecast target), keep at least h rows between train and test: set `lag` (time_series_cv) or `purge`/`embargo` (purged_cv) and pass `target_horizon=h`.
- Panels: `group_vfold_cv` keeps each group in one fold; `time_series_nested_cv` runs a separate CV per group; `time_series_global_cv` uses the same date folds for all groups.
- Sort by the date column first; unsorted data makes every window meaningless.

## Recipes (preprocessing)
- Default column selectors exclude the outcome; name the outcome explicitly only on purpose.
- Lags and rolling windows on panel data need `group_by` so they reset per group.
- Preprocessing is fitted on the training fold only: prep inside the workflow, not on the full dataset beforehand.
- Do not build features from the outcome (for example a rolling mean of the target that includes the current row).

## Formulas
- `generate_formula` reports names that cannot be used safely (spaces, operators, `I()`); rename columns with `transform_dataset` first.

## Tuning and selection
- Tune with resamples, then judge the chosen model once on held-out data; do not pick the best model on the test set.
- With many candidates, the best score is partly luck: prefer the simplest model within one standard error of the best.

## Backtests
- Use `run_vintage_backtest` (point-in-time data) when values are revised after publication; `run_backtest` is rolling-origin only.

## Causal questions
- Run `check_causal_assumptions` before `estimate_treatment_effect`. Unconfoundedness cannot be tested from data.
"""

PACKAGE_GUIDE = """\
# Which method for which situation

## Resampling (`plan_resamples`)
| Situation | Scheme |
|---|---|
| One time series, forecasting ahead | `time_series_cv` (expanding or rolling origin; set `lag` to the forecast horizon) |
| Labels overlap in time (multi-step targets) | `purged_cv` with `purge` and `embargo` |
| Many series, one model each | `time_series_nested_cv` |
| Many series, one pooled model | `time_series_global_cv` |
| Cross-sectional data, groups must not be split | `group_vfold_cv` |
| Cross-sectional data, no time or groups | `vfold_cv` |

## Hierarchical forecasts
- Pass `group_columns` to `reconcile_forecasts` from the top level to the bottom, for example ["region", "store"].
- `bottom_up`: sums bottom-level forecasts upward; safest default. `top_down`: splits the top forecast; smooth, ignores bottom detail. `min_trace_ols`, `min_trace_wls`, `optimal`: use all levels to minimise error variance; most accurate when there is enough history.

## Causal effects
- Treatment must be 0/1, covariates numeric and complete. `estimate_treatment_effect` with `aipw` gives an estimate with a standard error; meta-learners give a point estimate and interval.
- Balance (standardised mean difference above 0.1) and overlap (propensity scores away from 0 and 1) limit what the data can support.

## Engines
- `get_engine_capabilities` lists, per model and engine, whether it uses the standard path or the raw time-series path and which hyperparameters it ignores.

## Sensitivity results
- Read the `caveats` in `sensitivity_run` output: correlated features make permutation importance and PDP unreliable; prefer ALE.
"""

COVERAGE_GUIDE = """\
# Which py-tidymodels packages the MCP server covers

| Package | MCP coverage |
|---|---|
| py_parsnip (models) | `list_models`, `get_model_info`, `list_engines`, `get_available_engines`, `get_engine_capabilities`, `build_and_fit_workflow`, `tidy_model`, `glance_model`, `augment_model`, `multi_predict_model` |
| py_recipes | `list_recipe_steps`, `build_recipe`, `prep_recipe`, `validate_recipe`, `recommend_recipe_steps` |
| py_rsample | `plan_resamples` (all schemes with a leakage audit) |
| py_workflows, py_workflowsets | `create_workflow`, `fit_workflow`, `from_cross_workflowset`, `fit_workflowset`, `rank_workflowset`, `forecast_table_model` and related |
| py_tune | `tune_hyperparameters`, `run_nested_tuning`, `run_formula_search` |
| py_yardstick | `evaluate_model`, `list_metrics` |
| py_interpret | `explain_with_shap` (markdown table plus a JSON fact sheet; needs the optional shap package), `explain_partial_effects` (GAM smooths, otherwise PDP) |
| py_sensitivity | `sensitivity_run`, `sensitivity_importance`, `sensitivity_curves`, `sensitivity_scenario`, `importance_stability` (each reports caveats) |
| py_visualize | `get_plot` (adds JSON chart facts and alt text) |
| py_stacks | `fit_stacks` |
| py_backtest | `run_backtest`, `run_vintage_backtest` |
| py_reconcile | `reconcile_forecasts` |
| py_causal | `check_causal_assumptions`, `estimate_treatment_effect` |
| py_optimize | `optimize_inputs`, `list_optimize_engines` |
| py_hardhat (lineage) | `snapshot_registered_dataset`, `list_dataset_snapshots`, `load_dataset_snapshot` |
| py_mlflow | `log_workflow_to_mlflow`, `generate_model_card`, `detect_data_drift` (both need mlflow installed) |
| py_signals | `run_signal_workflow` |
| py_story | `generate_model_story`, `generate_storyset`, `variable_report` |
| py_skills_ai | `list_skills` (lists seeded skills, workflows, hooks and evals; does not run them) |
"""


@mcp.resource(
    "guide://leakage",
    name="leakage_checklist",
    description=(
        "Leakage checklist: splits, recipes, formulas, tuning, backtests and " "causal questions."
    ),
    mime_type="text/markdown",
)
def leakage_checklist() -> str:
    """Return the leakage checklist as Markdown."""
    return LEAKAGE_GUIDE


@mcp.resource(
    "guide://methods",
    name="method_selection_guide",
    description=(
        "Which resampling scheme, reconciliation method and causal estimator to "
        "use for which situation."
    ),
    mime_type="text/markdown",
)
def method_selection_guide() -> str:
    """Return the method-selection guide as Markdown."""
    return PACKAGE_GUIDE


@mcp.resource(
    "guide://coverage",
    name="package_coverage",
    description="Which py-tidymodels packages the MCP server exposes, and the gaps.",
    mime_type="text/markdown",
)
def package_coverage() -> str:
    """Return the package-to-tool coverage map as Markdown."""
    return COVERAGE_GUIDE
