# SW6 textbook impact

The MCP server gained two tools and three behaviour changes. Chapter 44, chapter 48, `docs/api/mcp.rst`, and both copies of the MCP server guide still describe the old surface.

## What changed

`list_skills(name: str = "") -> str` lives in `py_mcp/tools/metadata.py`. With no name it prints the seeded catalogue from `py_skills_ai.list_items()`. With a skill name it returns `load_skill(name)` (frontmatter, then body). A workflow, hook, or eval name raises. The tool does not call `run_workflow`, `run_hook`, or `run_evals`.

A call on this checkout printed:

```
### py_skills_ai catalogue

- skill `vintage_pit_safety` (skills/vintage_pit_safety/SKILL.md)
- skill `mcp_host_usage` (skills/mcp_host_usage/SKILL.md)
- workflow `fit_forecast` (workflows/fit_forecast.py)
```

`explain_partial_effects(ctx, model_id, feature="", grid_resolution=50, max_rows=200) -> str` lives in `py_mcp/tools/interpretation.py`. It calls `py_interpret.partial_effects`. An empty `feature` uses every numeric predictor. Several names are comma-separated. Repeated names are kept once, at most 20 names, and the argument itself at most 2000 characters. `grid_resolution` has to be an integer from 20 to 100. The reply is a markdown table with `feature`, `x_grid`, `y_effect`, and `method`.

On a 40-row `linear_reg` fit of `y ~ x1` (`grid_resolution=20`, `max_rows=4`) the first rows were:

```
| feature   | x_grid   | y_effect   | method   |
| x1        | -1.3608  | -1.9323    | pdp      |
| x1        | -1.2202  | -1.7277    | pdp      |
```

The table said it was showing 4 of 20 rows. `method` was `pdp`.

`compare_models_diebold_mariano(ctx, model_id_a, model_id_b, metric="rmse", alpha=0.05, h=1)` now calls `py_yardstick.forecast_eval.dm_test`. `rmse` and `mse` are squared loss. `mae` is absolute loss. `h` is the horizon, from 1 to 24, and starts at 1. The two residual columns have to be the same length. The printed p-value is the library's HLN p-value.

`generate_storyset` raises `MCPToolError` when `compare_importance` fails. It used to return that failure as ordinary text.

Preview sizes are bounded. `max_rows` on `export_results`, `juice_recipe`, `extract_preprocessed_data`, and `collect_predictions_workflowset` must be an integer from 1 to 2000. `get_plot` `width` and `height` must be integers from 64 to 1600. A PNG over 2,000,000 bytes is left out of the reply, and the text says `Image omitted`.

## Chapters, quickstarts and API pages that are now wrong or incomplete

`textbook/textbook/chapters/44-mcp-for-modelers.md` says the interpretation module has 1 tool, `explain_with_shap`, and the metadata module has 11. Those counts are 2 and 12. The total line says "112 tools across 20 modules". The live server registers 114 tools across the same 20 modules. The sentence "py_skills_ai ... is not one of these 20 modules" is still right about the module list. It now needs a following sentence that `list_skills` is the read-only catalogue.

`textbook/textbook/chapters/48-agentic-workflows.md` opens with "Chapter 44 teaches the 112 MCP tools." The figure caption says "112 tools across 20 modules."

`docs/api/mcp.rst` line 4 says "through 112 MCP tools" and line 11 says "**112 MCP Tools across 20 Modules:**". `tests/test_mcp/test_annotations_and_counts.py` records the lag as exactly `explain_partial_effects` and `list_skills`. When that page is updated, that set goes back to empty or the test fails.

`textbook/mkdocs.yml` labels the guide "MCP Server (110 Tools)". `textbook/textbook/quickstart/MCP_SERVER_GUIDE.md` and the stale copy `quickstart/MCP_SERVER_GUIDE.md` list `compare_models_diebold_mariano` with key params `model_id_a`, `model_id_b`, `metric`. `h` and `alpha` are missing, and the metric values that change the loss (`rmse`, `mse`, `mae`) are not named. Neither guide lists `list_skills` or `explain_partial_effects`. The textbook copy is the one to edit. The top-level `quickstart/` file is the drifted copy.

`textbook/textbook/sphinx/api/mcp.md` names governance as "Vintage backtests, Diebold-Mariano, MLflow, StorySet" and does not mention the yardstick `dm_test` path or `h`.

## New sections worth writing

**Ask the server for a partial-effect curve.** One section in chapter 44, after the SHAP paragraph. Outline: fit a workflow, call `explain_partial_effects` with one predictor, and read `y_effect` down the grid. Say that a GAM fit returns `gam_smooth` and every other fit returns `pdp`. The check used here was the 40-row linear regression above, `grid_resolution=20`.

**Find the in-repo skills.** A short subsection, still in chapter 44, next to the sentence about `py_skills_ai`. Outline: `list_skills()` for the catalogue, `list_skills(name="vintage_pit_safety")` for the text. Say the tool will not run `fit_forecast` or `recipe_tune`. SW7 owns those runners. The interface they should keep stable is `list_items()` (a list of dicts with `kind`, `name`, `path`) and `load_skill(name)` (a dict with `name`, `frontmatter`, `body`).

## Figures that would help

Chapter 44's tool map (`textbook/textbook/images/ch44_mcp_tool_map.png`) labels interpretation as 1 tool and the total as 112. Redraw it with interpretation at 2, metadata at 12, and the total at 114. A second small figure can be the PDP table from the linear example: `x1` on the horizontal axis, `y_effect` on the vertical, 20 points, method `pdp`.

## Names that stay off the server

These public names have no reference in `py_mcp` outside `tools/optimize.py` and `tools/sensitivity.py`. A host reaches the package through the tool named in parentheses, or not at all.

`py_backtest` (reached through `run_vintage_backtest`, which constructs `VintageCV` and returns a fold RMSE table): `BacktestResults`, `BacktestResultsGrouped`, `VintageRSplit`, `VintageSplit`, `vintage_cv`, `create_vintage_data`, `final_revision_metrics`, `get_latest_vintage_data`, `select_vintage`, `validate_vintage_data`, and the `plot_*` helpers (`plot_accuracy_over_time`, `plot_confidence_intervals`, `plot_forecast_vs_actual`, `plot_horizon_comparison`, `plot_horizon_error_timeline`, `plot_horizon_model_comparison`, `plot_model_comparison_matrix`, `plot_residual_diagnostics`, `plot_revision_impact`, `plot_vintage_cv_folds`, `plot_vintage_drift`). The fold table is intentional. It uses `future_predictors="first_release"` so the RMSE stays numeric. Degradation, horizon curves, and `BacktestResults.diebold_mariano_test` stay library calls.

`py_story` (reached through `generate_model_story`, `generate_storyset`, `variable_report`): `FeatureNarrator`, `ModelNarrator`, `variable_reports`.

`py_interpret` (reached through `explain_with_shap` and `explain_partial_effects`): `ShapEngine`, `explain_hybrid`, `is_hybrid_fit`, `summary_plot`, `waterfall_plot`, `force_plot`, `dependence_plot`, `temporal_plot`, `extract_rules`, `active_predictors`, `num_trees`, `rect_split_to_expr`, `combine_rule_elements`, `rule_expression`, `num_ensemble_members`. The SHAP tool already returns a table and an optional bar chart. It does not draw the four shap plots.

`py_visualize` (reached through `get_plot` and `plot_grouped_forecast_summary`): `create_dashboard`, `run_dashboard`, `plot_forecast_multi`, `plot_quantile_scatter`, `plot_tune_results`, `plot_decomposition`, `plot_forecast_components`, `plot_correlation`, `plot_correlation_pairs`, `plot_panel_eda`, `plot_panel_acf`, `plot_series_with_events`, `plot_lag_coverage`, `plot_cv_splits`, `plot_rec`, `plot_rroc`, `plot_halfnormal`, `plot_pr`, `plot_gain`, `plot_lift`, `plot_ecdf_residuals`, `plot_influence`, `plot_prediction`, `plot_residual_lag1`, `plot_residual_boxplot`, `plot_residual_density`. `get_plot` already calls `plot_forecast`, `plot_residuals`, `plot_acf`, `plot_pacf`, `plot_model_comparison`, and `chart_fact_sheet`.

`py_signals` (reached through `run_signal_workflow`): `AlignmentError`, `AssessmentResult`, `Cohort`, `CohortCollection`, `ConfigurationError`, `DivergencePanel`, `ForwardCurve`, `InsufficientDataError`, `SignalAssessor`, `TradeAction`, `TradeResult`, `VintagedForecast`, `assess_signal`, `assess_signal_evolution`, `default_trade_params`, `random_entry_baseline`, `simulate_trades`, `split_as_of_dates`.

`py_skills_ai` (reached through `list_skills`): `run_evals`, `run_hook`, `run_workflow`. Running them would fit models or apply a hook. That stays with SW7.
