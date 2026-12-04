# Audit 04: Advanced Features and Package Integration

**Auditor:** feature-auditor
**Date:** 2026-02-20
**Scope:** Dashboard coverage of advanced library features (Phases 9-11 and prior)

---

## Feature Coverage Matrix

| # | Feature | Backend Route | Frontend UI | Library Status | Dashboard Status | Gap Description |
|---|---------|--------------|-------------|----------------|------------------|-----------------|
| 1 | **Conformal Prediction** | `conformal.py` - 4 endpoints: `/methods`, `/predict`, `/compare`, `/coverage/{id}` | API client (`api/conformal.ts`), store (`conformalConfig`), ConformalConfigPanel in AdvancedConfigSection, CodeExport integration, i18n (en/es) | COMPLETE: 5 methods (split, cv+, jackknife+, enbpi, auto), 50 tests passing | **COMPLETE** | All 5 methods exposed; UI toggle + alpha + method selector; passed to execution config; code export includes conformal snippet |
| 2 | **Backtesting** | `backtest.py` - 7 endpoints: `/vintage-cv`, `/run`, `/results/{id}`, `/drift-analysis/{id}`, `/visualize/{id}/{type}`, `/list`, `/delete/{id}` | API client (`api/backtest.ts`) with full endpoint coverage | COMPLETE: VintageCV, BacktestResults, 4 viz types | **PARTIAL** | Backend has VintageCV + drift + 4 viz types. API client exists. BUT: (a) `/run` endpoint has `TODO: Actual backtest execution would happen here` -- marks as "pending" only; (b) drift analysis returns mock data; (c) visualization returns mock data; (d) `vintage_info` fields `lead_time`/`test_window_span`/`forecast_horizon` from library NOT exposed; (e) NO dedicated frontend page/tab for backtesting -- API client exists but no UI components consume it |
| 3 | **SHAP Interpretability** | `interpret.py` - 6 endpoints: `/shap/summary`, `/shap/force`, `/shap/waterfall`, `/shap/interactions`, `/shap/temporal`, `/shap/dependence` | API client (`api/interpret.ts`) with full endpoint coverage | COMPLETE: explain(), explain_plot(), explain_interactions(), per-group SHAP | **PARTIAL** | Backend exposes summary, force, waterfall, interactions, temporal, dependence. API client wired up. BUT: (a) All endpoints read from pre-stored `results["shap_values"]` JSON rather than calling `explain()` live; (b) per-group SHAP filtering by `group` param exists but relies on results having pre-computed per-group values; (c) NO dedicated frontend UI page/tab -- API client exists but no SHAP visualization components consume it; (d) `explain_plot()` (Plotly figure generation) not exposed -- backend returns raw data only |
| 4 | **Model Stacking** | `stacks.py` - 6 endpoints: `/create`, `/fit`, `/fit`, `/predict`, `/weights/{id}`, `/list`, `/delete/{id}` | API client (`api/stacks.ts`) with full endpoint coverage | PARTIAL: `predict()` NOT yet implemented in py_stacks | **PARTIAL** | Backend routes exist for create/fit/predict/weights. Frontend **Stacking sub-tab is mounted by default** on Model Comparison (hide with `VITE_ENABLE_STACKING=0`). Remaining gaps: (a) `/predict` may still mock if library predict incomplete; (b) Library `py_stacks.predict()` completeness |
| 5 | **Story/Reporting** | `story.py` - 9 endpoints: `/create`, `/{id}/summary`, `/{id}/features`, `/{id}/relationships`, `/{id}/interactions`, `/compare`, `/list`, `/delete/{id}`, `/{id}/export/{format}` | API client (`api/story.ts`) with full endpoint coverage | COMPLETE: ModelStory, StorySet, HTML/PDF/PPTX export | **PARTIAL** | Backend has ModelStory (create, summary, features, relationships, interactions), StorySet (compare), export to html/pdf/pptx/json. BUT: (a) All detail endpoints return MOCK DATA (summary, features, relationships, interactions all hardcoded); (b) `/create` stores config but does NOT actually run `ModelStory` analysis; (c) `/export` returns mock path, does NOT generate files; (d) NO dedicated frontend UI page/tab -- API client exists but no story visualization components consume it |
| 6 | **Hierarchical Reconciliation** | NONE | NONE | COMPLETE: py_reconcile exports HierarchySpec, BottomUp, TopDown, MinTrace, OptimalCombination, reconcile(), ReconciliationResults | **MISSING** | py_reconcile (Phase 11) has ZERO dashboard integration. No backend route, no API client, no frontend UI. The library provides 5 reconciliation methods + HierarchySpec + coherence verification. |
| 7 | **Forecast Method** | NONE | NONE | COMPLETE: `forecast()` on WorkflowFit/NestedWorkflowFit for h-step ahead forecasting with auto date generation | **MISSING** | `forecast()` (Phase 10) has ZERO dashboard integration. No backend route exposes h-step forecasting. No frontend form for horizon input. Users cannot generate forward forecasts through the dashboard. |
| 8 | **Quantile Regression** | NONE (only metric name alias exists) | NONE | COMPLETE: XGBoost/LightGBM/CatBoost quantile regression support (Phase 10) | **MISSING** | Quantile regression (Phase 10) has ZERO dashboard integration. No `quantile_alpha` parameter exposed on boost_tree model definition. No backend support for quantile objectives. The only reference is the `pinball_loss`/`quantile_loss` metric alias in metric_registry. |
| 9 | **Genetic Algorithm Selection** | Via `recipes.py` STEP_DEFINITIONS | Via `data/recipeSteps.ts` (step_select_genetic_algorithm definition) | COMPLETE: StepSelectGeneticAlgorithm with NSGA-II | **COMPLETE** | `step_select_genetic_algorithm` is fully defined in both backend (`recipes.py`) and frontend (`recipeSteps.ts`) with params: metric, maximize, top_n, population_size, generations, mutation_rate, crossover_rate, cv_folds, use_nsga2. Users can configure GA selection in the recipe builder. |
| 10 | **Formula Generation** | NONE | NONE | COMPLETE: `generate_formula_combinations()`, `leave_out_formula_vars()`, `generate_recipe_grid()`, `all_combinations()` in `py_workflowsets/formula_generator.py` | **MISSING** | Formula generation utilities (combination mode, positional mode, recipe grid) have ZERO dashboard integration. No backend route, no frontend UI. Users must manually write formulas. This is a significant workflow builder gap. |
| 11 | **Parallel Processing (n_jobs)** | `workflow.py` ExecutionConfig has `n_jobs: int = 4` | Store: `parallelWorkers` in WorkflowSetConfig; Hook: `useWorkflowExecution` maps `workflowSetConfig.parallelWorkers` to `execution.n_jobs` | COMPLETE: n_jobs on all fit methods | **PARTIAL** | n_jobs is wired through the execution pipeline. Store default is `parallelWorkers: 1`. Hook sends it as `n_jobs`. BUT: (a) The hardcoded `n_jobs: 4` in `workflowExecutionService.ts` OVERRIDES the store value (service ignores parallelWorkers, always sends 4); (b) No visible UI control for users to set parallelWorkers in the workflow builder (store property exists but no input widget renders it) |

---

## Additional Missing Features Not in Scope But Noteworthy

| Feature | Library Status | Dashboard Status |
|---------|---------------|-----------------|
| **New TS Models (Phase 10)**: tbats_reg, theta_reg, croston_reg | COMPLETE (statsforecast engines) | **MISSING** from model definitions in both `models.py` and `modelDefinitions.ts` |
| **Missing Model Definitions**: varmax_reg, bag_tree, gen_additive_mod, pls, mars, rule_fit, manual_reg, window_reg, panel_reg, seasonal_reg, hybrid_model, neural_prophet_reg | COMPLETE in py_parsnip (40 total) | **MISSING** - only 20 of 36 models exposed in dashboard `models.py` |
| **CRPS metric** | COMPLETE in py_yardstick | Listed in metric_registry.py but cannot be used without quantile regression support |
| **Regime Detection** (StepDetectRegime) | COMPLETE (ruptures) | **MISSING** from recipe step definitions |
| **Expanding/Stationary/Cointegration steps** | COMPLETE in py_recipes | **MISSING** from recipe step definitions |
| **Ensemble Selection steps** (StepSelectEnsemble, StepSelectConsensusBoruta, etc.) | COMPLETE in py_recipes | **MISSING** from recipe step definitions |
| **sarimax_reg deprecation** | Deprecated in favor of arima_reg | Still listed in dashboard `models.py` with NO deprecation warning |

---

## Prioritized Gap List

### Critical (Core functionality missing)

1. **Forecast Method (forecast()) -- MISSING**: The most basic forecasting operation -- generating h-step ahead predictions -- has no dashboard path. This is the primary use case for time series users. Needs: backend route, horizon input, date generation display, frontend tab.

2. **Backtest Execution -- STUB**: The `/run` endpoint is a stub that never actually executes backtests. Users see "pending" forever. The drift analysis and visualization endpoints return mock data. This makes the entire backtest feature non-functional.

3. **Story Analysis -- STUB**: All story detail endpoints return hardcoded mock data. The `/create` endpoint stores config but never runs `ModelStory`. Export generates no files. The feature appears functional in the API spec but delivers no real results.

### High (Significant gaps in advanced features)

4. **Hierarchical Reconciliation (py_reconcile) -- MISSING**: A complete Phase 11 package with no dashboard integration whatsoever. Critical for hierarchical forecasting workflows.

5. **Quantile Regression -- MISSING**: Phase 10 feature fully implemented in XGBoost/LightGBM/CatBoost engines but invisible in dashboard. No `quantile_alpha` parameter, no quantile objective option.

6. **Formula Generation -- MISSING**: Powerful programmatic formula generation (`generate_formula_combinations`, positional mode, recipe grid) has no dashboard equivalent. Users are limited to manually typing formulas.

7. **SHAP UI Components -- MISSING**: Backend returns SHAP data but no frontend components exist to render summary plots, waterfall charts, force plots, dependence plots, or temporal SHAP. API clients are wired but unused.

8. **16 Missing Models in Dashboard**: Only 20 of 40 library models are exposed. Missing: tbats_reg, theta_reg, croston_reg (Phase 10), varmax_reg, bag_tree, gen_additive_mod, pls, mars, rule_fit, manual_reg, window_reg, panel_reg, seasonal_reg, hybrid_model, neural_prophet_reg, poisson_reg.

### Medium (Partial implementations need completion)

9. **n_jobs UI Control -- PARTIAL**: Store has `parallelWorkers` but `workflowExecutionService.ts` hardcodes `n_jobs: 4`, ignoring the store value. No visible slider/input for users to control parallelism.

10. **Backtest vintage_info Fields -- PARTIAL**: Library provides `lead_time`, `test_window_span`, `forecast_horizon` per fold but backend VintageSplitInfo doesn't expose them.

11. **Stacks Prediction -- PARTIAL**: Backend `/predict` endpoint returns mock predictions because py_stacks.predict() is not yet implemented in the library. Dashboard should at minimum disable the predict button or show a "coming soon" notice.

12. **sarimax_reg Deprecation Warning -- MISSING**: `sarimax_reg` is deprecated in the library in favor of `arima_reg` but dashboard still lists it without any deprecation notice.

### Low (Polish items)

13. **Missing Recipe Steps in Dashboard**: ~30+ steps not exposed (expanding, stationary, cointegration, ensemble selection, regime detection, Granger, etc.)

14. **Backtest/Stacks/Story Frontend Tabs -- MISSING**: API clients exist for all three but no UI tab/page renders their data. These are "API-only" features with no user-facing interface.

15. **Conformal Results Visualization -- PARTIAL**: Conformal config UI exists but no post-execution visualization of intervals, coverage diagnostics, or method comparison charts.
