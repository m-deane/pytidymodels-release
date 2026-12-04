# Review Report: Chapters 24-32 (py-tidymodels Extras)

Review completed against source code. All fixes applied directly to chapter files.

---

## Summary

| Chapter | Issues Found | Fixed |
|---------|:---:|:---:|
| 24 — Panel Data | 2 | 2 |
| 25 — Feature Selection | 3 | 3 |
| 26 — Causal Inference | 0 | — |
| 27 — Model Storytelling | 3 | 3 |
| 28 — Vintage Backtesting | 1 | 1 |
| 29 — MLflow | 2 | 2 |
| 30 — Visualizations | 1 | 1 |
| 31 — Financial TS | 2 | 2 |
| 32 — Production Workflows | 3 | 3 |

---

## Chapter 24 — Panel Data and Nested Modeling

**Warnings (fixed)**

1. **Wrong parameter name in `NestedWorkflowFit.forecast()`.**
   - Chapter used `forecast(h=12, date_column="date")`.
   - Actual signature: `forecast(horizon: int, ...)` — no `date_column` parameter.
   - Fixed to: `nested_fit.forecast(horizon=12)`.

2. **`WorkflowSet.from_cross()` called with positional args.**
   - Chapter used `WorkflowSet.from_cross(formulas, models)` (positional).
   - The first parameter is named `preproc=`, not a positional-only argument.
   - Fixed to: `WorkflowSet.from_cross(preproc=formulas, models=models)` throughout.

**Verified correct**
- `Workflow.fit_nested()` signature including `per_group_prep`, `min_group_size`, `n_jobs`, `verbose`.
- `NestedWorkflowFit` methods: `predict()`, `evaluate()`, `extract_outputs()`, `get_feature_comparison()`, `conformal_predict()`, `explain()`, `reconcile()`.
- `panel_reg()` constructor parameters and `set_args(slope_var=...)`.
- `WorkflowSet.fit_nested()` defaults to `per_group_prep=False`.

---

## Chapter 25 — Advanced Feature Selection

**Critical (fixed)**

1. **`StepSelectEnsemble` constructor uses wrong parameter names.**
   - Chapter used `voting="hard"` and `threshold=2`.
   - Actual API: `aggregation="voting"` and `min_votes=2`. Available methods for the `methods` list are internal names (`"lasso"`, `"rf_importance"`, `"mutual_info"`, etc.), not recipe step names.
   - Fixed to use correct parameter names and available method strings.

2. **`StepSelectAggregator` uses `selectors=` with string names.**
   - Chapter passed `selectors=["step_vif", "step_boruta", "step_select_shap"]`.
   - Actual API: `steps=` (a list of already-prepared step objects, not string names). The parameter is named `steps=`, not `selectors=`.
   - Fixed with a complete example showing how to prep individual steps first.

3. **`WorkflowSet.from_cross()` called with `preprocessors=`.**
   - Correct parameter name is `preproc=`.
   - Fixed.

**Verified correct**
- `step_vif()`, `step_pvalue()`, `step_boruta()`, `step_rfe()` all exist as recipe methods.
- `step_select_stepwise()` exists as recipe method.
- `step_select_granger()`, `step_select_pcmci()`, `step_select_varlingam()` exist.
- `step_select_genetic_algorithm()` signature including `use_nsga2=`, `nsga2_objectives=`.
- `StepSelectConsensusBoruta`, `StepSelectScreening`, `StepSelectRegimeAware` all exist.
- All ensemble classes importable from `py_recipes.steps.ensemble_selection`.

---

## Chapter 26 — Causal Inference

No code errors found.

**Verified correct**
- `py_causal` exports: `TLearner`, `SLearner`, `XLearner`, `CausalEstimate`, `estimate_ate`, `estimate_cate`, `balance_check`, `overlap_check`, `refutation_test`, `plot_cate_distribution`, `plot_treatment_balance`, `plot_propensity_overlap`.
- `causal_forest()` in `py_parsnip.models.causal_forest`.
- `extract_outputs()` returns `ate`, `cate_std`, `cate_min`, `cate_max`, `n_obs` in stats DataFrame.
- Only `type="numeric"` supported for causal forest predictions.

---

## Chapter 27 — Model Storytelling and Reporting

**Critical (fixed)**

1. **Wrong import path for `boost_tree`.**
   - Chapter used `from py_parsnip import boost_tree`.
   - Correct: `from py_parsnip.models.boost_tree import boost_tree`.
   - Fixed, and consistently applied all module-level imports.

2. **`spec.fit(train_data, formula)` pattern used in code sections.**
   - `ModelSpec.fit()` is a valid raw path but the standard workflow-based path is `workflow().add_formula(...).add_model(...).fit(train)`.
   - Fixed to use the workflow pattern for consistency and correctness with the broader ecosystem.

3. **Same wrong import pattern in `27.10` practical example.**
   - Fixed all imports to use fully-qualified module paths.

**Verified correct**
- `ModelStory(fit, data, target_col, causal_graph=None, domain_knowledge=None)` constructor.
- `analyze_importance()`, `analyze_relationships()`, `distinguish_causal_predictive()`, `analyze_interactions()`, `generate_executive_summary()`, `generate_feature_stories()`, `get_analysis_summary()`, `plot_importance()`, `plot_relationships()`, `create_dashboard()`, `export_report()` all exist.
- `StorySet(workflow_set_results=..., data=..., target_col=...)` constructor.
- `generate_all_stories()`, `compare_importance()`, `identify_stable_features()`, `generate_consensus_story()`, `compare_relationships()` all exist.

---

## Chapter 28 — Vintage Backtesting

**Warning (fixed)**

1. **Wrong import style for parsnip models.**
   - Chapter used `from py_parsnip import linear_reg, boost_tree, arima_reg`.
   - These are not re-exported from `py_parsnip.__init__`. Correct imports use full module paths.
   - Also fixed `from py_workflows import Workflow` and `from py_workflowsets import WorkflowSet`.

**Verified correct**
- `VintageCV(data, as_of_col, date_col, initial, assess, skip, lag, vintage_selection, slice_limit)` constructor.
- `BacktestResults` methods: `collect_metrics()`, `rank_results()`, `extract_best_workflow()`, `analyze_forecast_horizon()`, `analyze_vintage_drift()`, `compare_vintage_vs_final()`, `detect_revision_outliers()`, `test_model_significance()`, `detect_performance_degradation()`, `analyze_coverage()`, `compute_confidence_intervals()`, `collect_predictions()`.
- All 11 visualization functions exist in `py_backtest/visualizations/backtest_plots.py`.
- `create_vintage_data()`, `validate_vintage_data()`, `select_vintage()`, `get_latest_vintage_data()` all exist in `py_backtest/vintage_utils.py`.
- `WorkflowSet.fit_backtests()` exists at line 765 in workflowset.py.

---

## Chapter 29 — Experiment Tracking with MLflow

**Warnings (fixed)**

1. **Wrong import style for parsnip models.**
   - `from py_parsnip import linear_reg, boost_tree` changed to full module paths.

2. **`spec.fit(train, formula)` pattern in practical example.**
   - Changed to `workflow().add_formula(formula).add_model(spec).fit(train)` for correctness.

**Verified correct**
- `save_model()`, `load_model()` in `py_mlflow/flavor.py`.
- `register_model()`, `get_latest_model()`, `transition_model_stage()`, `compare_model_versions()`, `list_registered_models()`, `delete_model_version()`, `delete_registered_model()` in `py_mlflow/registry.py`.
- `ModelCard.from_model_fit()`, `from_workflow_fit()`, `add_section()`, `to_markdown()`, `to_html()`, `save()`, `log_to_mlflow()` in `py_mlflow/model_card.py`.
- `log_prediction_batch()`, `detect_data_drift()`, `monitor_model_performance()` in `py_mlflow/monitoring.py`.
- `create_deployment_artifact()`, `validate_deployment()`, `export_for_serving()` in `py_mlflow/deployment.py`.

---

## Chapter 30 — Interactive Visualizations and Dashboards

**Warning (fixed)**

1. **Wrong attribute path for accessing fitted preprocessor.**
   - Chapter used `fit.workflow.preprocessor.bake(train_data)`.
   - `WorkflowFit` stores the fitted preprocessor in `fit.pre`, not `fit.workflow.preprocessor` (which is the unfitted Recipe). The attribute `WorkflowFit.pre` is a `PreparedRecipe` with a `.bake()` method.
   - Fixed to: `fit.pre.bake(train_data)`.

**Verified correct**
- All 11 `py_visualize` functions exist and are correctly documented.
- `create_dashboard()` and `run_dashboard()` in `py_visualize.dash`.
- Five themes: `"emerald_dark"`, `"corporate"`, `"academic"`, `"minimal"`, `"dark"`.
- `apply_theme()`, `list_themes()`, `get_theme_colors()` in `py_visualize/themes.py`.
- `WorkflowFit` chaining `wf.fit(train).evaluate(test)` is valid — `evaluate()` returns `self`.

---

## Chapter 31 — Financial Time Series Analysis

**Critical (fixed)**

1. **`fit_nested()` called with `prop=` and `date_column=` parameters that do not exist.**
   - `Workflow.fit_nested()` signature: `fit_nested(data, group_col, per_group_prep, min_group_size, n_jobs, verbose)`.
   - The chapter passed `prop=0.8` and `date_column="date"` which are parameters of `initial_time_split()`, not `fit_nested()`.
   - Fixed by calling `initial_time_split()` first, then passing `split.training()` to `fit_nested()`.

2. **`nested_fit.evaluate()` called without arguments.**
   - `NestedWorkflowFit.evaluate()` requires `test_data` as a positional argument.
   - Fixed to: `nested_fit = nested_fit.evaluate(split.testing())` followed by `extract_outputs()`.

**Verified correct**
- `step_oscillators()`, `step_volatility()`, `step_trend()`, `step_risk()`, `step_detect_regime()` all exist as `Recipe` methods.
- Financial step parameters (`rsi_periods`, `macd_fast`, `macd_slow`, `group_col`, `handle_na`, `atr`, `bbands`, `adx`, `hurst`, `drawdown`) all verified in source.
- `step_detect_regime()` uses `ruptures` as optional dependency with `n_bkps` and `penalty` parameters.

---

## Chapter 32 — Production Workflows

**Warnings (fixed)**

1. **`WorkflowSet.from_cross()` called with `preprocessors=`.**
   - Correct parameter name is `preproc=`.
   - Fixed.

2. **`ranking.iloc[0]["workflow"]` — no `workflow` column in `rank_results()` output.**
   - `rank_results()` returns a DataFrame with `wflow_id`, `preprocessor`, `model` columns (no `workflow` column).
   - Fixed to: retrieve workflow by ID via `wf_set.workflows[best_wf_id]`.

3. **Quantile regression example omitted the `set_args(quantile=...)` call.**
   - The chapter showed two `boost_tree()` models but did not set the `quantile` parameter, making both models identical median regressors.
   - Fixed to explicitly call `.set_args(quantile=0.10)` and `.set_args(quantile=0.90)` and show the full workflow fitting.

**Verified correct**
- `n_jobs` parameter on all listed fit methods (confirmed in workflowset.py).
- `initial_time_split()`, `time_series_cv()` `target` and `drop_na_target` parameters.
- `generate_formula_combinations()` and `leave_out_formula_vars()` in `py_workflowsets/formula_generator.py`.
- `generate_recipe_grid()` and `all_combinations()` in `py_workflowsets/recipe_generator.py`.
- Conformal prediction methods: `"split"`, `"cv+"`, `"jackknife+"`, `"enbpi"`, `"auto"`.
- `mold()` populates `extras["dropped_nan_indices"]`.

---

## Format and Style

All 9 chapters follow consistent format:
- Learning Objectives section at top
- Numbered sections with subsections
- "py-tidymodels Extra" callout boxes used appropriately (not "Coming from R?")
- Summary section
- Exercises section (4-5 exercises per chapter)

No format or style issues found.
