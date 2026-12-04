# AUDIT 06: Frontend Components & UI Feature Completeness

**Auditor:** frontend-ui-auditor
**Date:** 2026-02-20
**Scope:** All files under `react-dashboard/frontend/src/`

---

## 1. Data Definitions Audit

### 1.1 Model Definitions (`src/data/modelDefinitions.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Model Definitions | null_model | complete | -- |
| Model Definitions | naive_reg | complete | -- |
| Model Definitions | linear_reg | complete | Has sklearn, statsmodels, glmnet engines |
| Model Definitions | poisson_reg | complete | -- |
| Model Definitions | gen_additive_mod | complete | pygam engine |
| Model Definitions | decision_tree | complete | -- |
| Model Definitions | rand_forest | complete | -- |
| Model Definitions | bag_tree | complete | -- |
| Model Definitions | boost_tree | complete | XGBoost, LightGBM, CatBoost engines present |
| Model Definitions | svm_rbf | complete | -- |
| Model Definitions | svm_poly | complete | -- |
| Model Definitions | svm_linear | complete | -- |
| Model Definitions | nearest_neighbor | complete | -- |
| Model Definitions | mars | complete | -- |
| Model Definitions | mlp | complete | -- |
| Model Definitions | arima_reg | complete | statsmodels + auto_arima engines |
| Model Definitions | sarimax_reg | stale | Listed as active model but DEPRECATED in library; should show deprecation warning and recommend arima_reg |
| Model Definitions | prophet_reg | complete | -- |
| Model Definitions | exp_smoothing | complete | -- |
| Model Definitions | seasonal_reg | complete | -- |
| Model Definitions | varmax_reg | complete | -- |
| Model Definitions | arima_boost | complete | -- |
| Model Definitions | prophet_boost | complete | -- |
| Model Definitions | hybrid_model | complete | -- |
| Model Definitions | recursive_reg | complete | -- |
| Model Definitions | window_reg | complete | -- |
| Model Definitions | manual_reg | complete | -- |
| Model Definitions | rule_fit | complete | -- |
| Model Definitions | pls | complete | -- |
| Model Definitions | poisson_bayes | complete | -- |
| Model Definitions | logistic_bayes | complete | -- |
| Model Definitions | neural_prophet_reg | **missing** | Model exists in library (Phase 7+) but not in frontend definitions |
| Model Definitions | panel_reg | **missing** | Model exists in library (fixed/random effects, random slopes) but not in frontend definitions |
| Model Definitions | tbats_reg | **missing** | Model exists in library (Phase 10, statsforecast engine) but not in frontend definitions |
| Model Definitions | theta_reg | **missing** | Model exists in library (Phase 10, statsforecast engine) but not in frontend definitions |
| Model Definitions | croston_reg | **missing** | Model exists in library (Phase 10, statsforecast engine) but not in frontend definitions |
| Model Definitions | Quantile regression params | **missing** | boost_tree has quantile regression support in XGBoost/LightGBM/CatBoost engines but no `objective` or `quantile` param exposed in UI |
| Model Definitions | Engine count accuracy | stale | File header says "32+" models; actual library has 40 models / 43 engines. UI defines 30 models |

**Summary:** 30 of 40 models defined. Missing 5 models (neural_prophet_reg, panel_reg, tbats_reg, theta_reg, croston_reg) + sarimax_reg should show deprecation.

### 1.2 Recipe Step Definitions (`src/data/recipeSteps.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Steps | Imputation (6 steps) | complete | mean, median, mode, knn, bag, linear |
| Steps | step_impute_roll | **missing** | Exists in library but not in frontend |
| Steps | Normalization (8 steps) | complete | normalize, center, scale, range, log, sqrt, boxcox, yeojohnson |
| Steps | Encoding (5 steps) | complete | dummy, one_hot, ordinal, target, bin |
| Steps | step_integer (integer encoding) | **missing** | Library has step_integer but frontend only has step_ordinal |
| Steps | step_other (pool infrequent) | **missing** | Library has step_other but frontend does not |
| Steps | step_novel | **missing** | Library has step_novel for novel factor levels |
| Steps | step_unknown | **missing** | Library has step_unknown |
| Steps | step_indicate_na | **missing** | Library has step_indicate_na |
| Steps | Feature Engineering (6 steps) | complete | poly, interact, ratio, spline, bs, harmonic |
| Steps | Dimension Reduction (4 steps) | complete | PCA, ICA, Kernel PCA, PLS |
| Steps | Time Series (11 steps) | complete | lag, lead, diff, pct_change, rolling, ewm, expanding, date, holiday, fourier, ts_signature |
| Steps | step_stationary | **missing** | Library has step_stationary |
| Steps | step_cointegration | **missing** | Library has step_cointegration |
| Steps | step_seasonal | **missing** | Library has step_seasonal |
| Steps | Feature Selection (15 steps) | partial | Has zv, nzv, corr, lincomb, filter_missing, vif, pvalue, shap, permutation, boruta, rfe, genetic, anova, rf_importance, mutual_info |
| Steps | step_select_ensemble | **missing** | Library has StepSelectEnsemble (voting, Borda, rank aggregation) |
| Steps | step_select_consensus_boruta | **missing** | Library has StepSelectConsensusBoruta |
| Steps | step_select_monotonic | **missing** | Library has StepSelectMonotonic |
| Steps | step_select_screening | **missing** | Library has StepSelectScreening (two-stage) |
| Steps | step_select_regime_aware | **missing** | Library has StepSelectRegimeAware |
| Steps | step_select_aggregator | **missing** | Library has StepSelectAggregator (meta-selector) |
| Steps | Causal Selection (2 steps) | partial | Has PCMCI, VARLiNGAM |
| Steps | step_select_granger | **missing** | Library has Granger causal selection (bidirectional, instantaneous) |
| Steps | Financial (5 steps) | complete | trend, volatility, oscillators, risk, fractional_diff |
| Steps | Row Operations (6 steps) | complete | naomit, sample, filter, slice, arrange, shuffle |
| Steps | step_rm | **missing** | Library has step_rm for removing columns |
| Steps | step_detect_regime | **missing** | Library has StepDetectRegime (changepoint detection via ruptures) |

**Summary:** ~72 steps defined out of 119 in library. Missing ~15 specific named steps plus many variants. The gap is significant for advanced selection and causal steps.

### 1.3 Metrics Definitions (`src/data/metricsDefinitions.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Regression Metrics | rmse | complete | -- |
| Regression Metrics | mae | complete | -- |
| Regression Metrics | mape | complete | -- |
| Regression Metrics | smape | complete | -- |
| Regression Metrics | rsq | complete | -- |
| Regression Metrics | rsq_adj | complete | -- |
| Regression Metrics | rse | complete | -- |
| Regression Metrics | mase | **missing** | Library has MASE metric but not in metricsDefinitions.ts (only in technicalDefinitions.ts) |
| Regression Metrics | mda | **missing** | Library has MDA metric but not in metricsDefinitions.ts (only in technicalDefinitions.ts) |
| Regression Metrics | rsq_trad | **missing** | Library has R-squared traditional |
| Regression Metrics | crps | **missing** | Library has CRPS (Continuous Ranked Probability Score) for probabilistic forecasts |
| Regression Metrics | pinball_loss | **missing** | Library has pinball_loss for quantile regression |
| Classification Metrics | 10 metrics | complete | accuracy, precision, recall, f1, specificity, balanced_accuracy, mcc, roc_auc, log_loss, brier_score |
| Diagnostics | durbin_watson | complete | In technicalDefinitions.ts |
| Diagnostics | ljung_box | complete | In technicalDefinitions.ts |
| Diagnostics | shapiro_wilk | complete | In technicalDefinitions.ts |
| Diagnostics | adf_test | **missing** | Library has ADF test but not in frontend |

**Summary:** 17 metrics defined, library has 22 predictive + 4 diagnostic tests. Missing 5 metrics (mase, mda, rsq_trad, crps, pinball_loss) and 1 diagnostic (adf_test) from selectable metrics list.

### 1.4 CV Definitions (`src/data/cvDefinitions.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Standard CV | vfold_cv | complete | -- |
| Standard CV | loo_cv | complete | -- |
| Standard CV | mc_cv | complete | -- |
| Standard CV | bootstrap | complete | -- |
| Time Series CV | initial_time_split | complete | -- |
| Time Series CV | sliding_window | complete | -- |
| Time Series CV | time_series_cv (rolling origin) | complete | -- |
| Grouped CV | group_vfold_cv | complete | -- |
| Grouped CV | nested_cv (per-group TS CV) | complete | -- |
| Grouped CV | global_cv | complete | -- |
| Time Series CV | time_series_nested_cv | partial | Mapped as "nested_cv" -- same concept but naming differs from library |

**Summary:** CV definitions are well-aligned. All major methods covered.

### 1.5 Workflow Templates (`src/data/workflowTemplates.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Templates | Beginner templates | complete | linear_reg, decision_tree |
| Templates | Time series templates | complete | ARIMA, Prophet, lag+XGBoost |
| Templates | ML templates | complete | Random Forest, gradient boosting comparison |
| Templates | Advanced templates | complete | Full comparison (5 models), hybrid |
| Templates | Nested/Global templates | **missing** | No template demonstrates per-group or global modeling workflows |
| Templates | Bayesian template | **missing** | No template demonstrates Bayesian modeling |
| Templates | Financial template | **missing** | No template demonstrates financial indicator steps |
| Templates | Conformal template | **missing** | No template with conformal prediction enabled |

**Summary:** 8 templates covering basics well. Missing specialized templates for grouped modeling, Bayesian, financial, and conformal workflows.

### 1.6 Technical Definitions (`src/data/technicalDefinitions.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Metric tooltips | Regression metrics | complete | rmse, mae, mape, smape, rsq, adj_rsq, mda, mase all defined |
| Diagnostic tooltips | 4 diagnostics | complete | durbin_watson, ljung_box, shapiro_wilk, breusch_pagan |
| Coefficient tooltips | 7 terms | complete | coefficient, std_error, p_value, vif, t_stat, z_stat, conf_interval |
| Model terms | 7 terms | complete | cross_validation, time_series_cv, train_test_split, hyperparameter, tuning, regularization, conformal_prediction |
| Fit mode terms | 3 modes | complete | standard, nested, global |

**Summary:** Technical definitions comprehensive for tooltips and help content.

---

## 2. Workflow Builder Audit

### 2.1 UnifiedWorkflowBuilder (`src/features/workflow/UnifiedWorkflowBuilder.tsx`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Builder | 4-section layout (Data, Recipe, Model, Execute) | complete | -- |
| Builder | Template gallery with 8 templates | complete | -- |
| Builder | Code export (Python code generation) | complete | CodeExport component included |
| Builder | Result export (CSV/JSON/Parquet) | complete | ResultExport component included |
| Builder | Workflow history | complete | WorkflowHistoryPanel included |
| Builder | Advanced config (tuning, CV, conformal) | complete | AdvancedConfigSection included |
| Builder | Train/test split panel | complete | TrainTestSplitPanel included |
| Builder | Tuning config panel | complete | TuningConfigPanel included |
| Builder | Sticky section navigation | complete | -- |
| Builder | Formula builder with dot notation | partial | Formula uses simple string input; no visual formula builder with I() transform picker or dot notation helper |
| Builder | Multiple recipes support | complete | Can add/remove multiple recipes |
| Builder | Multiple models support | complete | Can add/remove multiple models |
| Builder | Cross/Individual workflow mode | complete | WorkflowSetConfig supports both |
| Builder | Nested/Global fit mode selection | complete | fitMode in WorkflowSetConfig |

### 2.2 ModelBuilderSection (`src/features/workflow/ModelBuilderSection.tsx`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Model Builder | Model selection by category | partial | Standalone component defines its own limited model list (4 categories, ~10 models) rather than using the full MODEL_CATEGORIES from modelDefinitions.ts |
| Model Builder | Engine selection | partial | Hardcoded R-style engine names (lm, ranger, rpart) instead of Python names (sklearn, statsmodels) |
| Model Builder | Parameter editing | partial | Basic parameter editing but limited to hardcoded params |
| Model Builder | Tune toggle per param | complete | -- |
| Model Builder | Param descriptions & ranges | **missing** | No description tooltips or valid range display |

**NOTE:** The ModelBuilderSection is a standalone/legacy component. The UnifiedWorkflowBuilder uses the full MODEL_CATEGORIES from modelDefinitions.ts and has its own inline model builder. The standalone ModelBuilderSection appears outdated.

### 2.3 RecipeBuilderSection (`src/features/workflow/RecipeBuilderSection.tsx`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Recipe Builder | Step palette by category | partial | Standalone component defines its own limited step list (5 categories, ~20 steps) rather than using STEP_CATEGORIES from recipeSteps.ts |
| Recipe Builder | Drag-and-drop step ordering | partial | GripVertical icon present but actual DnD may not be wired |
| Recipe Builder | Step parameter editing | partial | selectedStep state but limited params UI |
| Recipe Builder | Column selector per step | **missing** | No column selection UI per step |
| Recipe Builder | Step enable/disable toggle | **missing** | No per-step toggle |
| Recipe Builder | Search/filter steps | complete | Search bar filters step palette |

**NOTE:** Same issue as ModelBuilderSection -- standalone component is outdated. The UnifiedWorkflowBuilder has its own inline recipe builder using the full STEP_CATEGORIES.

### 2.4 DataUploadSection (`src/features/workflow/DataUploadSection.tsx`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Data Upload | CSV file upload (drag & drop) | complete | -- |
| Data Upload | Parquet file support | partial | Extension check accepts .parquet but parsing may not handle it |
| Data Upload | Sample datasets | complete | Uses SAMPLE_DATASETS from csvParser |
| Data Upload | Data preview table | complete | DataTable with column info |
| Data Upload | Column role assignment (outcome, predictor, date, group, id, exclude) | complete | 6 roles available |
| Data Upload | Auto-detection of date columns | complete | -- |
| Data Upload | Column statistics | complete | dtype, unique count, sample values shown |
| Data Upload | Formula auto-update on outcome change | complete | Updates recipe formulas when outcome column set |
| Data Upload | Reset workflow on new data | complete | resetWorkflowForNewData function |
| Data Upload | Multiple file support | complete | Can upload multiple files |

### 2.5 WorkflowExecutionSection (`src/features/workflow/WorkflowExecutionSection.tsx`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Execution | Step-by-step progress display | complete | 6 steps: Load, Recipe, Split, Train, Evaluate, Report |
| Execution | Start/Pause/Reset controls | complete | -- |
| Execution | Per-step duration tracking | complete | -- |
| Execution | Overall progress bar | complete | -- |
| Execution | Error display | complete | Failed status with message |
| Execution | Real backend execution | partial | Component has simulated progress; real execution via executeWorkflow service exists separately |
| Execution | WebSocket progress updates | partial | workflowApi.ts has connectToProgress WebSocket but unclear if WorkflowExecutionSection uses it |
| Execution | Cancel running job | partial | cancelJob API exists; cancel button in UI exists but may not call API |

---

## 3. Dashboard Audit

### 3.1 Dashboard Tabs (`src/features/dashboard/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Navigation | 3 dashboard tabs | complete | Details, Comparison, Exploration |
| ModelDetailsTab | Single model deep dive | complete | Coefficients table, diagnostics, time series chart |
| ModelComparisonTabNew | Multi-model comparison | complete | Comprehensive comparison views |
| DataExplorationTab | Data exploration | complete | Feature charts, correlation, summary stats |

### 3.2 Model Comparison (`src/features/dashboard/model-comparison/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Comparison | FilterBar with cascading filters | complete | Workflows, groups, models, splits, years, months |
| Comparison | BestNPanel for top-N selection | complete | By any metric |
| Comparison | ModelSummaryTable | complete | All metrics, sortable, exportable |
| Comparison | ModelAnalysisSection | complete | Actual vs fitted, residuals, ACF/PACF, scatter, SHAP |
| Comparison | MetricsByAggregationSection | complete | Split, year, quarter, month, week, season aggregation |
| Comparison | CollapsiblePanel | complete | Reusable UI component |
| Comparison | helpers.ts | complete | Formatting, metric lookups |
| Comparison | Variable filter panel | complete | Include/exclude variables by name or pattern |
| Comparison | Model group filter | complete | Filter by model family (tree, boosted, arima, etc.) |
| Comparison | Conformal interval display | partial | ConformalConfig component exists under workflow; conf_lo/conf_hi columns in OutputRow type; but no dedicated conformal comparison view in dashboard |
| Comparison | Backtesting results display | **missing** | No dashboard tab or section for backtest results visualization despite full API client |
| Comparison | Stacking results display | **present (default ON)** | Stacking sub-tab on Model Comparison; opt out with `VITE_ENABLE_STACKING=0` |
| Comparison | Reconciliation results | **missing** | No UI for py_reconcile hierarchical reconciliation results |

### 3.3 Visualization Components (`src/components/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Charts | TimeSeriesChart | complete | Single-model time series with actuals/fitted/forecast |
| Charts | MultiModelTimeSeries | complete | Multi-model overlay |
| Charts | DiagnosticCharts | complete | Residual diagnostics |
| Charts | FeatureCharts | complete | Feature-level analysis |
| Charts | ACFPACFPlot | complete | Autocorrelation plots |
| Charts | MetricSlicerPanel | complete | Interactive metric range filters |
| Charts | MetricsByAggregationTable | complete | Metrics by time period |
| Charts | ChartFocusModal | complete | Full-screen chart view |
| Visualizations | ShapPlots | complete | SHAP summary, waterfall, force |
| Visualizations | PDPPlot | complete | Partial dependence plots |
| Visualizations | ALEPlot | complete | Accumulated local effects |
| Visualizations | ICEPlot | complete | Individual conditional expectation |
| Charts | Conformal interval overlay | partial | TimeSeriesChart may show conf_lo/conf_hi if present in data, but no dedicated conformal visualization |
| Charts | Forecast horizon comparison | **missing** | No chart for comparing forecast accuracy across horizons (1-step, 2-step, etc.) |
| Charts | Quantile regression fan chart | **missing** | No visualization for quantile predictions |

### 3.4 Dashboard Sub-Components (`src/components/dashboard/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Dashboard | QuickPresets | complete | Predefined filter configurations |
| Dashboard | QuickComparePanel | complete | Side-by-side model comparison |
| Dashboard | MetricSlicersPanel | complete | Multi-metric range sliders |
| Dashboard | ModelRankingPanel | complete | Weighted ranking with custom weights |
| Dashboard | CustomViewManager | complete | Save/load custom dashboard views |

---

## 4. Types Audit

### 4.1 TypeScript Types (`src/types/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Types | OutputRow (observation-level) | complete | date, actuals, fitted, forecast, residuals, split, conf_lo, conf_hi |
| Types | CoefficientRow (parameter-level) | complete | variable, coefficient, std_error, p_value, vif, conf intervals |
| Types | StatRow (model-level) | complete | metric, value, split |
| Types | ModelStats (aggregated) | complete | All train/test metrics, diagnostics, coefficient stats |
| Types | WorkflowResult | complete | Full result container with filterOptions |
| Types | ModelFilters | complete | Comprehensive filter state including variable filters |
| Types | Stacks types | complete | StackConfig, StackCreateRequest, weights, predictions |
| Types | Backtest types | complete | VintageCVConfig, BacktestResult, DriftAnalysis |
| Types | Story types | complete | StoryConfig, FeatureImportance, FeatureRelationship, ComparisonResult |
| Types | Interpret (SHAP) types | complete | ShapSummary, ForcePlot, Waterfall, Interactions, Temporal, Dependence |
| Types | Conformal types | complete | ConformalRequest, ConformalResult, ComparisonResult |
| Types | Export types | complete | ExportRequest, ReportRequest, ExportResult |
| Types | Reconciliation types | **missing** | No types for py_reconcile results (HierarchySpec, ReconciliationResults) |
| Types | Forecast types | **missing** | No types for forecast() method results (h-step ahead, date generation) |
| Types | Quantile regression types | **missing** | No types for quantile predictions |

### 4.2 Backend Schema Alignment

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Alignment | OutputRow columns | complete | Matches extract_outputs() format |
| Alignment | CoefficientRow columns | complete | Matches library output |
| Alignment | Metric names (metric/value) | complete | Correct naming per library |
| Alignment | Prediction column (.pred) | partial | Type uses "fitted" not ".pred" -- this is a frontend convention, acceptable |
| Alignment | Tuning methods | complete | grid, bayes, race_anova, race_win_loss, sim_anneal match library |
| Alignment | Fit modes | complete | standard, nested, global match library |

---

## 5. Store / State Audit

### 5.1 WorkflowStore (`src/store/workflowStore.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| State | File management | complete | Upload, select, remove files |
| State | Data configuration (column roles) | complete | 6 role types, date/outcome/group auto-assignment |
| State | Recipe management | complete | CRUD for recipes and steps, reorder support |
| State | Model management | complete | CRUD for models, per-param tune toggle |
| State | WorkflowSet config | complete | mode, fitMode, CV, tuning, metrics, parallelWorkers |
| State | CV config | complete | Method + params |
| State | Time series split config | complete | Comprehensive: explicit dates, CV params, window units |
| State | Conformal config | complete | method, alpha, symmetry |
| State | Metric weights | complete | Customizable per-metric weights |
| State | Execution status | complete | Full job lifecycle tracking |
| State | Workflow history | complete | Last 50 entries persisted |
| State | Persistence | complete | Zustand persist middleware with localStorage |
| State | Reset on new data | complete | resetWorkflowForNewData clears roles, steps, models |
| State | Tuning max iterations | complete | tuningMaxIterations for bayes/sim_anneal |
| State | Backtest config | **missing** | No backtest configuration in workflow store |
| State | Story config | **missing** | No story configuration in workflow store |
| State | Stacks config | **missing** | No stacking configuration in workflow store |
| State | Reconciliation config | **missing** | No reconciliation configuration in workflow store |

### 5.2 ResultsStore (`src/store/resultsStore.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| State | Results management | complete | Add, remove, clear, active result tracking |
| State | Model stats aggregation | complete | Comprehensive from outputs + stats + coefficients |
| State | Output filtering | complete | By workflow, group, model, split, year, month |
| State | Variable-based filtering | complete | Include/exclude by variable name, pattern, mode (ANY/ALL/EXACT) |
| State | Cascading filter options | complete | Smart dependent filter options |
| State | Model ranking | complete | Weighted multi-metric scoring |
| State | Metric slicer ranges | complete | Dynamic min/max computation |
| State | Period aggregation | complete | By split, year, quarter, month, week, season |
| State | Model group derivation | complete | Maps 35 model types to groups (includes tbats, theta, croston) |
| State | Persistence | complete | Persists activeResultId and filters, not results data |
| State | Backtest results | **missing** | No backtest result storage or filtering |
| State | Stack results | **missing** | No stack result storage |

### 5.3 Other Stores

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| NavigationStore | Main section + tab routing | complete | workflow/dashboard with sub-tabs |
| ThemeStore | Dark/light theme toggle | complete | Persisted, applied on load |
| OnboardingStore | Getting started wizard | complete | 6 steps, persisted completion state |

---

## 6. API Client Audit

### 6.1 Core Workflow API (`src/api/workflowApi.ts`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| API | Data upload (POST /data/upload) | complete | FormData multipart |
| API | Data preview | complete | -- |
| API | Sample datasets | complete | List + load |
| API | Workflow validation | complete | POST /workflow/validate |
| API | Runtime estimation | complete | POST /workflow/estimate |
| API | Workflow execution | complete | POST /workflow/run |
| API | Job status polling | complete | GET /workflow/status/{id} |
| API | Job cancellation | complete | DELETE /workflow/cancel/{id} |
| API | Results retrieval | complete | Outputs, coefficients, stats, summary |
| API | Filtered results | complete | Query params for model, group, split |
| API | WebSocket progress | complete | connectToProgress function |
| API | Health check | complete | -- |
| API | Retry logic | complete | fetchWithRetry utility |
| API | Recipe routes | **missing** | No API client for POST /recipes/list-steps or recipe-related endpoints |
| API | Forecast route | **missing** | No API client for forecast() method (h-step ahead forecasting) |

### 6.2 Advanced Feature APIs (`src/api/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| API | Backtest (7 endpoints) | complete | create, run, results, drift, visualize, list, delete |
| API | Conformal (4 endpoints) | complete | methods, predict, compare, coverage diagnostics |
| API | Stacks (6 endpoints) | complete | create, fit, predict, weights, list, delete |
| API | Interpret/SHAP (6 endpoints) | complete | summary, force, waterfall, interactions, temporal, dependence |
| API | Story (8 endpoints) | complete | create, summary, features, relationships, interactions, compare, list, delete, export |
| API | Export (7 endpoints) | complete | CSV, JSON, Parquet, PDF, PPTX, HTML, download |
| API | Reconciliation | **missing** | No API client for py_reconcile endpoints |
| API | MLflow integration | **missing** | No API client for MLflow tracking/registry/monitoring |

---

## 7. Components Audit

### 7.1 UI Components (`src/components/ui/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| UI | Card | complete | -- |
| UI | Button | complete | -- |
| UI | Input | complete | -- |
| UI | Select | complete | -- |
| UI | MultiSelect | complete | -- |
| UI | Switch | complete | -- |
| UI | Badge/StatusBadge | complete | -- |
| UI | Modal | complete | -- |
| UI | Toast | complete | -- |
| UI | Spinner | complete | -- |
| UI | ProgressBar/StepProgress | complete | -- |
| UI | DataTable | complete | -- |
| UI | Tooltip | complete | -- |
| UI | MetricTooltip | complete | -- |
| UI | Skeleton (loading states) | complete | -- |
| UI | ConfigurationPanel | complete | -- |
| UI | KeyboardShortcutsPanel | complete | -- |
| UI | GettingStartedWizard | complete | -- |

### 7.2 Workflow Components (`src/components/workflow/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Workflow | AdvancedConfigSection | complete | Tuning, parallelism, metrics |
| Workflow | TrainTestSplitPanel | complete | Explicit date boundaries, time series CV |
| Workflow | TuningConfigPanel | complete | All 6 tuning methods configurable |
| Workflow | CVSelector | complete | -- |
| Workflow | MetricPicker | complete | -- |
| Workflow | ConformalConfig | complete | Method, alpha, symmetry |
| Workflow | CodeExport | complete | Python code generation |
| Workflow | ResultExport | complete | CSV/JSON/Parquet export |
| Workflow | WorkflowHistoryPanel | complete | Past executions |
| Workflow | Backtest config panel | **missing** | No UI for vintage CV configuration despite full API |
| Workflow | Story config panel | **missing** | No UI for model storytelling configuration despite full API |
| Workflow | Stacks config panel | **missing** | No UI for stacking ensemble configuration despite full API |

### 7.3 Layout / Shared Components

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Layout | Header with theme toggle | complete | -- |
| Layout | TabNav | complete | -- |
| Layout | ErrorBoundary | complete | -- |
| Layout | LanguageSwitcher | complete | i18n support |
| Components | VirtualTable | complete | Virtualized for large datasets |
| Components | VirtualList | complete | Virtualized list rendering |
| Components | VariableFilterPanel | complete | -- |

### 7.4 Hooks (`src/hooks/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Hooks | useTheme | complete | Theme access hook |
| Hooks | useWorkflowExecution | complete | Execution lifecycle hook |
| Hooks | useVirtualScroll | complete | Virtualized scrolling |
| Hooks | useKeyboardShortcuts | complete | Keyboard navigation |
| Hooks | useTranslation | complete | i18n hook |

### 7.5 Utilities (`src/utils/`)

| UI Area | Feature | Status | Gap Description |
|---------|---------|--------|-----------------|
| Utils | csvParser + worker | complete | Web Worker for parsing |
| Utils | csvExport | complete | -- |
| Utils | metricCalculations | complete | Client-side metric calc |
| Utils | hierarchyAggregation | complete | Time hierarchy |
| Utils | heatmapStyles | complete | Heatmap color scales |
| Utils | configExport | complete | Config serialization |
| Utils | apiRetry | complete | Fetch retry logic |
| Utils | numberFormat | complete | Number formatting |
| Utils | logger | complete | Debug logging |

---

## 8. Summary of Gaps

### Critical (blocks core user workflows)

1. **5 missing models in definitions**: neural_prophet_reg, panel_reg, tbats_reg, theta_reg, croston_reg -- users cannot select these in the UI despite being production models
2. **ModelBuilderSection & RecipeBuilderSection are stale standalone components**: They define their own hardcoded model/step lists with R-style names (lm, ranger, rpart) instead of using the shared data definitions. The UnifiedWorkflowBuilder uses the correct definitions, so these standalone components should be removed or refactored to use the shared data.

### High Priority

3. **Missing metrics in selection**: mase, mda, crps, pinball_loss, rsq_trad not available as selectable metrics -- especially crps/pinball_loss needed for probabilistic/quantile forecasting
4. **sarimax_reg listed without deprecation warning**: Should either be removed or show clear deprecation notice directing to arima_reg
5. **No backtest UI integration**: Full API client exists (`src/api/backtest.ts`) with 7 endpoints, full types exist, but no dashboard tab or workflow config panel for backtesting
6. **Stacking UI integration**: Stacking sub-tab is mounted by default on Model Comparison (`StackingPanel`); hide with `VITE_ENABLE_STACKING=0`. Remaining work is library/`/predict` completeness, not UI orphaning.
7. **No reconciliation API or UI**: py_reconcile is a full package with 5 methods but has no frontend representation at all

### Medium Priority

8. **~47 missing recipe steps**: Most advanced selection steps (ensemble, consensus, monotonic, screening, regime_aware, aggregator), Granger causal, step_detect_regime, step_rm, step_indicate_na, step_novel, step_unknown, step_other, step_impute_roll, step_stationary, step_cointegration, step_seasonal
9. **No formula builder UI**: Formula is a text input; no visual builder for `I()` transforms, interaction terms, or dot notation helpers
10. **Quantile regression not exposed**: boost_tree has quantile regression support but no UI parameter for objective/quantile selection, and no fan chart visualization
11. **No forecast() UI**: Library has forecast() for h-step ahead forecasting with auto date generation, but no API client or UI for it
12. **Missing workflow templates**: No templates for nested/global modeling, Bayesian, financial indicators, or conformal prediction

### Low Priority

13. **No MLflow integration UI**: No API client or dashboard for MLflow experiment tracking, model registry, or deployment monitoring
14. **No ADF test in diagnostics**: Augmented Dickey-Fuller test available in library but not in frontend
15. **Onboarding wizard refers to stale counts**: Says "32 model types" and "31+ preprocessing steps" -- should be 40 models and 120 steps
16. **No reconciliation types**: Missing TypeScript types for HierarchySpec and ReconciliationResults
17. **WebSocket progress may not be fully wired**: connectToProgress exists in workflowApi but WorkflowExecutionSection uses simulated progress in its standalone form
18. **Duplicate fetchApi/ApiError definitions**: Each API client file (backtest, conformal, stacks, interpret, story, export) redeclares its own fetchApi and ApiError instead of importing from a shared module

---

## 9. Prioritized Remediation List

1. **Add 5 missing model definitions** to `modelDefinitions.ts`: neural_prophet_reg, panel_reg, tbats_reg, theta_reg, croston_reg
2. **Add 5 missing metrics** to `metricsDefinitions.ts`: mase, mda, rsq_trad, crps, pinball_loss
3. **Mark sarimax_reg as deprecated** in model definitions with migration guidance to arima_reg
4. **Remove or refactor standalone ModelBuilderSection/RecipeBuilderSection** to use shared data definitions
5. **Add backtest configuration panel** and dashboard results tab using existing API client and types
6. **Add stacking configuration panel** and dashboard results view using existing API client and types
7. **Add missing recipe steps** (~15 most important: ensemble, screening, regime, Granger, detect_regime, indicate_na)
8. **Expose quantile regression params** on boost_tree and add fan chart visualization
9. **Add forecast() API client** and UI for h-step ahead forecasting
10. **Create reconciliation API client and types**, add reconciliation config to workflow
11. **Add formula builder component** with I() transform picker and dot notation helpers
12. **Add specialized workflow templates** for nested, Bayesian, financial, and conformal workflows
13. **Consolidate duplicate fetchApi/ApiError** into shared api/client module
14. **Update onboarding wizard** with correct model/step counts
15. **Add MLflow integration API client** for experiment tracking and model registry
