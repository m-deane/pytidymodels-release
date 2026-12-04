# React Dashboard Feature Parity Audit

**Date:** 2026-02-20
**Methodology:** 6-agent parallel audit (models, steps, metrics/CV, features, backend, frontend)
**Source Reports:** `AUDIT_01_MODELS.md` through `AUDIT_06_FRONTEND.md`

---

## Executive Summary

The react-dashboard covers the core workflow execution pipeline well (data upload, recipe building, model fitting, tuning, evaluation, and results visualization). However, significant gaps exist between the py-tidymodels library (40 models, 120 steps, 25 metrics, 18 packages) and what the dashboard exposes. Key findings:

| Area | Library | Dashboard | Parity |
|------|---------|-----------|--------|
| Models (definitions) | 40 | 30-32 | 75-80% |
| Models (fully correct params+engines) | 40 | 7 | 18% |
| Recipe steps (frontend) | 120 | ~67 (56 real + aliases) | 47-56% |
| Metrics (selectable) | 22 predictive + 4 diagnostic | 17 | 65% |
| CV methods (real library support) | 5 | 3 backend-handled | 60% |
| Advanced features | 11 audited | 2 complete, 4 partial, 5 missing | 36% |

---

## 1. Model Coverage

### 1.1 Missing Models (5)

| Model | Category | Engine | Library Status |
|-------|----------|--------|----------------|
| `neural_prophet_reg` | Time Series | neuralprophet | Complete (15 tunable params) |
| `panel_reg` | Panel/Grouped | statsmodels | Complete (fixed/random effects, random slopes) |
| `tbats_reg` | Time Series | statsforecast | Complete (Phase 10) |
| `theta_reg` | Time Series | statsforecast | Complete (Phase 10) |
| `croston_reg` | Time Series | statsforecast | Complete (Phase 10) |

All 5 are missing from: frontend `modelDefinitions.ts`, backend `MODEL_DEFINITIONS` (models.py), and backend `MODEL_FACTORIES` (workflow_executor.py).

### 1.2 Engine Mismatches (5)

| Model | Dashboard Engine | Library Engine | Issue |
|-------|-----------------|---------------|-------|
| `linear_reg` | sklearn, statsmodels, **glmnet** | sklearn, statsmodels, pymc, pymc_hierarchical | `glmnet` doesn't exist; missing pymc engines |
| `poisson_reg` | **sklearn**, statsmodels | statsmodels only | `sklearn` engine doesn't exist |
| `mars` | **earth** | pyearth | Engine name wrong |
| `hybrid_model` | **hybrid** | generic_hybrid | Engine name wrong |
| `window_reg` | **skforecast** | parsnip | Entirely wrong engine |

### 1.3 Parameter Issues (22 of 32 models)

| Severity | Count | Examples |
|----------|-------|---------|
| Complete param mismatch | 3 | `seasonal_reg`, `varmax_reg`, `hybrid_model` |
| Wrong param names | 4 | `naive_reg` (lag->strategy), `rule_fit` (tree_size->tree_depth), `poisson_bayes`/`logistic_bayes` (samples->draws) |
| Missing params | 13 | `arima_reg` missing seasonal params, `boost_tree` missing quantile/stop_iter, `prophet_reg` missing seasonality_mode |
| Phantom params | 4 | `pls` has `scale`, `recursive_reg` has `base_model`, `prophet_reg` has `holidays_prior_scale` |
| Value mismatches | 1 | `exp_smoothing`: 'add'/'mul' vs 'additive'/'multiplicative', damping type mismatch |

**Only 7 models are fully correct** (engines + params): `gen_additive_mod`, `decision_tree`, `rand_forest`, `svm_rbf`, `svm_linear`, `nearest_neighbor`, `mlp`.

### 1.4 Deprecated Model

`sarimax_reg` is deprecated in the library (use `arima_reg`) but listed in the dashboard without any deprecation warning.

---

## 2. Recipe Step Coverage

### 2.1 Coverage by Category

| Category | Library | Frontend | Coverage |
|----------|---------|----------|----------|
| Imputation | 6 | 5 | 83% |
| Normalization/Scaling | 4 | 4 | 100% |
| Transformations | 4 | 4 | 100% |
| Encoding/Categorical | 6 | 1 + aliases | 17-67% |
| Feature Engineering | 7 | 6 + aliases | 86% |
| Dimension Reduction | 4 | 4 | 100% |
| Time Series (basic) | 11 | 11 | 100% |
| Time Series (advanced) | 5 | 0 | 0% |
| Feature Selection (basic filters) | 5 | 5 | 100% |
| Feature Selection (supervised) | 11 | 8 | 73% |
| Feature Selection (advanced) | 14 | 0 | 0% |
| Causal Selection | 3 | 2 | 67% |
| Financial | 8 | 5 | 63% |
| Ensemble/Meta Selection | 6 | 0 | 0% |
| Regime Detection | 1 | 0 | 0% |
| Row Operations | 2 | 1 | 50% |
| Feature Extraction (misc) | 9 | 0 | 0% |

### 2.2 Recently Added Steps Missing from ALL Dashboard Layers (7)

| Step | Purpose | Phase Added |
|------|---------|-------------|
| `StepDetectRegime` | Changepoint detection via ruptures | Phase 11 |
| `StepSelectEnsemble` | Voting/Borda/rank aggregation selection | Phase 8+ |
| `StepSelectConsensusBoruta` | Consensus Boruta feature selection | Phase 8+ |
| `StepSelectMonotonic` | Monotonic constraint selection | Phase 8+ |
| `StepSelectScreening` | Two-stage screening selection | Phase 8+ |
| `StepSelectRegimeAware` | Regime-aware feature selection | Phase 8+ |
| `StepSelectAggregator` | Meta-aggregator for combining selectors | Phase 8+ |

### 2.3 Parameter Mismatches (14 steps)

| Step | Frontend Param | Library Param | Issue |
|------|---------------|---------------|-------|
| StepRange | min/max | min_val/max_val | Name mismatch |
| StepPctChange | lag | periods | Name mismatch |
| StepRolling | statistic (single) | stats (list) | Type + missing `closed` param (data leakage) |
| StepExpanding | -- | exclude_current | Missing data leakage prevention param |
| StepEwm | statistic (single) | statistics (list) | Type mismatch |
| StepSelectPCMCI | alpha/max_lag | pc_alpha/tau_max | Name mismatch |
| StepSelectVARLiNGAM | max_lag | lags | Name mismatch |
| StepRfe | n_features_to_select | n_features | Name mismatch |
| StepPoly | interaction_only | include_interactions | Name mismatch |
| StepDummy | default one_hot=false | backend default one_hot=True | Default mismatch |
| StepFilterMissing | percentage (0-100) | proportion (0-1) | Scale mismatch |
| StepSelectGeneticAlgorithm | 6 params | 45+ params | Massively simplified |
| Financial steps (5) | simple window/periods | complex OHLC columns | Greatly oversimplified |

### 2.4 Backend Route/Executor Sync Issues

- **~12 steps in routes but NOT in executor** (step_inverse, step_hyperbolic, individual financial indicators like step_macd/step_rsi/step_bollinger)
- **~20+ steps in executor but NOT in routes** (no validation schemas for many advanced steps)
- **Key naming mismatch**: Routes use `step_kernel_pca`, executor uses `step_kpca`

### 2.5 Frontend-Only Phantom Steps

| Step | Status |
|------|--------|
| `step_target` | Not implemented in library; executor falls back to step_dummy |
| `step_arrange` | No library class; executor handler may not work |
| `step_shuffle` | No library class; executor handler may not work |

---

## 3. Metrics & CV

### 3.1 Missing Metrics from Dashboard Selection (5 predictive + 1 diagnostic)

| Metric | Type | Library Status | Backend Registry |
|--------|------|----------------|-----------------|
| `mase` | Regression | Exported | YES |
| `mda` | Regression | Exported | YES |
| `rsq_trad` | Regression | Exported | YES |
| `crps` | Probabilistic (Phase 10) | Exported | YES |
| `pinball_loss` | Probabilistic (Phase 10) | Exported | YES |
| `adf_test` | Diagnostic | Exported | NO |

### 3.2 Classification Metrics: Zero Backend Support

All 10 classification metrics in the frontend (accuracy, precision, recall, f1, specificity, balanced_accuracy, mcc, roc_auc, log_loss, brier_score) have **no backend registry entries**. Additionally, 5 of them are not exported from `py_yardstick.__init__.py`.

### 3.3 Metric Name Mismatches

| Dashboard | Library | Issue |
|-----------|---------|-------|
| `f1` | `f_meas` | Different name |
| `balanced_accuracy` | `bal_accuracy` | Different name |
| `rsq` | `r_squared` | Different name (backend has aliases) |
| `rsq_adj` | `adjusted_r_squared` | Different name (backend has aliases) |
| `breusch_pagan` | -- | Phantom metric (in technicalDefinitions.ts but NOT in py_yardstick) |

### 3.4 CV Methods: 6 Phantom Methods

| CV Method | Dashboard | Library | Backend |
|-----------|-----------|---------|---------|
| `loo_cv` | YES | NO | NO |
| `mc_cv` | YES | NO | NO |
| `bootstrap` | YES | NO | NO |
| `group_vfold_cv` | YES | NO | NO |
| `sliding_window` | YES | PARTIAL (same as time_series_cv) | NO (separate handler) |
| `global_cv` | YES | YES | NO (not in main handler) |

Backend only handles 3 types: `time_series_cv`, `vfold_cv`, `initial_time_split`. All others silently fall back to `vfold_cv(v=5)`.

### 3.5 Tuning Metric Picker Limited

Only 5 metrics available in tuning primary metric picker (rmse, mae, smape, rsq, mda). Missing: mape, rse, adjusted_r_squared, mase, crps, pinball_loss.

### 3.6 Code Export Incomplete for Tuning

`race_win_loss` and `sim_anneal` don't have explicit code generation blocks in CodeExport.tsx -- they fall through to `fit_resamples` template (incorrect code).

---

## 4. Advanced Features

### 4.1 Complete Features (2)

| Feature | Status |
|---------|--------|
| **Conformal Prediction** | Full: 5 methods, backend endpoints, frontend config panel, code export, i18n |
| **Genetic Algorithm Selection** | Full: step defined in both frontend and backend with core params |

### 4.2 Partial Features (4)

| Feature | What Works | What's Missing |
|---------|-----------|----------------|
| **Backtesting** | API client, types, vintage-cv creation | `/run` is a TODO stub; results/drift/viz return mock data; NO frontend UI tab |
| **SHAP Interpretability** | Backend endpoints, API client | All endpoints read pre-stored data (no live `explain()`); NO frontend visualization components |
| **Model Stacking** | Stack create/fit/weights work | `/predict` returns mock data (library predict() unimplemented); NO frontend UI |
| **Parallel Processing (n_jobs)** | Store has `parallelWorkers`, hook maps to config | `workflowExecutionService.ts` hardcodes `n_jobs: 4` ignoring store; NO visible UI control |

### 4.3 Missing Features (5)

| Feature | Library Status | Dashboard Status |
|---------|---------------|-----------------|
| **forecast() method** | Complete: h-step ahead with auto date generation | ZERO integration (no route, no API client, no UI) |
| **Hierarchical Reconciliation** | Complete: py_reconcile with 5 methods | ZERO integration (no route, no API client, no types, no UI) |
| **Quantile Regression** | Complete: XGBoost/LightGBM/CatBoost | ZERO integration (no params, no objective, no fan chart) |
| **Formula Generation** | Complete: combination/positional/recipe grid | ZERO integration (no route, no UI) |
| **Story Analysis** | All endpoints return hardcoded mock data | Functionally non-operational (no real py_story calls) |

---

## 5. Backend Gaps

### 5.1 Stub/Mock Endpoints (7)

| Endpoint | Issue |
|----------|-------|
| `POST /backtest/run` | TODO stub -- creates record but never executes |
| `GET /backtest/results/{id}` | Returns hardcoded mock data |
| `GET /backtest/drift-analysis/{id}` | Returns hardcoded mock data |
| `GET /backtest/visualize/{id}/{type}` | Returns hardcoded mock data |
| `POST /stacks/predict` | Returns random mock predictions |
| `GET /story/{id}/summary,features,relationships,interactions` | All return hardcoded mock data |
| `POST /export/pdf` and `POST /export/pptx` | Return JSON descriptions, not actual files |

### 5.2 Models Missing from Backend

- **MODEL_FACTORIES** (executor): Missing 5 models (panel_reg, neural_prophet_reg, tbats_reg, theta_reg, croston_reg)
- **MODEL_DEFINITIONS** (models.py): Missing 20 models (only 20 of 40 defined for the model picker)

### 5.3 Working Well

- Core workflow execution pipeline (fit, predict, extract_outputs, serialize)
- Data management (upload, preview, analysis, roles)
- Results API (outputs, coefficients, stats, SHAP, PDP, CV, conformal, summary)
- All 6 tuning methods
- Conformal prediction endpoints
- Real-time WebSocket progress
- CSV/JSON/Parquet/HTML export

---

## 6. Frontend Gaps

### 6.1 Missing UI Components

| Component | API Client Exists | Types Exist | UI Component |
|-----------|:----------------:|:-----------:|:------------:|
| Backtest results tab | YES | YES | NO |
| Stacking config/results | YES | YES | NO |
| Story config/results | YES | YES | NO |
| Reconciliation | NO | NO | NO |
| Forecast horizon | NO | NO | NO |
| Quantile fan chart | NO | NO | NO |
| SHAP visualization suite | YES (API client) | YES | NO (components unused) |

### 6.2 Stale Standalone Components

`ModelBuilderSection.tsx` and `RecipeBuilderSection.tsx` define their own hardcoded model/step lists with R-style names (lm, ranger, rpart) instead of using shared data definitions. The `UnifiedWorkflowBuilder` uses the correct definitions -- these standalone components are outdated.

### 6.3 Missing Store State

No workflow store configuration for: backtest, story, stacking, or reconciliation.

### 6.4 Missing TypeScript Types

No types defined for: reconciliation results, forecast() results, or quantile predictions.

### 6.5 Missing Workflow Templates

No templates for: nested/global modeling, Bayesian, financial indicators, or conformal prediction.

---

## 7. Cross-Cutting Issues

1. **In-memory storage**: All backend route files use in-memory dicts. State lost on server restart.
2. **Duplicate fetchApi/ApiError**: Each API client file redeclares its own instead of importing from shared module.
3. **Onboarding wizard stale counts**: Says "32 model types" and "31+ preprocessing steps" -- should be 40 models and 120 steps.
4. **metricsDefinitions.ts header**: Says "All 17 metrics from py-yardstick" but library has 26.
