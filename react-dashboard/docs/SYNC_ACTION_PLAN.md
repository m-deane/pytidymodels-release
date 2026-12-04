# Dashboard Sync Action Plan

**Date:** 2026-02-20
**Source:** Consolidated from 6-agent Feature Parity Audit
**Reference:** `FEATURE_PARITY_AUDIT.md`

---

## Priority Tiers

### Tier 1: Critical Data Definition Fixes (Est. effort: Small per item)

These are pure data/config fixes with no new UI components needed. They correct misinformation that actively misleads users.

#### 1.1 Add 5 Missing Models to `modelDefinitions.ts`

**Files:** `frontend/src/data/modelDefinitions.ts`, `backend/api/routes/models.py`, `backend/services/workflow_executor.py`

| Model | Engine | Params to Define |
|-------|--------|-----------------|
| `neural_prophet_reg` | neuralprophet | growth, n_changepoints, changepoints_range, trend_reg, seasonality_mode, yearly_seasonality, weekly_seasonality, daily_seasonality, epochs, learning_rate, batch_size, loss_func, ar_layers, lagged_reg_layers, n_lags |
| `panel_reg` | statsmodels | random_effects, penalty, intercept |
| `tbats_reg` | statsforecast | seasonal_periods, use_box_cox, use_trend, use_arma_errors |
| `theta_reg` | statsforecast | theta, decomposition_type, seasonal_period |
| `croston_reg` | statsforecast | method |

Tasks:
- [ ] Add definitions to `modelDefinitions.ts` (frontend)
- [ ] Add to `MODEL_DEFINITIONS` in `models.py` (backend route)
- [ ] Add to `MODEL_FACTORIES` in `workflow_executor.py` (backend executor)
- [ ] Add imports for new model spec functions

#### 1.2 Fix 5 Engine Mismatches

| Model | Fix |
|-------|-----|
| `linear_reg` | Remove `glmnet`; add `pymc`, `pymc_hierarchical` |
| `poisson_reg` | Remove `sklearn` engine |
| `mars` | Change engine from `earth` to `pyearth` |
| `hybrid_model` | Change engine from `hybrid` to `generic_hybrid` |
| `window_reg` | Change engine from `skforecast` to `parsnip` |

#### 1.3 Fix Top-Priority Parameter Mismatches (10 models)

| Model | Fixes Needed |
|-------|-------------|
| `seasonal_reg` | Replace params with `seasonal_period_1/2/3` |
| `varmax_reg` | Replace params with `non_seasonal_ar`, `non_seasonal_ma`, `trend` |
| `hybrid_model` | Add `strategy`, `weight1/2`, `split_point`, `blend_predictions`; fix model1/2 |
| `naive_reg` | Replace `lag` with `strategy`, `seasonal_period`, `window_size` |
| `exp_smoothing` | Fix `season` (not `seasonal`), damping type (boolean not number), error values ('additive'/'multiplicative') |
| `boost_tree` | Add `stop_iter`, `quantile`, `quantiles` |
| `poisson_bayes`/`logistic_bayes` | Rename `samples` to `draws`; remove `prior_scale`; add `tune`, `prior_intercept`, `prior_coefs`, `target_accept` |
| `rule_fit` | Rename `tree_size` to `tree_depth`; add `penalty`, `tree_generator` |
| `arima_reg` | Add `statsforecast` engine; add `seasonal_ar/differences/ma` params |

#### 1.4 Add 5 Missing Metrics to `metricsDefinitions.ts`

| Metric | Type | Description |
|--------|------|-------------|
| `mase` | Regression | Mean Absolute Scaled Error |
| `mda` | Regression | Mean Directional Accuracy |
| `rsq_trad` | Regression | Traditional R-squared |
| `crps` | Probabilistic | Continuous Ranked Probability Score |
| `pinball_loss` | Probabilistic | Pinball loss for quantile regression |

Also add `adf_test` to diagnostic definitions.

#### 1.5 Mark `sarimax_reg` as Deprecated

Add `deprecated: true` and `deprecationMessage: "Use arima_reg instead"` to the sarimax_reg definition in `modelDefinitions.ts`. Show visual warning in UI when selected.

#### 1.6 Fix CV Method Alignment

- Remove phantom CV methods (`loo_cv`, `mc_cv`, `bootstrap`, `group_vfold_cv`) from `cvDefinitions.ts` OR implement them in py_rsample
- Add `sliding_window` and `global_cv` handling to backend `_create_cv_splits()`
- **Recommended approach**: Mark unimplemented methods as "coming soon" rather than silently falling back to vfold_cv

#### 1.7 Fix Hardcoded n_jobs

In `workflowExecutionService.ts`, replace hardcoded `n_jobs: 4` with value from `workflowSetConfig.parallelWorkers`. Add a UI slider/input in AdvancedConfigSection.

---

### Tier 2: High-Priority Feature Completions (Est. effort: Medium per item)

These require new UI components or significant backend work to connect existing library features.

#### 2.1 Add 7 Recently-Added Recipe Steps

**Files:** `frontend/src/data/recipeSteps.ts`, `backend/api/routes/recipes.py`

| Step | Category | Key Params |
|------|----------|-----------|
| `step_detect_regime` | Time Series | columns, method, n_changepoints, pen, min_segment_size |
| `step_select_ensemble` | Feature Selection | methods, voting_threshold, aggregation |
| `step_select_consensus_boruta` | Feature Selection | n_iterations, perc, alpha |
| `step_select_monotonic` | Feature Selection | outcome, direction, threshold |
| `step_select_screening` | Feature Selection | stage1_method, stage2_method, stage1_threshold |
| `step_select_regime_aware` | Feature Selection | regime_col, method_per_regime |
| `step_select_aggregator` | Feature Selection | methods, aggregation_strategy, min_votes |

Also add: `step_select_granger`, `step_indicate_na`, `step_novel`, `step_other`, `step_rm`, `step_stationary`, `step_cointegration`, `step_seasonal`.

#### 2.2 Fix Data Leakage Params on Time Series Steps

| Step | Missing Param | Default |
|------|--------------|---------|
| `step_rolling` | `closed` | `'left'` (prevents data leakage) |
| `step_expanding` | `exclude_current` | `True` (prevents data leakage) |

These are **safety-critical** -- without them, users may introduce lookahead bias.

#### 2.3 Fix 14 Step Parameter Name Mismatches

Apply the parameter mapping fixes documented in FEATURE_PARITY_AUDIT.md Section 2.3.

#### 2.4 Implement forecast() API Route and UI

**New files needed:**
- Backend: `backend/api/routes/forecast.py` (POST /forecast/generate with job_id, horizon, frequency params)
- Frontend: API client in `src/api/forecast.ts`
- Frontend: Forecast panel in workflow builder with horizon input + frequency selector
- Frontend: Forecast results visualization in dashboard

#### 2.5 Fix CodeExport for race_win_loss and sim_anneal

Add explicit code generation blocks for `tune_race_win_loss` and `tune_sim_anneal` in `CodeExport.tsx`.

#### 2.6 Expand Tuning Metric Picker

Add mape, rse, adjusted_r_squared, mase, crps, pinball_loss to TuningConfigPanel primary metric options.

#### 2.7 Add Classification Metrics to Backend Registry

Add all 10 classification metrics to `metric_registry.py`. Also export 5 missing metrics from `py_yardstick/__init__.py`: specificity, bal_accuracy, mcc, log_loss, brier_score.

---

### Tier 3: Medium-Priority Feature Additions (Est. effort: Large per item)

These are new feature integrations requiring backend routes + frontend UI + store state.

#### 3.1 Implement Backtest Execution

**Current state:** `/backtest/run` is a TODO stub; results/drift/viz return mock data; no frontend UI.

Tasks:
- [ ] Implement real execution in `/backtest/run` using `WorkflowSet.fit_backtests()`
- [ ] Replace mock data in results/drift/visualization endpoints with real computation
- [ ] Expose `lead_time`, `test_window_span`, `forecast_horizon` from VintageSplitInfo
- [ ] Add BacktestConfigPanel to workflow builder
- [ ] Add Backtest results tab to dashboard
- [ ] Add backtest state to workflowStore

#### 3.2 Implement Reconciliation Integration

**Current state:** ZERO dashboard integration for py_reconcile.

Tasks:
- [ ] Create `backend/api/routes/reconcile.py` with endpoints: /methods, /reconcile, /compare, /coherence
- [ ] Create `frontend/src/api/reconcile.ts` API client
- [ ] Create TypeScript types for HierarchySpec, ReconciliationResults
- [ ] Add ReconciliationConfigPanel (hierarchy spec, method selection)
- [ ] Add reconciliation results to dashboard (before/after comparison, coherence metrics)

#### 3.3 Expose Quantile Regression

Tasks:
- [ ] Add `objective` and `quantile`/`quantiles` params to boost_tree in `modelDefinitions.ts`
- [ ] Pass quantile objective through to backend executor
- [ ] Add quantile fan chart visualization component
- [ ] Wire crps/pinball_loss metrics to quantile models

#### 3.4 Replace Story Mock Data with Real py_story Calls

Tasks:
- [ ] `/story/create` -> Actually instantiate and run `ModelStory`
- [ ] `/story/{id}/summary` -> Return real ModelStory.summary()
- [ ] `/story/{id}/features` -> Return real feature importance analysis
- [ ] `/story/{id}/relationships` -> Return real PDP/ICE/ALE data
- [ ] `/story/{id}/export/{format}` -> Generate real files via py_story export
- [ ] Add StoryConfigPanel to workflow builder
- [ ] Add Story results tab to dashboard

#### 3.5 Add SHAP Visualization Components

**Current state:** API client and backend endpoints exist but no frontend renders the data.

Tasks:
- [ ] Create ShapSummaryPlot component (beeswarm/bar chart)
- [ ] Create ShapWaterfallPlot component
- [ ] Create ShapForcePlot component
- [ ] Create ShapDependencePlot component
- [ ] Create ShapTemporalPlot component
- [ ] Add SHAP tab to model details dashboard section

#### 3.6 Add Formula Generation UI

Tasks:
- [ ] Create FormulaBuilder component with visual term selection
- [ ] Support I() transforms (interactions, polynomials, arithmetic)
- [ ] Support dot notation with exclusions (y ~ . - datetime)
- [ ] Expose `generate_formula_combinations()` for auto-generating formula sets

---

### Tier 4: Low-Priority Polish (Est. effort: Small-Medium per item)

#### 4.1 Clean Up Stale Components

- Remove or refactor standalone `ModelBuilderSection.tsx` and `RecipeBuilderSection.tsx`
- These define hardcoded R-style model/step lists that conflict with shared data definitions

#### 4.2 Consolidate Duplicate Code

- Extract shared `fetchApi` and `ApiError` from individual API client files into `src/api/client.ts`

#### 4.3 Update Stale Counts

- Onboarding wizard: "32 model types" -> "40 model types", "31+ steps" -> "120 steps"
- metricsDefinitions.ts header: "All 17 metrics" -> accurate count

#### 4.4 Add Missing Workflow Templates

| Template | Focus |
|----------|-------|
| Nested/Global modeling | Per-group time series with group column |
| Bayesian workflow | poisson_bayes/logistic_bayes with prior config |
| Financial indicators | Technical analysis steps + boost_tree |
| Conformal prediction | Auto conformal with coverage analysis |

#### 4.5 Remove breusch_pagan Phantom Metric

`breusch_pagan` is defined in `technicalDefinitions.ts` but does not exist in py_yardstick. Either remove it or implement it in the library.

#### 4.6 Implement Real PDF/PPTX Export

Replace JSON description stubs with actual file generation using reportlab/weasyprint (PDF) and python-pptx (PPTX).

#### 4.7 Add MLflow Integration UI

Create API client and dashboard section for MLflow experiment tracking, model registry, and deployment monitoring.

#### 4.8 Add Remaining Recipe Steps (~30+)

Add frontend definitions for advanced TS steps (BestLag, CleanAnomalies, Deseasonalize, Detrend, Stationary), advanced selection steps (Lasso, Ridge, ElasticNet, Stepwise, Stability, Probe, LOFO, Cointegration, PSI), and misc engineering steps.

#### 4.9 Sync Backend Routes and Executor

- Add route definitions for ~20 steps that executor handles but routes don't validate
- Remove ~12 route definitions for steps the executor doesn't handle
- Fix `step_kernel_pca` vs `step_kpca` naming inconsistency

---

## Implementation Order Recommendation

**Phase A (Data fixes - highest impact/effort ratio):**
1. Tier 1.1: Add 5 missing models
2. Tier 1.2: Fix 5 engine mismatches
3. Tier 1.4: Add 5 missing metrics
4. Tier 1.5: Deprecate sarimax_reg
5. Tier 1.7: Fix hardcoded n_jobs

**Phase B (Safety + correctness):**
6. Tier 2.2: Fix data leakage params (step_rolling closed, step_expanding exclude_current)
7. Tier 2.3: Fix step parameter name mismatches
8. Tier 1.3: Fix model parameter mismatches (top 10)
9. Tier 2.7: Add classification metrics to backend
10. Tier 2.5-2.6: Fix CodeExport + expand tuning metric picker

**Phase C (New features - highest user value):**
11. Tier 2.4: Implement forecast() API + UI
12. Tier 2.1: Add 7 recently-added recipe steps
13. Tier 3.3: Expose quantile regression
14. Tier 3.5: Add SHAP visualization components
15. Tier 1.6: Fix CV method alignment

**Phase D (Advanced features):**
16. Tier 3.1: Implement backtest execution
17. Tier 3.2: Implement reconciliation integration
18. Tier 3.4: Replace story mock data
19. Tier 3.6: Add formula generation UI

**Phase E (Polish):**
20. Tier 4.1-4.9: Cleanup, templates, remaining steps, exports

---

## Metrics for Success

| Metric | Current | Target |
|--------|---------|--------|
| Models fully defined (frontend) | 30/36 | 36/36 |
| Models fully correct (params+engines) | 7/36 | 36/36 |
| Recipe steps in frontend | ~56/119 | 80+/119 |
| Metrics selectable | 17/26 | 26/26 |
| CV methods with real backend | 3/5 library | 5/5 |
| Advanced features complete | 2/11 | 8/11 |
| Stub/mock endpoints replaced | 0/7 | 5/7 (stacks predict depends on library) |
| Phantom CV methods removed/labeled | 0/4 | 4/4 |
| Engine mismatches | 5 | 0 |
| Data leakage params exposed | 0/2 | 2/2 |
