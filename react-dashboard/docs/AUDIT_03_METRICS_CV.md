# Audit 03: Metrics, CV Methods, and Tuning Integration

**Auditor:** metrics-cv-auditor
**Date:** 2026-02-20
**Scope:** Dashboard metrics definitions, CV method definitions, tuning method support vs py-tidymodels library

---

## 1. Metrics Audit

### Source Files
- **Dashboard frontend:** `react-dashboard/frontend/src/data/metricsDefinitions.ts` (17 metrics)
- **Library:** `py_yardstick/metrics.py` (22 predictive metrics + 4 diagnostic tests)
- **Backend registry:** `react-dashboard/backend/services/metric_registry.py` (13 metrics)
- **Dashboard technicalDefinitions.ts** (additional metric tooltips/definitions used in UI)

### Regression Metrics

| Metric | In Dashboard (metricsDefinitions.ts) | In Library (py_yardstick) | Backend Registry | Notes |
|--------|--------------------------------------|--------------------------|-----------------|-------|
| rmse | YES | YES | YES | Full support |
| mae | YES | YES | YES | Full support |
| mape | YES | YES | YES | Full support |
| smape | YES | YES | YES | Full support |
| r_squared (rsq) | YES (id: `rsq`) | YES | YES | Dashboard uses `rsq`, library uses `r_squared`; backend has aliases |
| adjusted_r_squared (rsq_adj) | YES (id: `rsq_adj`) | YES | YES | Dashboard uses `rsq_adj`, library uses `adjusted_r_squared`; backend has aliases |
| rse | YES | YES | YES | Full support |
| mase | NO - MISSING | YES (exported) | YES | **GAP: Not in metricsDefinitions.ts** but IS in technicalDefinitions.ts tooltips and backend registry |
| mda | NO - MISSING | YES (exported) | YES | **GAP: Not in metricsDefinitions.ts** but IS in technicalDefinitions.ts, TuningConfigPanel primary metric picker, and backend registry |
| rsq_trad | NO - MISSING | YES (exported) | YES | **GAP: Not in metricsDefinitions.ts** or anywhere in frontend as selectable metric; in backend registry |

### Classification Metrics

| Metric | In Dashboard (metricsDefinitions.ts) | In Library (py_yardstick) | Backend Registry | Notes |
|--------|--------------------------------------|--------------------------|-----------------|-------|
| accuracy | YES | YES (exported) | NO - MISSING | **GAP: No backend registry entry for classification metrics** |
| precision | YES | YES (exported) | NO - MISSING | **GAP: No backend registry entry** |
| recall | YES | YES (exported) | NO - MISSING | **GAP: No backend registry entry** |
| f1 / f_meas | YES (id: `f1`) | YES (`f_meas`, exported) | NO - MISSING | **GAP: No backend registry entry; name mismatch** (`f1` in dashboard vs `f_meas` in library) |
| specificity | YES | YES (in metrics.py, NOT exported) | NO - MISSING | **GAP: Not exported from py_yardstick.__init__.py; no backend registry** |
| balanced_accuracy | YES | YES (`bal_accuracy` in metrics.py, NOT exported) | NO - MISSING | **GAP: Name mismatch** (`balanced_accuracy` in dashboard vs `bal_accuracy` in library); not exported; no backend registry |
| mcc | YES | YES (in metrics.py, NOT exported) | NO - MISSING | **GAP: Not exported from py_yardstick.__init__.py; no backend registry** |
| roc_auc | YES | YES (exported) | NO - MISSING | **GAP: No backend registry entry** |
| log_loss | YES | YES (in metrics.py, NOT exported) | NO - MISSING | **GAP: Not exported from py_yardstick.__init__.py; no backend registry** |
| brier_score | YES | YES (in metrics.py, NOT exported) | NO - MISSING | **GAP: Not exported from py_yardstick.__init__.py; no backend registry** |

### Probabilistic Metrics (Phase 10)

| Metric | In Dashboard (metricsDefinitions.ts) | In Library (py_yardstick) | Backend Registry | Notes |
|--------|--------------------------------------|--------------------------|-----------------|-------|
| crps | NO - MISSING | YES (exported) | YES | **GAP: Not in metricsDefinitions.ts** but IS in backend registry |
| pinball_loss | NO - MISSING | YES (exported) | YES | **GAP: Not in metricsDefinitions.ts** but IS in backend registry |

### Diagnostic Tests

| Metric | In Dashboard | In Library (py_yardstick) | Backend Registry | Notes |
|--------|-------------|--------------------------|-----------------|-------|
| durbin_watson | YES (in technicalDefinitions.ts, ModelDetailsTab, resultsStore) | YES (exported) | YES | Used extensively in dashboard diagnostics but NOT in metricsDefinitions.ts |
| ljung_box | YES (in technicalDefinitions.ts, resultsStore) | YES (exported) | NO - MISSING | Used in dashboard results but no backend registry entry |
| shapiro_wilk | YES (in technicalDefinitions.ts, ModelDetailsTab) | YES (exported) | NO - MISSING | Used in dashboard diagnostics but no backend registry entry |
| adf_test | NO - MISSING | YES (exported) | NO - MISSING | **GAP: Not in dashboard at all; not in backend registry** |
| breusch_pagan | YES (in technicalDefinitions.ts only) | NO - MISSING | NO - MISSING | **GAP: Defined in dashboard tooltips but does NOT exist in py_yardstick** |

### Metrics Summary

**metricsDefinitions.ts header says "All 17 metrics from py-yardstick" but the library has 22 predictive metrics + 4 diagnostic tests = 26 total.**

Dashboard metricsDefinitions.ts has: 7 regression + 10 classification = **17 metrics**
Library py_yardstick exports: 10 regression + 5 classification + 2 probabilistic + 4 diagnostic = **21 exported** (5 more exist but are not exported)

---

## 2. CV Methods Audit

### Source Files
- **Dashboard frontend:** `react-dashboard/frontend/src/data/cvDefinitions.ts` (10 methods)
- **Library:** `py_rsample/` (5 functions)
- **Backend executor:** `react-dashboard/backend/services/workflow_executor.py`

| CV Method | In Dashboard (cvDefinitions.ts) | In Library (py_rsample) | Backend Support | Notes |
|-----------|--------------------------------|------------------------|----------------|-------|
| vfold_cv | YES | YES (`vfold_cv()`) | YES | Full support |
| initial_time_split | YES | YES (`initial_time_split()`) | YES | Full support |
| time_series_cv | YES (id: `time_series_cv`) | YES (`time_series_cv()`) | YES | Full support; sliding_window is same fn with `cumulative=False` |
| sliding_window | YES (separate entry) | PARTIAL (same as `time_series_cv(cumulative=False)`) | NO - MISSING | **GAP: Dashboard defines as separate CV type but backend doesn't handle `sliding_window` type** |
| time_series_nested_cv (nested_cv) | YES (id: `nested_cv`) | YES (`time_series_nested_cv()`) | YES (per-group only) | Backend uses it in `_create_per_group_cv_splits()` |
| time_series_global_cv (global_cv) | YES (id: `global_cv`) | YES (`time_series_global_cv()`) | NO - MISSING | **GAP: Exists in library but backend doesn't handle `global_cv` type** |
| loo_cv | YES | NO - MISSING | NO - MISSING | **GAP: Dashboard defines LOO CV but it does NOT exist in py_rsample; backend doesn't handle it** |
| mc_cv | YES | NO - MISSING | NO - MISSING | **GAP: Dashboard defines Monte Carlo CV but it does NOT exist in py_rsample; backend doesn't handle it** |
| bootstrap | YES | NO - MISSING | NO - MISSING | **GAP: Dashboard defines Bootstrap but it does NOT exist in py_rsample; backend doesn't handle it** |
| group_vfold_cv | YES | NO - MISSING | NO - MISSING | **GAP: Dashboard defines Group K-Fold CV but it does NOT exist in py_rsample; backend doesn't handle it** |

### Backend CV Handling

The backend `_create_cv_splits()` method (line 979) only handles 3 CV types:
1. `time_series_cv` -> calls `time_series_cv()`
2. `vfold_cv` -> calls `vfold_cv()`
3. `initial_time_split` -> calls `initial_time_split()`
4. **else** -> falls back to `vfold_cv(data, v=5)`

So 7 out of 10 dashboard CV methods have no backend handling (sliding_window, loo_cv, mc_cv, bootstrap, group_vfold_cv, nested_cv, global_cv). The nested_cv and global_cv are partially handled in `_create_per_group_cv_splits()` but only for nested workflows.

---

## 3. Tuning Methods Audit

### Source Files
- **Dashboard frontend:** `react-dashboard/frontend/src/components/workflow/TuningConfigPanel.tsx`
- **Dashboard hooks:** `react-dashboard/frontend/src/hooks/useWorkflowExecution.ts`
- **Library:** `py_tune/` package
- **Backend executor:** `react-dashboard/backend/services/workflow_executor.py`

| Tuning Method | In Dashboard (TuningConfigPanel) | In Library (py_tune) | Backend Support | Notes |
|---------------|--------------------------------|---------------------|----------------|-------|
| fit_resamples (none) | YES (value: `none`) | YES | YES | Full support; default when no tuning |
| tune_grid (grid) | YES (value: `grid`) | YES | YES | Full support |
| tune_bayes (bayes) | YES (value: `bayes`) | YES (`py_tune.bayes`) | YES | Full support |
| tune_race_anova (race_anova) | YES (value: `race_anova`) | YES (`py_tune.tune_race_anova`) | YES | Full support |
| tune_race_win_loss (race_win_loss) | YES (value: `race_win_loss`) | YES (`py_tune.tune_race_win_loss`) | YES | Full support |
| tune_sim_anneal (sim_anneal) | YES (value: `sim_anneal`) | YES (`py_tune.sim_anneal`) | YES | Full support |

### Tuning Primary Metric Options

The TuningConfigPanel (line 282-288) offers 5 primary metrics for tuning:
- rmse, mae, smape, rsq, mda

**Missing from tuning metric picker:**
- mape (in metricsDefinitions.ts but not in tuning picker)
- rse (in metricsDefinitions.ts but not in tuning picker)
- adjusted_r_squared (in metricsDefinitions.ts but not in tuning picker)
- mase (in library but not in tuning picker)
- crps (in library but not in tuning picker)
- pinball_loss (in library but not in tuning picker)

### Code Export Support

The `CodeExport.tsx` generates correct Python import statements for all 6 tuning methods:
- `fit_resamples` -> `from py_tune import tune_grid, tune`
- `tune_bayes` -> `from py_tune import tune_bayes`
- `tune_race_anova` -> `from py_tune import tune_race_anova`
- `tune_race_win_loss` -> not explicitly shown (falls through to `fit_resamples`)
- `tune_sim_anneal` -> not explicitly shown (falls through to `fit_resamples`)

**Note:** `CodeExport.tsx` appears incomplete -- only handles `grid`, `bayes`, and `race_anova` explicitly. `race_win_loss` and `sim_anneal` fall through to default `fit_resamples` code, which is incorrect.

---

## 4. Summary of Gaps

### Critical Gaps

1. **metricsDefinitions.ts is stale** -- Header says "All 17 metrics" but library has 26. Missing from dashboard metric definitions:
   - `mase` (regression, exported from library)
   - `mda` (regression, exported from library)
   - `rsq_trad` (regression, exported from library)
   - `crps` (probabilistic, Phase 10 addition)
   - `pinball_loss` (probabilistic, Phase 10 addition)

2. **Classification metrics not exported from py_yardstick** -- 5 metrics exist in `metrics.py` but are missing from `__init__.py`:
   - `specificity`
   - `bal_accuracy` (dashboard calls it `balanced_accuracy`)
   - `mcc`
   - `log_loss`
   - `brier_score`

3. **Backend metric_registry.py has NO classification metrics** -- All 10 classification metrics in the dashboard have zero backend support. The registry only has 13 regression/diagnostic/probabilistic metrics.

4. **6 of 10 CV methods in dashboard don't exist in py_rsample** -- `loo_cv`, `mc_cv`, `bootstrap`, `group_vfold_cv` are defined in dashboard but have no library implementation. The dashboard presents them as selectable options that will silently fall back to `vfold_cv(v=5)` in the backend.

5. **Backend CV handler only supports 3 of 10 CV types** -- `sliding_window`, `loo_cv`, `mc_cv`, `bootstrap`, `group_vfold_cv`, `nested_cv`, `global_cv` are all unhandled. Unknown types silently fall back to `vfold_cv(v=5)`.

### High-Priority Gaps

6. **CodeExport.tsx incomplete for tuning methods** -- `race_win_loss` and `sim_anneal` don't have explicit code generation blocks, falling through to `fit_resamples` template which produces incorrect code.

7. **Tuning primary metric picker is limited** -- Only 5 metrics (rmse, mae, smape, rsq, mda). Missing mape, rse, adjusted_r_squared, mase, crps, pinball_loss.

8. **Name mismatches between dashboard and library:**
   - Dashboard `f1` vs library `f_meas`
   - Dashboard `balanced_accuracy` vs library `bal_accuracy`
   - Dashboard `rsq` vs library `r_squared`
   - Dashboard `rsq_adj` vs library `adjusted_r_squared`

9. **breusch_pagan exists in technicalDefinitions.ts but not in py_yardstick** -- Phantom metric definition with no library backing.

10. **adf_test exists in py_yardstick but not anywhere in dashboard** -- Useful diagnostic test for stationarity is completely absent from the UI.

### Low-Priority Gaps

11. **Diagnostic tests (ljung_box, shapiro_wilk) have no backend registry entries** -- They work via direct stats extraction in the dashboard but can't be requested through the metric registry API.
