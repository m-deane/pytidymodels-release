# E2E Test Report: Agent 4 -- Hybrid & Tuning Models (GAS_DEMAND)

**Date:** 2026-03-06
**Dataset:** gas demand weather synthetic.csv (123,543 rows, 29 groups)
**File ID:** 8beb329b-4f8c-4279-958e-2ca6af9c2332

## Summary

| Test ID | Description | Status | Outputs | Coefficients | Stats | Duration | Notes |
|---------|------------|--------|---------|--------------|-------|----------|-------|
| 4A-orig | arima_boost + prophet_boost (engine=statsmodels, nested) | FAIL | 0 | 0 | 0 | <5s | Wrong engine name: `statsmodels` not registered for hybrid models |
| 4A-retry | Same with fixed lags format, still engine=statsmodels | FAIL | 0 | 0 | 0 | <5s | `local variable 'warnings' referenced before assignment` in workflow_executor.py |
| 4A-std | arima_boost (engine=statsmodels, standard mode) | FAIL | 0 | 0 | 0 | <5s | `No engine registered for model_type='arima_boost', engine='statsmodels'` |
| **4A-final** | **arima_boost + prophet_boost (engine=hybrid_arima_xgboost / hybrid_prophet_xgboost, nested)** | **PASS** | **236,130** | **2,030** | **1,653** | **~8 min** | Both models fitted across 29 groups |
| **4B** | **boost_tree (engine=xgboost) + tune_grid, standard mode** | **PASS** | **118,471** | **14** | **13** | **~1 min** | Tuning ran; no tune_landscape in response |

## Test 4A -- Hybrid Boost Models (Nested, 29 Groups)

### Final Successful Run (4A-final)

**Job ID:** 307668c6-428a-41f4-aaa2-b8d1a831cdd1
**Configuration:**
- Models: `arima_boost` (engine: `hybrid_arima_xgboost`), `prophet_boost` (engine: `hybrid_prophet_xgboost`)
- Recipe: `step_lag(lags=1,7,14)` + `step_naomit()`
- Fit mode: nested (29 groups)
- trees: 30

**Results:**
- Outputs: 236,130 rows
- Coefficients: 2,030
- Stats: 1,653 (train + test + metadata across 29 groups x 2 models)
- CV Results: 58
- Workflow Errors: 0

**Sample Metrics (arima_boost):**

| Group | Split | RMSE |
|-------|-------|------|
| Austria | train | 1.154 |
| Austria | test | 1.337 |
| Belgium | train | 2.047 |
| Belgium | test | 2.355 |
| Bulgaria | train | 0.423 |
| Bulgaria | test | 0.550 |

### Earlier Failures

1. **Engine name issue:** `arima_boost` requires engine `hybrid_arima_xgboost`, not `statsmodels`. The task instructions specified `"engine": "statsmodels"` which is incorrect.
2. **`warnings` variable bug:** When the backend tries to resolve engine name `statsmodels` for `arima_boost` in nested mode, it hits `local variable 'warnings' referenced before assignment` in `workflow_executor.py` -- a genuine backend bug.
3. **lags parameter format:** `"[1, 7, 14]"` (JSON string with brackets) is parsed as a string literal. Must use `"1,7,14"` (comma-separated) for the backend to parse correctly.
4. **Job loss:** One hybrid job (11c83b77) was lost entirely when a second workflow was submitted while the first was running. No result file on disk, job ID not found in status endpoint.

## Test 4B -- XGBoost with Tuning (Standard Mode)

**Job ID:** 037648cf-5b9c-469f-9e8d-8aaa782b941b
**Configuration:**
- Model: `boost_tree` (engine: `xgboost`)
- Tuning: `tune_grid` with grid_levels=3
- Tunable params: `trees` (range 50-200), `tree_depth` (range 3-8)
- Recipe: `step_normalize(all_numeric_predictors)`
- Fit mode: standard (no groups)

**Results:**
- Outputs: 118,471 rows
- Coefficients: 14 (feature importance)
- Stats: 13 (train metrics only)
- CV Results: 13
- Workflow Errors: 0

**Metrics (train):**

| Metric | Value |
|--------|-------|
| RMSE | 0.835 |
| MAE | 0.547 |
| MAPE | 200.29 |
| SMAPE | 115.83 |
| R-squared | 0.302 |
| MDA | 60.07 |

**Observations:**
- Tuning metadata shows `tuning_method: "tune_grid"` but no `tune_landscape` data was returned
- `n_trees=100` in stats (default, not a tuned value) -- tuning may not have changed the default
- Only train-split metrics returned (no test-split stats)
- High MAPE (200%) suggests the data has values near zero where MAPE inflates

## Bugs Found

| # | Severity | Description | Location |
|---|----------|-------------|----------|
| 1 | HIGH | `local variable 'warnings' referenced before assignment` when hybrid model engine name doesn't match | `workflow_executor.py` (nested fit path) |
| 2 | MEDIUM | No engine validation at submission time -- invalid engine names are silently accepted, fail only at runtime | `/api/workflow/run` |
| 3 | MEDIUM | `step_lag` params `lags` cannot accept JSON list format `"[1, 7, 14]"` -- must use `"1,7,14"` | `workflow_executor.py` step parsing |
| 4 | LOW | `tune_landscape` not populated in results even when `tune_grid` is used | `workflow_executor.py` tuning path |
| 5 | LOW | No test-split metrics returned for standard-mode tuning runs | `workflow_executor.py` evaluation path |
| 6 | LOW | Concurrent workflow submissions can cause in-flight jobs to be lost | Backend job management |
