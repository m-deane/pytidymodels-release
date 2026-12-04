# E2E Test Report: Time Series Models with REFINERY Data

**Agent**: ts-refinery-tester (Agent #2)
**Dataset**: refinery_margins.csv (1920 rows, 10 groups by country, 19 columns)
**File ID**: `e630f5be-17d8-4ab6-bf13-fb5a336c9944`
**Date**: 2026-03-06
**Backend**: http://localhost:8000

## API Note
Routes are `/api/data/...` and `/api/workflow/...` (not `/api/v1/...`).
Workflow execution endpoint is `/api/workflow/run` (not `/api/v1/workflow/execute`).

---

## Test 2A: ARIMA + Prophet (bare recipe, nested fit by country)

| Field | Value |
|-------|-------|
| **Test ID** | 2A |
| **Status** | PASS |
| **Models** | arima_reg (statsmodels), prophet_reg (prophet) |
| **Recipe** | bare_recipe (no steps) |
| **Fit Mode** | nested by country (10 groups) |
| **Job ID** | `0e826918-cb5c-455d-8618-27852e596efc` |
| **Outputs** | 3840 rows |
| **Coefficients** | 240 rows |
| **Stats** | 560 rows |
| **CV Results** | 20 rows |
| **Workflow Errors** | 0 |
| **Duration** | ~15s |

**Notes**: Both ARIMA and Prophet fitted successfully across all 10 country groups. Full outputs with actuals, fitted, forecast, residuals, and split columns. Stats include rmse, mae, mape, smape for both train and test splits.

---

## Test 2B: ETS + STL with Lag Features

### Attempt 1: lags passed as string `"[1, 3, 6]"`

| Field | Value |
|-------|-------|
| **Test ID** | 2B-attempt1 |
| **Status** | PARTIAL FAIL |
| **Job ID** | `5a8fb2e3-9ebe-4487-b339-d4b9fc55f012` |
| **Outputs** | 1920 rows (STL only) |
| **Coefficients** | 20 rows |
| **Stats** | 250 rows |
| **Workflow Errors** | 1 |
| **Error** | `Step skipped: step_lag -- invalid literal for int() with base 10: '[1'` |

**Bug Found**: The backend's step_lag parameter parser cannot handle the bracket-enclosed list format `"[1, 3, 6]"`. It tries to parse `[1` as an integer. The frontend sends lags in this format.

### Attempt 2: lags passed as comma-separated `"1,3,6"`

| Field | Value |
|-------|-------|
| **Test ID** | 2B-attempt2 |
| **Status** | PARTIAL PASS (STL only) |
| **Job ID** | `236524c3-89c0-4c28-b638-14c1f5d03370` |
| **Outputs** | 1860 rows (STL only) |
| **Coefficients** | 20 rows |
| **Stats** | 250 rows |
| **Workflow Errors** | 0 |
| **Models Found** | stl_reg only |

**Bug Found**: ETS (exp_smoothing) is silently dropped from the workflow set. No error is reported but the model never appears in outputs or stats. Only STL ran successfully.

### Attempt 3: ETS alone with additive seasonality, bare recipe

| Field | Value |
|-------|-------|
| **Test ID** | 2C |
| **Status** | FAIL |
| **Job ID** | `cd303241-235b-4f3b-907f-97af7689af7c` |
| **Error** | `No valid models could be created` |

**Bug Found**: ETS (exp_smoothing) with `season` parameter fails at model creation stage. The backend cannot create the model spec. This is likely a parameter mapping issue in the workflow executor for exp_smoothing params.

---

## Summary Table

| Test ID | Models | Recipe | Status | Outputs | Coefficients | Stats | Errors | Duration |
|---------|--------|--------|--------|---------|-------------|-------|--------|----------|
| 2A | arima_reg + prophet_reg | bare | PASS | 3840 | 240 | 560 | 0 | ~15s |
| 2B-1 | exp_smoothing + stl_reg | lag (bracket format) | PARTIAL FAIL | 1920 | 20 | 250 | 1 | ~20s |
| 2B-2 | exp_smoothing + stl_reg | lag (comma format) | PARTIAL PASS | 1860 | 20 | 250 | 0 | ~25s |
| 2C | exp_smoothing only | bare | FAIL | 0 | 0 | 0 | 1 | ~2s |

---

## Bugs Found

### BUG-2A: step_lag parameter parsing fails with bracket format
- **Severity**: Medium
- **Location**: Backend workflow_executor.py step parameter parsing
- **Input**: `{"lags": "[1, 3, 6]"}`
- **Expected**: Parse brackets and create lag features for periods 1, 3, 6
- **Actual**: `invalid literal for int() with base 10: '[1'`
- **Impact**: Frontend sends lags in bracket format; step is silently skipped

### BUG-2B: exp_smoothing (ETS) model creation fails
- **Severity**: High
- **Location**: Backend model creation in workflow_executor.py
- **Input**: `{"model_type": "exp_smoothing", "engine": "statsmodels", "params": {"season": "multiplicative", "season_period": 12}}`
- **Expected**: Create valid ETS model spec
- **Actual**: "No valid models could be created" (standalone) or silently dropped (in workflow set)
- **Impact**: ETS cannot be used through the dashboard at all

### BUG-2C: ETS silently dropped from workflow set (no error reported)
- **Severity**: Medium
- **Location**: Backend workflow set creation/execution
- **When**: ETS paired with another model in a workflow set
- **Expected**: Error should be reported in workflow_errors
- **Actual**: ETS is silently excluded; only the other model runs

---

## Passing Tests Detail

### Test 2A: ARIMA + Prophet verified working end-to-end
- Upload CSV -> Build workflow -> Execute nested fit -> Poll status -> Fetch results
- Both models produce full outputs (actuals, fitted, forecast, residuals) for all 10 countries
- Stats include train/test metrics for all groups
- Coefficients available (ARIMA parameters + Prophet components)
- CV results present (20 rows = 2 models x 10 groups)
