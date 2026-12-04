# E2E Recipe Test Report - Agent 2: Transformation & Scaling Steps

**Date:** 2026-03-06
**Dataset:** refinery_margins.csv (1920 rows, 10 country groups, monthly 2006-2021)
**File ID:** `d0baa615-2a98-40dc-bbbc-b8bb011a42af`
**Backend:** http://localhost:8000

## Summary

| Test | Steps | Model | Status | Outputs | Coefficients | Stats | Errors |
|------|-------|-------|--------|---------|--------------|-------|--------|
| 2A | step_sqrt + step_inverse | linear_reg (sklearn) | PASS | 1920 | 27 | 22 | 0 |
| 2B | step_percentile + step_discretize | decision_tree (sklearn) | FAIL | 0 | 0 | 0 | 1 |
| 2C | step_cut + step_bin | decision_tree (sklearn) | FAIL | 0 | 0 | 0 | 1 |
| 2D | step_winsorizer + step_outlier | rand_forest (sklearn, trees=50) | PASS | 1920 | 28 | 23 | 0 |
| 2E | step_yeojohnson | linear_reg (sklearn) | PASS | 1920 | 27 | 22 | 0 |

**Overall: 3 PASS / 2 FAIL**

## Test Details

### Test 2A: step_sqrt + step_inverse - PASS
- **Job ID:** `0d0c36ac-0239-4e96-9491-a4d457ac9435`
- **Steps:** step_sqrt on [brent, dubai, wti], step_inverse on [brent] (offset=0)
- **Model:** linear_reg (sklearn)
- **Key Metrics:** RMSE=207.19, MAE=126.00, R2 from stats
- **Notes:** Both steps applied successfully. sqrt requires non-negative (brent/dubai/wti are always positive). inverse(brent) = 1/brent, brent always >0.

### Test 2B: step_percentile + step_discretize - FAIL
- **Job ID:** `8f6a2385-640e-443a-a333-99a9b1df988e`
- **Steps:** step_percentile on [brent, dubai], step_discretize on [wti] (num_breaks=4)
- **Model:** decision_tree (sklearn)
- **Error:** `New factor levels found in 'wti': {nan}. Expected levels: {'bin_1', 'bin_2', 'bin_3', 'bin_4'}`
- **Root Cause:** `step_discretize` creates categorical bins on training data. During prediction (forge), test-set values that fall outside training bin edges produce NaN bin labels, which are not in the learned factor levels. The formulaic blueprint's `forge()` then raises an error about unknown factor levels.
- **Fix Suggestion:** `step_discretize` should handle out-of-range values by assigning them to the nearest edge bin (first or last bin), or the forge step should accept NaN as a valid level.

### Test 2C: step_cut + step_bin - FAIL
- **Job ID:** `e1a8e24c-c559-4a86-9737-604212c7edca`
- **Steps:** step_cut on [brent] (breaks=5), step_bin on [dubai] (num_breaks=4, method=quantile)
- **Model:** decision_tree (sklearn)
- **Error:** `argument of type 'int' is not iterable`
- **Root Cause:** `step_cut` expects `breaks` as a `dict` mapping column names to lists of breakpoints (e.g., `{"brent": [20, 40, 60, 80]}`), but the backend's `workflow_executor.py` passes `breaks=5` (an integer) directly from the JSON config. The step implementation then tries to iterate over the integer.
- **Fix Suggestion:** The backend should either:
  1. Convert integer breaks to automatic quantile breakpoints (e.g., `np.linspace(min, max, breaks+1)`)
  2. Or require the frontend to send explicit breakpoint lists and validate the input format

### Test 2D: step_winsorizer + step_outlier - PASS
- **Job ID:** `af4282a1-3d12-416c-9992-3424fba6264b`
- **Steps:** step_winsorizer on [brent, dubai, wti] (IQR, fold=1.5), step_outlier on [brent, dubai] (IQR, flag strategy, factor=1.5)
- **Model:** rand_forest (sklearn, trees=50)
- **Key Metrics:** RMSE=46.74, MAE=26.76, R2=0.999
- **Notes:** First attempt with empty columns `{}` for step_winsorizer caused a silent job failure (job_id not found on status check). Retry with explicit columns succeeded. The backend should validate that columns are not empty before submitting the job.
- **Note on step_outlier:** strategy="flag" adds boolean outlier indicator columns rather than removing rows, which is why it works well with downstream models.

### Test 2E: step_yeojohnson - PASS
- **Job ID:** `0be69e79-7f4c-4402-af44-de1d047e5ad9`
- **Steps:** step_yeojohnson on [brent, dubai, wti]
- **Model:** linear_reg (sklearn)
- **Key Metrics:** RMSE=207.21, MAE=125.96
- **Notes:** Yeo-Johnson transformation applied successfully. Unlike Box-Cox, Yeo-Johnson handles both positive and negative values. Metrics are very similar to Test 2A (sqrt+inverse), suggesting these crude oil columns don't have strong skewness that would benefit from power transforms.

## Bugs Found

### BUG-2B: step_discretize NaN levels on test set (MEDIUM)
- **Location:** `py_recipes/recipe.py` (step_discretize bake method) and/or `py_hardhat/forge.py`
- **Issue:** When test data values fall outside training bin edges, they produce NaN labels which are rejected as unknown factor levels by forge()
- **Impact:** Any workflow using step_discretize will fail at prediction time if test data has values outside the training range
- **Severity:** MEDIUM - affects step_discretize usability in production workflows

### BUG-2C: step_cut breaks parameter type mismatch (HIGH)
- **Location:** `react-dashboard/backend/services/workflow_executor.py` line ~1144
- **Issue:** Backend passes `breaks` as integer directly; step_cut expects dict of column -> breakpoint lists
- **Impact:** step_cut will always fail through the dashboard API with integer breaks
- **Severity:** HIGH - step_cut is completely non-functional through the dashboard

### BUG-2D-minor: Empty columns causes silent job failure (LOW)
- **Location:** `react-dashboard/backend/services/workflow_executor.py` (column resolution)
- **Issue:** Submitting a step with empty columns `{}` causes the job to fail silently (job_id not found on status check, no error returned)
- **Impact:** Users get no error feedback when they forget to specify columns
- **Severity:** LOW - user error, but should have better error handling
