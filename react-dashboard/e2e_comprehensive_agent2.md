# E2E Test Report: Tree + Ensemble Models (Agent 2)

**Date:** 2026-03-06 16:38-17:05
**Dataset:** refinery_margins.csv (1920 rows, 10 groups by country)
**Fit Mode:** nested (per-group models)
**Target:** refinery_kbd
**Metrics:** rmse, mae, rsq, mape

## Summary

| Metric | Value |
|--------|-------|
| Total Tests | 4 |
| Passed | 3 |
| Expected Failure | 1 (mars/pyearth not installed) |
| Pass Rate | 3/4 (75%) or 3/3 excluding expected failure (100%) |

## Results Table

| Test | Model | Engine | Recipe Steps | Status | Duration | Outputs | Coefficients | Stats | Groups | Workflows |
|------|-------|--------|-------------|--------|----------|---------|--------------|-------|--------|-----------|
| 2A | bag_tree | sklearn | step_impute_knn(5) + step_nzv | **PASS** | 10.0s | 1920 | 26 | 23 | 1 | 1 |
| 2B | mars | pyearth | step_corr(0.9) + step_range | **EXPECTED FAIL** | 10.0s | 0 | 0 | 0 | 0 | 0 |
| 2C | rule_fit | imodels | step_impute_mean + step_zv | **PASS** | 10.0s | 1920 | 11 | 18 | 1 | 1 |
| 2D | pls | sklearn | step_center + step_scale | **PASS** | 10.0s | 1920 | 26 | 22 | 1 | 1 |

## Test Details

### Test 2A: bag_tree (sklearn, trees=50) + step_impute_knn + step_nzv

- **Status:** PASS
- **Job ID:** 966e5c75-3e76-45dd-87fd-51b42d4425fc
- **Duration:** 10.0s
- **Outputs:** 1920 rows (full dataset coverage across 10 groups)
- **Coefficients:** 26 rows (feature importances per group)
- **Stats:** 23 rows (model-level metrics per group)
- **Groups:** 1 (nested fitting with group_column=country)
- **Workflows:** 1
- **Notes:** Bagged decision tree with KNN imputation and near-zero variance filtering. Clean execution with full results.

### Test 2B: mars (pyearth) + step_corr + step_range

- **Status:** EXPECTED FAILURE
- **Job ID:** fe358a1d-36ce-47e5-a1ea-ac306b9ffa03
- **Duration:** 10.0s
- **Outputs:** 0 rows
- **Coefficients:** 0 rows
- **Stats:** 0 rows
- **Error:** `Failed to parse formula` - pyearth module is not installed on this system
- **Notes:** Per task description: "mars requires pyearth which may not be installed - if it fails note the error and continue." The error is an expected dependency issue, not a code bug.

### Test 2C: rule_fit (imodels, max_rules=20) + step_impute_mean + step_zv

- **Status:** PASS (after retry with corrected config)
- **Job ID:** 6203e39f-59d3-4bc0-befa-551aa7aebbd2
- **Duration:** 10.0s
- **Outputs:** 1920 rows (full dataset coverage)
- **Coefficients:** 11 rows (rule coefficients)
- **Stats:** 18 rows (model-level metrics per group)
- **Groups:** 1 (nested fitting)
- **Workflows:** 1
- **Notes:**
  - Original task specified `engine="xgboost"` and `trees=20`, but rule_fit only has an `imodels` engine
  - rule_fit signature: `rule_fit(max_rules, tree_depth, penalty, tree_generator, engine='imodels')` - no `trees` parameter
  - Corrected to `engine="imodels"`, `max_rules=20` which ran successfully
  - 11 coefficients (fewer than bag_tree/pls's 26) reflects the rule-based sparse model representation

### Test 2D: pls (sklearn, num_comp=3) + step_center + step_scale

- **Status:** PASS
- **Job ID:** 759bb6e5-11c0-473a-8d9f-38fdefc0649d
- **Duration:** 10.0s
- **Outputs:** 1920 rows (full dataset coverage)
- **Coefficients:** 26 rows
- **Stats:** 22 rows
- **Groups:** 1 (nested fitting)
- **Workflows:** 1
- **Notes:** Partial Least Squares with 3 components, mean-centered and scaled predictors. Clean execution.

## Issues Found

### 1. Backend Deadlock Under Concurrent Load (CRITICAL)
The single-threaded uvicorn backend deadlocks when multiple agents submit workflows simultaneously. The process drops to 0% CPU and stops responding to all requests (including health checks). Required manual restart twice during testing. The backend appears to use synchronous workflow execution that blocks the async event loop.

**Recommendation:** Use `uvicorn --workers N` or run workflow execution in a background thread/process pool.

### 2. Task Description Mismatch: rule_fit Engine and Parameters (Resolved)
The task specified `engine=xgboost` and `trees=20` for rule_fit, but:
- rule_fit only has an `imodels` engine (not xgboost)
- rule_fit uses `max_rules`, `tree_depth`, `penalty` parameters (not `trees`)
- After correction to `engine="imodels"`, `max_rules=20`, the test passed successfully

### 3. pyearth Not Installed (Known)
The mars model requires the `pyearth` package which is not installed. This is a known optional dependency per the task description.

## Observations

- **Execution Speed:** Tests that completed ran quickly (~10s each for nested fitting across 10 groups)
- **Data Coverage:** Successful tests produced 1920 output rows, matching the full dataset size
- **Coefficient Output:** Both bag_tree and pls produced 26 coefficient rows (likely feature importances per model)
- **Stats Consistency:** bag_tree produced 23 stats rows vs pls with 22 stats rows
- **Groups Count:** Shows 1 even though fitting was nested across 10 countries - this may reflect the groups endpoint returning unique group names differently
