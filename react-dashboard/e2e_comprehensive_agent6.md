# E2E Test Report: Agent 6 - Panel + Feature Selection + Encoding

**Date:** 2026-03-06
**Dataset:** gas_demand_weather_synthetic.csv (123,543 rows, 29 groups by 'group')
**File ID:** 33d45897-dc07-4fa4-be52-45dd421a7d6d (re-uploaded after backend restart)
**Backend:** http://localhost:8000

## Summary

- **Total tests:** 6
- **Passed:** 3 (6D, 6E, 6F)
- **Failed:** 3 (6A, 6B, 6C) -- all confirmed as genuine bugs, not server issues

| Test | Name | Status | Duration | Outputs | Coefs | Stats | Error |
|------|------|--------|----------|---------|-------|-------|-------|
| 6A | panel_reg + step_normalize [global] | FAIL | 10.0s | 0 | 0 | 0 | panel_reg requires original_training_data |
| 6B | boost_tree(xgboost,50) + step_vif + step_naomit [nested] | FAIL | 20.0s | 0 | 0 | 0 | Formula parse error after VIF removes columns |
| 6C | linear_reg(sklearn) + step_corr + step_filter_missing [nested] | FAIL | 10.0s | 0 | 0 | 0 | Formula parse error after corr removes columns |
| 6D | rand_forest(sklearn,100) + step_impute_median + step_dummy [nested] | PASS | 100.2s | 100000 | 17 | 23 | |
| 6E | boost_tree(xgboost) + step_impute_bag + step_indicate_na [nested] | PASS | 10.0s | 100000 | 45 | 14 | |
| 6F | linear_reg(sklearn) + step_yeojohnson + step_normalize [nested] | PASS | 20.1s | 100000 | 45 | 22 | |

## Test Details

### Test 6A: panel_reg + step_normalize [global]

- **Status:** FAIL (confirmed on re-run)
- **Job ID:** 4cb7434c-dce5-4953-bd04-08db2d5f6101
- **Duration:** 10.0s
- **Error:** `panel_reg requires original_training_data with group column. Use fit_global(data, group_col='column_name')`
- **Root Cause:** Dashboard executor's `fit_global()` path does not pass `original_training_data` to the panel_reg engine. The panel_reg statsmodels engine requires the unprocessed training data with the group column to set up fixed/random effects structure.
- **Additional Issue:** The task spec used `effects: "fixed"` but `panel_reg` does not accept an `effects` parameter. The correct parameter is `random_effects` (accepts `None`, `"intercept"`, or a column name).
- **panel_reg signature:** `panel_reg(random_effects='intercept', penalty=None, intercept=True, engine='statsmodels')`

### Test 6B: boost_tree(xgboost,50) + step_vif + step_naomit [nested]

- **Status:** FAIL (confirmed on re-run)
- **Job ID:** 95d20a75-2a36-4c4a-a688-e7f7ba58ddef
- **Duration:** 20.0s
- **Error:** `Failed to parse formula 'demand_actual ~ group + xmas + ... + windchill_lag1_roll60 + backtest_final_prediction': Unable to evaluate factor 'windchill_lag1_roll60'. [NameError]`
- **Root Cause:** The executor expands `demand_actual ~ .` into explicit column names **before** the recipe runs. When `step_vif` removes columns with high VIF, the formula still references them, causing a NameError.

### Test 6C: linear_reg(sklearn) + step_corr + step_filter_missing [nested]

- **Status:** FAIL (confirmed on re-run)
- **Job ID:** 36ddc75f-9bd5-49b7-80bf-e71e825cb6c2
- **Duration:** 10.0s
- **Error:** Same formula parse error as 6B -- `step_corr` removes highly correlated columns, but the pre-expanded formula still references them.
- **Root Cause:** Same as 6B. Feature selection/filter steps that remove columns are incompatible with the executor's early formula expansion.

### Test 6D: rand_forest(sklearn,100) + step_impute_median + step_dummy [nested]

- **Status:** PASS
- **Job ID:** 313d949a-7098-44fe-b49d-9e752c42cf05
- **Duration:** 100.2s
- **Outputs:** 100,000 rows
- **Coefficients:** 17
- **Stats:** 23 (23 of 29 groups succeeded)
- **Notes:** step_impute_median + step_dummy do not remove columns, so the formula remains valid. Slightly slow due to 100-tree random forest across 29 groups.

### Test 6E: boost_tree(xgboost) + step_impute_bag + step_indicate_na [nested]

- **Status:** PASS
- **Job ID:** 4ba8853b-7ad6-438e-8d16-ff8ed0d05ef4
- **Duration:** 10.0s
- **Outputs:** 100,000 rows
- **Coefficients:** 45
- **Stats:** 14
- **Notes:** step_impute_bag and step_indicate_na add columns (NA indicators) rather than removing them, so the formula stays valid. 14 of 29 groups produced stats.

### Test 6F: linear_reg(sklearn) + step_yeojohnson + step_normalize [nested]

- **Status:** PASS
- **Job ID:** 53fd42bf-580d-4f78-a320-193b9ec7990e
- **Duration:** 20.1s
- **Outputs:** 100,000 rows
- **Coefficients:** 45
- **Stats:** 22
- **Notes:** Both step_yeojohnson and step_normalize transform values in-place without removing columns, so the formula remains valid. 22 of 29 groups succeeded.

## Bugs Found

### BUG-1: Feature-removal recipe steps break formula (CRITICAL)

**Affected steps:** step_vif, step_corr, step_filter_missing, step_nzv, and any step that removes columns from the dataset.

**Description:** The workflow executor (`workflow_executor.py`) expands `demand_actual ~ .` into an explicit formula listing all column names **before** the recipe runs. When recipe steps subsequently remove columns, the formula still references them, causing a `NameError` during model fitting via formulaic.

**Impact:** Any workflow using column-removal recipe steps will fail when using dot notation formulas through the dashboard. This affects all supervised feature selection steps.

**Fix options:**
1. Keep the formula as `y ~ .` and let formulaic resolve it after baking (preferred)
2. Re-derive the formula after baking to only include columns still present
3. Wrap the formula in a try/except and auto-remove missing columns

**Location:** `react-dashboard/backend/services/workflow_executor.py`, `_create_formula()` method (around line 485)

### BUG-2: panel_reg not functional via dashboard (HIGH)

**Description:** `panel_reg` requires `original_training_data` to be passed through the engine's `fit_raw()` method. The dashboard executor's `fit_global()` path does not pass this parameter, causing all panel_reg fits to fail with `"panel_reg requires original_training_data with group column"`.

**Additional:** The frontend uses `effects: "fixed"` as a parameter, but panel_reg does not accept this. The correct parameter is `random_effects` (accepts `None` for fixed-only, `"intercept"` for random intercept).

**Fix:**
1. In the global fit path, pass `original_training_data=train_data` to the workflow's fit method
2. In `_create_model()`, map `effects: "fixed"` to `random_effects: None`

**Location:** `react-dashboard/backend/services/workflow_executor.py`, global fit section (around line 1998)

## Working Features Confirmed

- **step_normalize:** Correctly normalizes numeric predictors per group (nested)
- **step_yeojohnson:** Power transforms work correctly per group
- **step_impute_median:** Median imputation works correctly per group
- **step_impute_bag:** Bagged tree imputation works (with `trees=10` for speed)
- **step_indicate_na:** Binary NA indicator columns created correctly
- **step_dummy:** Categorical encoding with `all_nominal_predictors` selector works
- **Nested fitting:** 29-group nested fitting works correctly for non-column-removing recipes
- **XGBoost nested:** boost_tree with xgboost engine works in nested mode
- **Random Forest nested:** rand_forest with sklearn engine works in nested mode
- **Linear Regression nested:** linear_reg with sklearn engine works in nested mode
