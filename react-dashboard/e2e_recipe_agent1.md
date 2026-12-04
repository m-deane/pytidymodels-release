# E2E Recipe Step Test Report: Agent 1 - Imputation & NA Handling

**Date:** 2026-03-06
**Dataset:** refinery_margins.csv (1920 rows, 10 country groups, 192 per group, monthly 2006-2021)
**File ID:** d0baa615-2a98-40dc-bbbc-b8bb011a42af
**Backend:** http://localhost:8000
**API Prefix:** /api/ (NOT /api/v1/)

## Test Results Summary

| Test | Steps | Model | Status | Duration | Outputs | Coefficients | Stats | CV | Errors |
|------|-------|-------|--------|----------|---------|--------------|-------|----|--------|
| 1A | step_impute_linear + step_impute_roll + step_naomit | linear_reg (sklearn) | PASS | 10.0s | 1920 | 27 | 22 | 20 | 0 |
| 1B | step_indicate_na + step_naomit | decision_tree (sklearn) | PASS | 10.0s | 1920 | 26 | 23 | 20 | 0 |
| 1C | step_novel + step_other + step_unknown + step_dummy | linear_reg (sklearn) | EXPECTED_FAIL | 10.0s | 1920 | 19 | 22 | 20 | 2 |
| 1D | step_integer | decision_tree (sklearn) | PASS | 10.0s | 1920 | 18 | 23 | 20 | 0 |

**Overall: 3 PASS, 1 EXPECTED_FAIL (confirmed bugs)**

## Detailed Results

### Test 1A: step_impute_linear + step_impute_roll (PASS)
- **Job ID:** 4021df32-d261-4236-8e22-2eac8d9927a3
- **Config:** step_impute_linear({}), step_impute_roll(window=5, statistic="median"), step_naomit({})
- **Result:** Clean pass. All 1920 rows returned. Steps are no-ops on clean data but execute without error.
- **Notes:** 27 coefficients (17 numeric predictors + country dummies), 22 stats rows, 20 CV results (10 groups x 2 metrics)

### Test 1B: step_indicate_na (PASS)
- **Job ID:** 25c79d52-33dc-407a-b398-fcd342656d72
- **Config:** step_indicate_na({}), step_naomit({})
- **Result:** Clean pass. Decision tree model with 26 coefficients (feature importances). 23 stats rows.
- **Notes:** step_indicate_na creates binary NA indicator columns for all predictors. No NAs exist in this dataset, so indicators are all 0 but step executes correctly.

### Test 1C: step_novel + step_other + step_unknown + step_dummy (EXPECTED_FAIL)
- **Job ID:** d9e090d2-2f24-44ee-9320-798f35366f4e
- **Config:** step_novel({}), step_other(threshold=0.05, other_value="other"), step_unknown(new_level="unknown"), step_dummy({})
- **Result:** Workflow completed but with 2 skipped steps (step_other and step_unknown). step_novel and step_dummy worked fine.
- **Errors:**
  1. `Step skipped: step_other - Recipe.step_other() got an unexpected keyword argument 'other'`
  2. `Step skipped: step_unknown - Recipe.step_unknown() got an unexpected keyword argument 'new_level'`
- **Root cause:** Parameter name mismatches in `workflow_executor.py`:

#### Bug 1: step_other param mismatch
- **File:** `react-dashboard/backend/services/workflow_executor.py:1136-1137`
- **Code:** `recipe.step_other(columns=cols, threshold=threshold, other=other_value)`
- **Expected:** `recipe.step_other(columns=cols, threshold=threshold, other_label=other_value)`
- **Python API:** `step_other(columns, threshold=0.05, other_label="other")` (recipe.py:1629-1633)
- **Also wrong in:** `react-dashboard/backend/api/routes/recipes.py:316` - StepDefinition has `"other"` instead of `"other_label"`
- **Frontend correct:** `recipeSteps.ts:296` correctly uses `other_label`

#### Bug 2: step_unknown param mismatch
- **File:** `react-dashboard/backend/services/workflow_executor.py:1139-1140`
- **Code:** `recipe.step_unknown(columns=cols, new_level=new_level)`
- **Expected:** `recipe.step_unknown(columns=cols, unknown_label=new_level)`
- **Python API:** `step_unknown(columns, unknown_label="_unknown_")` (recipe.py:1667-1670)
- **Also wrong in:** `react-dashboard/backend/api/routes/recipes.py:325` - StepDefinition has `"new_level"` instead of `"unknown_label"`
- **Frontend correct:** `recipeSteps.ts:318` correctly uses `unknown_label`

#### Additional Bug Found: step_novel param in recipes.py route
- **File:** `react-dashboard/backend/api/routes/recipes.py:1863`
- **Code:** `recipe.step_novel(columns=cols, new_level=params.get("new_level", "new"))`
- **Expected:** `recipe.step_novel(columns=cols, novel_label=params.get("novel_label", "new"))`
- **Python API:** `step_novel(columns, novel_label="new")` (recipe.py:1649-1652)
- **Note:** This bug only affects the `/api/recipes/bake` route, NOT the workflow executor (which passes no custom params for step_novel)

### Test 1D: step_integer (PASS)
- **Job ID:** 76bc2907-fae0-4f5d-8c7a-38252f0d12f0
- **Config:** step_integer(columns={"all_of": ["country"]})
- **Result:** Clean pass. Decision tree with 18 coefficients. Country column converted from categorical to integer encoding.
- **Notes:** Explicit column selector `all_of: ["country"]` works correctly.

## Bugs Found

| # | Severity | Location | Description | Fix |
|---|----------|----------|-------------|-----|
| 1 | HIGH | workflow_executor.py:1137 | step_other passes `other=` instead of `other_label=` | Change `other=other_value` to `other_label=other_value` |
| 2 | HIGH | workflow_executor.py:1140 | step_unknown passes `new_level=` instead of `unknown_label=` | Change `new_level=new_level` to `unknown_label=new_level` |
| 3 | MEDIUM | recipes.py:316 | StepDefinition param name `"other"` should be `"other_label"` | Change key to `"other_label"` |
| 4 | MEDIUM | recipes.py:325 | StepDefinition param name `"new_level"` should be `"unknown_label"` | Change key to `"unknown_label"` |
| 5 | MEDIUM | recipes.py:1863 | step_novel passes `new_level=` instead of `novel_label=` | Change to `novel_label=params.get("novel_label", "new")` |
| 6 | LOW | workflow_executor.py:1136 | step_other reads `other_value` from params but frontend sends `other_label` | Change `step_params.get("other_value", "other")` to `step_params.get("other_label", "other")` |

## Environment Notes
- All tests completed in ~10s each (fast execution)
- CV type "none" falls back to vfold_cv(v=5) - this is by design (logged warning in backend)
- Backend correctly surfaces step errors as `workflow_errors` array in results JSON
- Steps that fail are gracefully skipped, allowing the workflow to still complete with remaining steps
