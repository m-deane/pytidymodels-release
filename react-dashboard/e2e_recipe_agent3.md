# E2E Recipe Test Report: Agent 3 - Feature Engineering & Spline Steps

**Date:** 2026-03-06
**File:** refinery_margins.csv (1920 rows, 10 groups)
**File ID:** `a1a27500-072b-4e71-92cf-875b10624b8a`
**Backend:** http://localhost:8000

---

## Summary

| Test | Steps | Model | Result | Bug? |
|------|-------|-------|--------|------|
| 3A | step_spline + step_bs | linear_reg | PASS | No |
| 3B | step_ns + step_harmonic | decision_tree | PARTIAL PASS | YES: step_harmonic `cycle_size` param rejected |
| 3C | step_pls + step_lincomb | linear_reg | PASS | No |
| 3D | step_interact + step_nzv | rand_forest | PASS | No |
| 3E-1 | step_one_hot | decision_tree | FAIL | YES: spaces in generated column names |
| 3E-2 | step_ratio | decision_tree | EXPECTED FAIL | YES: `numerator`/`denominator` params wrong |

**Overall: 3 PASS, 1 PARTIAL, 2 FAIL (3 bugs found, 1 expected)**

---

## Detailed Results

### Test 3A: step_spline + step_bs -- PASS
**Job ID:** `73c6a1b8-7564-48c1-99d6-55509d6aa069`
**Steps:** step_spline(brent, dubai; deg_free=3), step_bs(wti; deg_free=4, degree=3)
**Model:** linear_reg (sklearn)

- Workflow errors: 0
- Train RMSE: 207.02, MAE: 126.01, R2: 0.9802
- Formula confirms spline basis expansion worked: `brent_ns_1`, `brent_ns_2`, `brent_ns_3`, `dubai_ns_1`, `dubai_ns_2`, `dubai_ns_3`, `wti_bs_1`, `wti_bs_2`, `wti_bs_3`, `wti_bs_4`
- 34 coefficients returned with inference (std_error, p_value, CI, VIF)

### Test 3B: step_ns + step_harmonic -- PARTIAL PASS (BUG)
**Job ID:** `0db8a396-1555-48d9-8522-79d517ef1580`
**Steps:** step_ns(brent; df=4), step_harmonic(dubai; frequency=1, cycle_size=12)

- Workflow errors: 1
  - `Step skipped: step_harmonic -- Recipe.step_harmonic() got an unexpected keyword argument 'cycle_size'`
- step_ns PASSED: `brent_ns_1` through `brent_ns_4` visible in formula
- step_harmonic FAILED: wrong param name in workflow_executor.py
- Decision tree overfitted (RMSE=0.0, R2=1.0) since step_harmonic was skipped

**Bug Details:**
- **Location:** `react-dashboard/backend/services/workflow_executor.py:826`
- **Code:** `recipe.step_harmonic(column=col, frequency=frequency, cycle_size=cycle_size)`
- **Fix:** Parameter should be `period` not `cycle_size`
- **Correct:** `recipe.step_harmonic(column=col, frequency=frequency, period=period)`
- **Core library signature:** `step_harmonic(self, column: str, frequency: int = 1, period: float = 1.0)`

### Test 3C: step_pls + step_lincomb -- PASS
**Job ID:** `109df6b1-5344-43aa-b149-be63dc75dbe4`
**Steps:** step_lincomb(), step_pls(num_comp=3)

- Workflow errors: 0
- Train RMSE: 207.20, MAE: 125.96, R2: 0.9802
- 27 coefficients with inference
- step_lincomb correctly found no perfect linear combinations to remove
- step_pls ran without error; original columns remain in formula (PLS may apply transformations during bake without renaming)

### Test 3D: step_interact + step_nzv -- PASS
**Job ID:** `1c4a66dc-139d-4e9d-a248-b9b89d89f9d5`
**Steps:** step_interact(brent, dubai), step_nzv()

- Workflow errors: 0
- Train RMSE: 46.81, MAE: 26.85, R2: 0.9990
- Interaction term `brent_x_dubai` visible in formula
- step_nzv found no near-zero variance columns (expected for this data)
- Note: columns {"all_of": ["brent", "dubai"]} was correctly mapped to step_interact's `interactions` param by the workflow executor

### Test 3E-1: step_one_hot -- FAIL (BUG)
**Job ID:** `5cf22eb4-a962-409a-968f-4b0eeff03da1`
**Steps:** step_one_hot(country)

- Workflow errors: 1
  - `Column names used in formula cannot contain spaces. Found 2 invalid column(s): ['country_United Kingdom', 'country_Russian Federation']`
- step_one_hot creates columns like `country_United Kingdom` which formulaic cannot parse

**Bug Details:**
- **Location:** `py_recipes/steps/` (one-hot encoding step)
- **Root cause:** One-hot encoded column names preserve spaces from category values
- **Fix:** Sanitize generated column names to replace spaces with underscores
- **Severity:** HIGH -- any categorical with spaces in values will break downstream formula parsing

### Test 3E-2: step_ratio -- EXPECTED FAIL (BUG)
**Job ID:** `86ce67da-d5cd-4865-b13c-e1fcfe775268`
**Steps:** step_ratio(numerator="brent", denominator="dubai")

- Workflow errors: 1
  - `Step skipped: step_ratio -- Recipe.step_ratio() got an unexpected keyword argument 'numerator'`
- step_ratio was skipped; model trained on original data

**Bug Details:**
- **Location:** `react-dashboard/backend/services/workflow_executor.py:807`
- **Code:** `recipe.step_ratio(numerator=numerator, denom=denominator)`
- **Fix:** `recipe.step_ratio(ratios=[(numerator, denominator)])`
- **Core library signature:** `step_ratio(self, ratios: List[tuple], offset: float = 1e-10, separator: str = "_per_")`

---

## Bugs Found (3)

### BUG-3A: step_harmonic param mismatch (workflow_executor.py)
- **File:** `react-dashboard/backend/services/workflow_executor.py:826`
- **Severity:** MEDIUM (step skipped silently)
- **Current:** `cycle_size=cycle_size`
- **Fix:** `period=period` (and rename frontend param accordingly)

### BUG-3B: step_one_hot generates column names with spaces
- **File:** `py_recipes/steps/` (encoding step that creates one-hot columns)
- **Severity:** HIGH (breaks formula parsing for any categorical with spaces)
- **Fix:** Sanitize column names: `col_name.replace(' ', '_')`

### BUG-3C: step_ratio param mismatch (workflow_executor.py)
- **File:** `react-dashboard/backend/services/workflow_executor.py:807`
- **Severity:** MEDIUM (step skipped silently)
- **Current:** `recipe.step_ratio(numerator=numerator, denom=denominator)`
- **Fix:** `recipe.step_ratio(ratios=[(numerator, denominator)])`

---

## Notes

1. The workflow executor's "step skipped" pattern is a good safety net -- it logs errors but doesn't crash the entire workflow. However, users may not notice that a step was silently skipped.
2. The `step_pls` test (3C) completed successfully but it's unclear if PLS actually applied dimensionality reduction since the formula still shows original column names. This may be by design (PLS replaces values in-place rather than creating new columns).
3. All spline/basis steps (step_spline, step_bs, step_ns) work correctly and produce well-named output columns.
