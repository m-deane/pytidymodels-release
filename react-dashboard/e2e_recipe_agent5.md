# E2E Recipe Test Report: Agent 5 - Fast Feature Selection Steps

**Date:** 2026-03-06
**Dataset:** refinery_margins.csv (1920 rows, 10 groups)
**File ID:** d0baa615-2a98-40dc-bbbc-b8bb011a42af
**Target:** refinery_kbd | **Date:** date | **Group:** country

## Summary

| Test | Step | Model | Status | Outputs | Coefficients | Stats | Notes |
|------|------|-------|--------|---------|-------------|-------|-------|
| 5A | step_pvalue | linear_reg (sklearn) | PASS | 1920 | 18 | 22 | |
| 5B | step_vip | decision_tree (sklearn) | FAIL | 0 | 0 | 0 | Timestamp error |
| 5C | step_rfe | rand_forest (sklearn, trees=50) | PASS | 1920 | 8 | 23 | |
| 5D | step_filter_anova | linear_reg (sklearn) | PASS | 1920 | 16 | 22 | |
| 5E | step_filter_rf_importance | decision_tree (sklearn) | PASS | 1920 | 16 | 23 | |
| 5F | step_filter_mutual_info | boost_tree (xgboost, trees=50) | PASS | 1920 | 17 | 14 | |

**Result: 5/6 PASS, 1/6 FAIL**

## Failure Details

### Test 5B: step_vip (FAIL)
- **Error:** `float() argument must be a string or a real number, not 'Timestamp'`
- **Workflow ID:** recipe_1_decision_tree
- **Root Cause:** The `date` column (Timestamp type) is leaking into the PLS computation inside `step_vip`. The step needs to either exclude datetime columns automatically or the workflow executor needs to ensure datetime columns are dropped before supervised selection steps execute. This is a known pattern -- supervised steps that fit internal models (like PLS for VIP) crash when datetime columns remain in the predictor matrix.
- **Job ID:** 654766c6-a5d4-410d-b975-83a054b6ad89

## Job IDs

| Test | Job ID |
|------|--------|
| 5A | ef0e8496-86f7-4626-aead-59dc3e1a1795 |
| 5B | 654766c6-a5d4-410d-b975-83a054b6ad89 |
| 5C | 02697f18-01a7-43be-a062-e6811060b525 |
| 5D | dab702f9-5739-4c29-869c-77b94a6aed95 |
| 5E | 3048d6bc-81ad-469c-b05a-fcacbcb1beb3 |
| 5F | cf4b79f9-fc81-4363-821b-cdc0192d566a |

## Observations

1. **step_pvalue** works correctly with linear_reg -- p-value filtering selects significant predictors.
2. **step_rfe** correctly reduced features to the requested 8 (visible in coefficient count).
3. **step_filter_anova** and **step_filter_rf_importance** both work well, keeping more features (16 coefficients suggests some were filtered from original set).
4. **step_filter_mutual_info** works with xgboost, producing 17 coefficients.
5. The **step_vip** failure is a datetime column leaking into PLS -- same class of bug as other supervised steps that fit internal models on the raw predictor matrix without first excluding non-numeric columns.
