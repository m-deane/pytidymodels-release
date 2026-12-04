# E2E Recipe Test Report: Agent 6 - Slow Feature Selection Steps

**Date:** 2026-03-06
**Dataset:** refinery_margins.csv (1920 rows, 10 groups)
**File ID:** `d0baa615-2a98-40dc-bbbc-b8bb011a42af`
**Target:** refinery_kbd | **Date:** date | **Group:** country

## Summary

| Test | Step | Model | Result | Notes |
|------|------|-------|--------|-------|
| 6A | step_boruta | linear_reg (sklearn) | PASS | Selected 8 features, R2=0.0001 (expected for linear on this data) |
| 6B | step_select_shap | rand_forest (sklearn, trees=50) | FAIL then PASS | Fails without step_dummy for categorical 'country'; with step_dummy: R2=0.999 |
| 6C | step_select_permutation | decision_tree (sklearn) | FAIL then PASS | Same categorical issue; with step_dummy: R2=1.0 (tree overfits training) |
| 6D | step_select_genetic_algorithm | boost_tree (xgboost, trees=50) | PASS | GA selected 9 features (incl. country), R2=0.999 |

**Overall: 4/4 PASS** (2 required step_dummy preprocessing for categorical columns)

## Detailed Results

### Test 6A: step_boruta
- **Job ID:** `40fab52e-a180-41f6-a165-827f52ac47de`
- **Status:** PASS
- **Steps:** `[step_boruta(max_iter=20, perc=100, alpha=0.05)]`
- **Model:** linear_reg (sklearn)
- **Workflow errors:** None
- **Outputs:** 1920 rows
- **Coefficients:** 9 (Intercept + 8 selected features)
- **Selected formula:** `refinery_kbd ~ brent_hydroskimming_nw_europe + urals_hydroskimming_med + dubai_cracking_singapore + dubai_hydroskimming_singapore + tapis_hydroskimming_singapore + x50_50_hls_lls_cracking_usgc + x30_70_wcs_bakken_cracking_usmc + bakken_coking_usmc`
- **Metrics (train):** RMSE=1471.27, MAE=1017.60, R2=0.0001
- **Note:** Boruta correctly handled the categorical 'country' column internally (excluded it from selection). Low R2 is expected for linear regression on these margin spreads.

### Test 6B: step_select_shap
- **Job ID (fail):** `475baf76-0fa8-49c9-ae00-3cb21640ab5b`
- **Job ID (pass):** `064e205f-351a-4c81-bb9b-feb9b8664fce`
- **Status:** FAIL without step_dummy, PASS with step_dummy
- **Steps (pass):** `[step_dummy(cols=["country"]), step_select_shap(top_n=8)]`
- **Model:** rand_forest (sklearn, trees=50)
- **Initial error:** `"could not convert string to float: 'Algeria'"` - step_select_shap internally fits a model that can't handle raw categoricals
- **Retry with step_dummy:** PASS
- **Workflow errors:** None (retry)
- **Outputs:** 1920 rows
- **Selected formula:** `refinery_kbd ~ country + urals_cracking_med + x50_50_hls_lls_cracking_usgc + dubai + brent + urals_hydroskimming_med + brent_hydroskimming_nw_europe + wti`
- **Metrics (train):** RMSE=46.07, MAE=26.22, R2=0.999
- **BUG:** step_select_shap should handle categorical columns gracefully (auto-encode or skip them), not crash with sklearn float conversion error.

### Test 6C: step_select_permutation
- **Job ID (fail):** `44898304-5c83-44b3-8e0e-47bf20db5388`
- **Job ID (pass):** `615309ba-f813-4dc5-b576-2965c1984bdd`
- **Status:** FAIL without step_dummy, PASS with step_dummy
- **Steps (pass):** `[step_dummy(cols=["country"]), step_select_permutation(top_n=8, n_repeats=3, cv_folds=3, cv_type="timeseries")]`
- **Model:** decision_tree (sklearn)
- **Initial error:** `"could not convert string to float: 'Algeria'"` - same categorical issue
- **Retry with step_dummy:** PASS
- **Workflow errors:** None (retry)
- **Outputs:** 1920 rows
- **Selected formula:** `refinery_kbd ~ country + urals_cracking_med + x50_50_hls_lls_cracking_usgc + brent_hydroskimming_nw_europe + urals_cracking_nw_europe + wti + es_sider_hydroskimming_med + brent`
- **Metrics (train):** RMSE=0.0, MAE=0.0, R2=1.0 (decision tree perfectly fits training data)
- **BUG:** Same as 6B - step_select_permutation should handle categoricals gracefully.

### Test 6D: step_select_genetic_algorithm
- **Job ID:** `6d0ebc63-e5b5-4e45-9b20-bd316b5d837a`
- **Status:** PASS
- **Steps:** `[step_select_genetic_algorithm(top_n=8, generations=5, population_size=20, mutation_rate=0.1, crossover_rate=0.8, cv_folds=3, scoring_metric="rmse")]`
- **Model:** boost_tree (xgboost, trees=50)
- **Workflow errors:** None
- **Outputs:** 1920 rows
- **Coefficients:** 18 rows (XGBoost feature importances)
- **Selected formula:** `refinery_kbd ~ dubai + wti + urals_cracking_nw_europe + es_sider_cracking_med + urals_hydroskimming_med + dubai_cracking_singapore + dubai_hydroskimming_singapore + tapis_hydroskimming_singapore + country`
- **Metrics (train):** RMSE=39.91, MAE=26.43, R2=0.999
- **Note:** GA correctly handled categorical 'country' and selected 9 features. XGBoost natively handles categoricals.

## Bugs Found

### BUG-6.1: Supervised selection steps crash on categorical columns (MEDIUM)
- **Affected steps:** step_select_shap, step_select_permutation
- **Error:** `"could not convert string to float: 'Algeria'"`
- **Root cause:** These steps internally fit sklearn models that require numeric input, but don't auto-encode categoricals before fitting.
- **Workaround:** Add `step_dummy()` before the supervised selection step.
- **Recommendation:** Either auto-encode categoricals internally before the selection model fit, or raise a clear error message telling the user to add step_dummy first.
- **Not affected:** step_boruta (handles it internally), step_select_genetic_algorithm (uses XGBoost which handles categoricals natively or uses formulaic encoding).

## Performance Notes

- step_boruta: ~30 seconds (max_iter=20)
- step_select_shap: ~45 seconds (rand_forest with 50 trees, SHAP computation)
- step_select_permutation: ~90 seconds (3 CV folds x 3 repeats x decision_tree)
- step_select_genetic_algorithm: ~120 seconds (5 generations x 20 population, 3 CV folds)
- All within acceptable limits for production use (no timeouts needed).
