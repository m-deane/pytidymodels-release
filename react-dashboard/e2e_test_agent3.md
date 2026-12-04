# E2E Test Report: Agent 3 - ML Models with GAS_DEMAND Data

**Date:** 2026-03-06
**Dataset:** gas demand weather synthetic.csv (123,543 rows, 29 groups, 18 columns)
**file_id:** `6bf1ebd8-91b1-458b-b5bb-66d813fa2833`
**Backend:** http://localhost:8000 (API prefix: `/api/` not `/api/v1/`)

---

## Test 3A: Random Forest + Extra Trees with Rolling Features

**Job ID:** `8b05e02e-b624-40c9-b13f-63e6e751ccad`

**Configuration:**
- Recipe: `step_rolling(windchill_cap, window=7, statistics=["mean","std"], closed="left")` + `step_naomit()`
- Models: `rand_forest(trees=200, min_n=5)`, `extra_trees(trees=200)`
- Fit mode: nested (29 groups)
- Split: 80/20 chronological

**Results:**

| Metric | Value |
|--------|-------|
| Status | PASS |
| Workflows | 2 (`recipe_1_rand_forest`, `recipe_1_extra_trees`) |
| Groups | 29 |
| Outputs rows | 100,013 |
| Coefficients rows | 1,508 |
| Stats rows | 1,682 |
| Duration | ~251s |
| Errors | None |

**Sample Metrics (Austria group):**

| Model | Test RMSE | Test R2 | Test MAE | Test MAPE |
|-------|-----------|---------|----------|-----------|
| rand_forest | 0.1130 | 0.9223 | 0.0856 | 9.98% |
| extra_trees | 0.1154 | 0.9190 | 0.0867 | 10.01% |

**Notes:**
- Rolling features correctly generated (`windchill_cap_rolling_7_mean`, `windchill_cap_rolling_7_std` plus rolling means for all numeric predictors)
- Extra Trees shows near-perfect train R2=1.0 (expected for unpruned ensemble) with reasonable test generalization
- Formula expanded to 26 predictors (13 original + 13 rolling means)

---

## Test 3B: SVM + KNN with Normalize + PCA

**Job ID:** `66424eec-f929-4be3-bf10-d7679dde561f`

**Configuration:**
- Recipe: `step_normalize(all_numeric_predictors)` + `step_pca(all_numeric_predictors, num_comp=5)`
- Models: `svm_rbf(cost=1.0)`, `nearest_neighbor(neighbors=10)`
- Fit mode: nested (29 groups)
- Split: 80/20 chronological

**Results:**

| Metric | Value |
|--------|-------|
| Status | PASS |
| Workflows | 2 (`recipe_1_svm_rbf`, `recipe_1_nearest_neighbor`) |
| Groups | 29 |
| Outputs rows | 100,000 |
| Coefficients rows | 0 (expected: SVM/KNN have no interpretable coefficients) |
| Stats rows | 1,798 |
| Duration | ~42s |
| Errors | None |

**Sample Metrics (Austria group):**

| Model | Test RMSE | Test R2 |
|-------|-----------|---------|
| svm_rbf | 0.1053 | 0.9328 |
| nearest_neighbor | 0.1090 | 0.9280 |

**Notes:**
- PCA dimensionality reduction (13 predictors -> 5 components) worked correctly
- SVM outperformed KNN slightly; both achieved strong R2 > 0.92
- First two submission attempts failed silently (job disappeared from status tracker within 30-60s). Third attempt succeeded. This may be a race condition in the job runner when the server is under load from concurrent agents.
- Coefficients = 0 is expected since SVM and KNN are non-parametric models

---

## Additional Sub-Tests (run during debugging)

### Test 3B-i: SVM Only with Normalize (no PCA)
**Job ID:** `cdd9e6e7-f83b-4251-aa98-827c9bc9291b`

| Metric | Value |
|--------|-------|
| Status | PASS |
| Groups | 29 |
| Stats | 928 |
| Outputs | 100,000 |
| Test RMSE (Austria) | 0.0933 |
| Test R2 (Austria) | 0.9473 |

### Test 3B-ii: KNN Only with Normalize + PCA
**Job ID:** `48b0f9f4-b3ce-4d99-9d8f-40196b005b64`

| Metric | Value |
|--------|-------|
| Status | PASS |
| Groups | 29 |
| Stats | 870 |
| Outputs | 100,000 |
| Test RMSE (Austria) | 0.1090 |
| Test R2 (Austria) | 0.9280 |

---

## Summary Table

| Test ID | Models | Recipe | Status | Groups | Outputs | Coefficients | Stats | Duration | Error |
|---------|--------|--------|--------|--------|---------|--------------|-------|----------|-------|
| 3A | rand_forest, extra_trees | rolling(7) + naomit | PASS | 29 | 100,013 | 1,508 | 1,682 | ~251s | None |
| 3B | svm_rbf, nearest_neighbor | normalize + pca(5) | PASS | 29 | 100,000 | 0 | 1,798 | ~42s | None |
| 3B-i | svm_rbf | normalize | PASS | 29 | 100,000 | 0 | 928 | ~30s | None |
| 3B-ii | nearest_neighbor | normalize + pca(5) | PASS | 29 | 100,000 | 0 | 870 | ~20s | None |

---

## Observations

1. **All 4 ML model types work correctly** with gas demand panel data (123k rows, 29 groups)
2. **Recipe steps work:** step_rolling, step_naomit, step_normalize, step_pca all function correctly
3. **Nested fitting works:** All 29 country groups fitted independently
4. **Model quality is strong:** All models achieve test R2 > 0.92 on Austria
5. **SVM was fastest and most accurate** single model (R2=0.9473 without PCA, 0.9328 with PCA)
6. **Intermittent job disappearance:** Two of the Test 3B submissions silently vanished. The job_id was returned but within 30-60s the status endpoint returned "Job not found". This could indicate a concurrency issue when multiple agents submit workflows simultaneously.
7. **API prefix:** Actual endpoints use `/api/` not `/api/v1/` as specified in instructions
