# E2E Test Report: Agent 3 - SVM + MLP + Advanced Dimensionality Reduction

**Date:** 2026-03-06
**Dataset:** gas_demand_weather_synthetic.csv (file_id: 38e0035f-041a-4b72-a524-01827f5eb5f6)
**Dataset Size:** 123,543 rows, 29 groups (by `group` column), 19 columns
**Fit Mode:** nested (per-group fitting)
**Backend:** http://localhost:8000, API prefix: /api/

## Summary Table

| Test | Model | Recipe Steps | Status | Outputs | Coefficients | Stats | Duration | Error Category |
|------|-------|-------------|--------|---------|--------------|-------|----------|----------------|
| 3A | svm_poly (cost=1.0, degree=3) | normalize + PCA(5) | FAIL | 0 | 0 | 0 | 5.0s | Formula parse error after PCA |
| 3B | svm_linear (cost=0.5) | normalize + ICA(5) | FAIL | 0 | 0 | 0 | 5.0s | Formula parse error after ICA |
| 3C | mlp (hidden_units=64, epochs=100) | normalize + boxcox | FAIL | 0 | 0 | 0 | 10.0s | Polars circular import |
| 3D | nearest_neighbor (neighbors=5) | normalize + KPCA(5, rbf) | FAIL | 0 | 0 | 0 | 68.4s | Backend timeout/hung |

### Baseline Validation Tests

| Test | Model | Recipe Steps | Status | Outputs | Coefficients | Stats | Duration | Key Metrics |
|------|-------|-------------|--------|---------|--------------|-------|----------|-------------|
| Baseline-1 | svm_poly (cost=1.0, degree=3) | normalize only | PASS | 118,471 | 0 | 27 | 155s | RMSE=0.084, R2=0.993 |
| Baseline-2 | svm_poly (cost=1.0, degree=3) | normalize only (4 predictors) | PASS | 118,471 | 0 | 27 | 395s | RMSE=1.054 |

## Overall: 0/4 Target Tests Passed, 2/2 Baseline Tests Passed

The core model fitting pipeline works correctly with `step_normalize` alone. All failures are caused by dimensionality reduction recipe steps triggering backend issues.

---

## Detailed Results

### Test 3A: svm_poly + normalize + PCA

**Config:**
- Model: `svm_poly` (engine=sklearn, cost=1.0, degree=3)
- Recipe: `step_normalize(all_numeric_predictors)` + `step_pca(all_numeric_predictors, num_comp=5)`
- Formula: `demand_actual ~ .`

**Result:** FAIL - Formula parse error

**Error:**
```
Failed to parse formula 'demand_actual ~ group + xmas + post_war + cdd + wind + windchill + windchill_post_war + windchill_cap + windchill_cap_post_war + s_windchill_cap_2 + daylight_hours_cap14 + summer_winter + shoulder_month + non_bus_day + windchill_cap_lag1_roll20 + windchill_lag1_roll60 + backtest_final_prediction':
Unable to evaluate factor `windchill_post_war`. [NameError: `windchill_post_war` is not present in the dataset or evaluation context.]
```

**Analysis:** The `~ .` dot formula gets expanded by the backend into explicit column names. When `step_pca` is applied, it replaces the original numeric predictors with PCA components (PC1..PC5), but the formula still references the original column names. The workflow executor fails because after PCA transformation, the original column names no longer exist in the data.

**Root Cause:** The backend's workflow_executor does not dynamically update the formula after recipe steps that change column names (PCA, ICA, KPCA). The recipe prep/bake pipeline should handle this internally -- the formula should be applied before the recipe transforms the data, or the formula should reference the post-bake columns.

---

### Test 3B: svm_linear + normalize + ICA

**Config:**
- Model: `svm_linear` (engine=sklearn, cost=0.5)
- Recipe: `step_normalize(all_numeric_predictors)` + `step_ica(all_numeric_predictors, num_comp=5)`
- Formula: `demand_actual ~ .`

**Result:** FAIL - Same formula parse error as 3A

**Error:** Same pattern -- after ICA transforms columns to IC1..IC5, the formula still references original column names that no longer exist.

---

### Test 3C: mlp + normalize + boxcox

**Config:**
- Model: `mlp` (engine=sklearn, hidden_units=64, epochs=100)
- Recipe: `step_normalize(all_numeric_predictors)` + `step_boxcox(all_numeric_predictors)`
- Formula: `demand_actual ~ .`

**Result:** FAIL - Polars circular import

**Error:**
```
partially initialized module 'polars' has no attribute 'DataFrame' (most likely due to a circular import)
```

**Analysis:** The `step_boxcox` recipe step triggers a polars import that creates a circular dependency. This is a Python environment issue -- polars is being imported in a way that causes a circular import chain.

---

### Test 3D: nearest_neighbor + normalize + KPCA

**Config:**
- Model: `nearest_neighbor` (engine=sklearn, neighbors=5)
- Recipe: `step_normalize(all_numeric_predictors)` + `step_kpca(all_numeric_predictors, num_comp=5, kernel=rbf)`
- Formula: `demand_actual ~ .`

**Result:** FAIL - Backend timeout/crash

**Error:** The HTTP status polling timed out after 68 seconds. The backend became completely unresponsive while processing the KPCA step on 123K rows across 29 groups. `step_kpca` with kernel=rbf requires computing an N x N kernel matrix, which is extremely memory-intensive for ~4K rows per group.

---

### Baseline-1: svm_poly + normalize only (all predictors)

**Config:**
- Model: `svm_poly` (engine=sklearn, cost=1.0, degree=3)
- Recipe: `step_normalize(all_numeric_predictors)` only
- Formula: `demand_actual ~ .`

**Result:** PASS

**Metrics (train):**
| Metric | Value |
|--------|-------|
| RMSE | 0.0836 |
| MAE | 0.0559 |
| MAPE | 22.98 |
| SMAPE | 15.11 |
| R-squared | 0.9930 |
| MDA | 94.51% |

**Outputs:** 118,471 rows
**Stats:** 27 entries (train metrics across global + per-group aggregation)
**Duration:** 155 seconds

---

### Baseline-2: svm_poly + normalize only (4 predictors)

**Config:**
- Model: `svm_poly` (engine=sklearn, cost=1.0, degree=3)
- Recipe: `step_normalize(all_numeric_predictors)` only
- Formula: `demand_actual ~ cdd + wind + windchill + daylight_hours_cap14`

**Result:** PASS

**Metrics (train):**
| Metric | Value |
|--------|-------|
| RMSE | 1.054 |
| MAE | 0.518 |
| MAPE | 206.63 |
| R-squared | (not extracted) |

**Outputs:** 118,471 rows
**Stats:** 27 entries
**Duration:** 395 seconds

---

## Bugs Found

### BUG-1 (Critical): Dimensionality reduction steps (PCA/ICA/KPCA) break formula resolution
- **Steps affected:** `step_pca`, `step_ica`, `step_kpca`
- **Symptom:** Formula references original column names, but after dim reduction, those columns are replaced by component columns (PC1..PCn, IC1..ICn, etc.)
- **Expected behavior:** The recipe pipeline should handle formula resolution BEFORE baking, or the formula should be dynamically updated after dim reduction
- **Workaround:** None found via the API -- the workflow executor needs to handle this internally

### BUG-2 (High): step_boxcox triggers polars circular import
- **Step affected:** `step_boxcox`
- **Symptom:** `partially initialized module 'polars' has no attribute 'DataFrame' (most likely due to a circular import)`
- **Root cause:** Polars import chain conflict in the recipe step implementation

### BUG-3 (Medium): Backend becomes unresponsive during heavy computation
- **Symptom:** Single-threaded uvicorn blocks ALL requests while a workflow is being computed
- **Impact:** When running KPCA on large datasets (123K rows, 29 groups), the entire API becomes unavailable for 10+ minutes
- **Recommendation:** Use workers > 1 for uvicorn, or make workflow execution fully async

### BUG-4 (Low): Group column naming inconsistency
- **Symptom:** The actual group column in the gas demand dataset is `group`, but the task description refers to it as `country`. The `column_roles.group_column` must match the actual column name.
- **Impact:** Silent misconfiguration when `country` is specified as group_column but doesn't exist

## Environment Notes
- Backend was restarted multiple times during testing due to crash/hang from heavy computational loads
- Multiple agents running concurrently against the same backend caused resource contention
- Backend PID changed from 68759 -> 79825 -> 84166 during the testing session
- The single-threaded uvicorn architecture is a significant bottleneck for concurrent E2E testing
