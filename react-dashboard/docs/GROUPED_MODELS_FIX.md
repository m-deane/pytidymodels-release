# Grouped Model Results Display Investigation & Fixes

## Issue Summary
Grouped model results from `fit_nested_resamples` were not displaying in Model Details and Model Comparison tabs despite backend generating the data correctly.

## Root Causes Identified

### 1. Missing Control Parameter in Backend
**File:** `/backend/services/workflow_executor.py:372-377`
**Issue:** `fit_nested_resamples` wasn't receiving `control={"save_pred": True}`, so predictions weren't being collected.
**Fix:** Added `control=control` parameter to pass prediction saving control.

### 2. Frontend ModelStats Aggregation Fails on Empty Outputs
**File:** `/frontend/src/store/resultsStore.ts:150-250`
**Issue:** `aggregateModelStats()` function primarily relied on `outputs` data. For grouped results with `fit_nested_resamples`, outputs can be empty (only CV metrics in stats), causing aggregation to fail or produce incomplete results.
**Fix:**
- Added check for empty model IDs with warning log
- Added `hasOutputs` flag to conditionally use outputs or stats
- Updated metric calculations to fall back to stats when outputs are empty
- Enhanced stat lookup to check multiple split values

### 3. ModelComparisonTab Using Mock Data
**File:** `/frontend/src/features/dashboard/ModelComparisonTab.tsx:76-124`
**Issue:** Tab was using `mockDataService` instead of real `useResultsStore`, so it never showed real grouped results.
**Fix:**
- Replaced `mockDataService` with `useResultsStore`
- Updated to use `getFilteredStats()` and `rankModels()` from resultsStore
- Changed field reference from `model_type` to `model` to match ModelStats interface
- Fixed ranking weights to use proper key names (`test_smape`, `test_rsq`, etc.)

### 4. Insufficient Debug Logging
**File:** `/frontend/src/services/workflowExecutionService.ts:177-191`
**Issue:** No visibility into stats conversion and aggregation process.
**Fix:** Added console logging for:
- Number of stats converted and unique model_ids
- Detection of grouped stats with group counts
- Number of aggregated model stats

## Data Flow Analysis

### Backend Flow (Grouped Models)
```
workflow_executor.py
  └─> fit_nested_resamples(resamples, group_col, metrics, control)
      └─> collect_metrics(by_group=True, summarize=True)
          └─> Returns DataFrame with: wflow_id, metric, mean, std, n, model, group
              └─> Converted to model_stats list
                  └─> Sent to frontend as API response
```

### Frontend Flow (Data Transformation)
```
workflowExecutionService.ts
  └─> convertFromAPIResponse(apiOutputs, apiCoefficients, apiStats)
      └─> Convert stats to StatRow[] with model_id, group, etc.
          └─> aggregateModelStats(outputs, stats, coefficients)
              └─> Extract unique model_ids from outputs OR stats
                  └─> For each model_id:
                      └─> Filter outputs, stats, coefficients
                          └─> Calculate metrics from outputs OR use stats
                              └─> Return ModelStats[]
```

### Key Data Structures

#### Backend model_stats (from collect_metrics)
```python
{
  "wflow_id": "wf_basic",
  "metric": "rmse",
  "mean": 12.5,
  "std": 1.2,
  "n": 5,
  "model": "linear_reg",
  "group": "USA"
}
```

#### Backend stats (after conversion in results.py)
```python
{
  "metric": "rmse",
  "value": 12.5,
  "split": "cv",
  "model": "linear_reg",
  "wflow_id": "wf_basic",
  "group": "USA",
  "model_id": "wf_basic | linear_reg | USA"
}
```

#### Frontend StatRow
```typescript
{
  metric: "rmse",
  value: 12.5,
  split: "cv",
  model: "linear_reg",
  wflow_id: "wf_basic",
  group: "USA",
  model_id: "wf_basic | linear_reg | USA"
}
```

#### Frontend ModelStats (aggregated)
```typescript
{
  model_id: "wf_basic | linear_reg | USA",
  model: "linear_reg",
  wflow_id: "wf_basic",
  group: "USA",
  formula: "margin ~ temp + price",
  train_rmse: 0,  // Empty if no outputs
  test_rmse: 12.5,  // From stats
  test_mae: 8.3,
  test_smape: 5.2,
  test_rsq: 0.85,
  // ... other metrics
}
```

## Testing Checklist

After deploying these fixes, verify:

1. **Backend Verification**
   - [ ] `fit_nested_resamples` receives `control` parameter
   - [ ] Backend logs show predictions being collected
   - [ ] API response includes `stats` with `model_id` and `group` fields

2. **Frontend Console Logs**
   - [ ] Check browser console for `[WorkflowExecution]` logs
   - [ ] Verify stats count matches expected (num_groups × num_models × num_metrics)
   - [ ] Verify groups are detected and listed
   - [ ] Verify model stats aggregation count matches unique model_ids

3. **Model Details Tab**
   - [ ] Model selector shows all models with group names
   - [ ] Metrics display (even if outputs are empty)
   - [ ] Group filter works correctly
   - [ ] Selected model shows correct group in Model Info panel

4. **Model Comparison Tab**
   - [ ] Leaderboard shows all grouped models
   - [ ] Group filter dropdown is populated
   - [ ] Filtering by group works
   - [ ] Ranking updates when filters change
   - [ ] Metrics display correctly for each group

## Remaining Known Issues

### 1. ModelDetailsTab Composite Key Logic
**File:** `/frontend/src/features/dashboard/ModelDetailsTab.tsx:84-91, 199-205`
The tab uses composite keys like `"modelId::group"` but backend already includes group in model_id format `"wflow_id | model | group"`. This creates potential mismatch.

**Recommendation:**
- Either use backend's model_id as-is (contains group already)
- Or parse model_id to extract components and rebuild composite key
- Current implementation may work but could be simplified

### 2. Empty Outputs for Grouped Results
Nested resamples with `fit_nested_resamples` may not return prediction data in `outputs` by default. The fix to pass `control` should help, but verify that py-tidymodels WorkflowSet.fit_nested_resamples actually supports the `control` parameter.

**Fallback:** If control doesn't work, ensure all metric calculations rely on stats data when outputs is empty (already implemented in fix).

### 3. Filter Options Population
**File:** `/frontend/src/services/workflowExecutionService.ts:193-208`
Filter options extraction tries outputs first, then stats. For grouped results with empty outputs, this is correct, but the logic could be cleaner.

## Files Modified

1. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/backend/services/workflow_executor.py`
   - Line 372-377: Added `control` parameter to `fit_nested_resamples`

2. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/frontend/src/store/resultsStore.ts`
   - Lines 150-250: Enhanced `aggregateModelStats` to handle empty outputs
   - Added logging and stat fallback logic

3. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/frontend/src/services/workflowExecutionService.ts`
   - Lines 177-191: Added debug logging for stats conversion

4. `/Users/matthewdeane/Documents/Data Science/python/_projects/py-tidymodels/react-dashboard/frontend/src/features/dashboard/ModelComparisonTab.tsx`
   - Lines 29-45: Replaced mockDataService with useResultsStore
   - Lines 76-124: Updated to use real data from resultsStore
   - Line 184: Fixed column key from `model_type` to `model`

## Next Steps

1. Test with real refinery_margins.csv data with country groups
2. Monitor console logs during workflow execution
3. Verify all 10 countries appear in Model Details and Model Comparison
4. Check that metrics display correctly for each group
5. Verify filtering and ranking work across groups
