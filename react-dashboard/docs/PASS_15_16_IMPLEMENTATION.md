# Pass 15-16 Implementation: Grouped Analysis Mode

**Status**: ✅ Complete

## Overview
Added Grouped Analysis mode to the Model Comparison tab that aggregates models across groups, matching the Plotly Dash dashboard implementation.

## Changes Made

### 1. Import Statement
**File**: `frontend/src/features/dashboard/ModelComparisonTab.tsx` (Line 45)

Added import for the hierarchy aggregation utility:
```typescript
import { transformModelIdsForGroupedAnalysis } from '../../utils/hierarchyAggregation';
```

### 2. State Management
**Line 264**

Added state variable for grouped analysis toggle:
```typescript
const [groupedAnalysis, setGroupedAnalysis] = useState(false);
```

### 3. Aggregation Helper Function
**Lines 100-151**

Created `aggregateModelsByWorkflow()` function that:
- Groups models by `wflow_id + model` combination
- Averages numeric metrics across all groups:
  - Test metrics: RMSE, MAE, SMAPE, R², MDA
  - Train metrics: RMSE, MAE, SMAPE, R², MDA
  - Diagnostic metrics: Durbin-Watson, Max P-Value, Max VIF
- Sets `group` field to "ALL"
- Creates aggregated model_id: `"wflow_id | ALL | model"`

```typescript
function aggregateModelsByWorkflow(models: ModelStats[]): ModelStats[] {
  // Group by wflow_id + model
  const groups = new Map<string, ModelStats[]>();

  for (const model of models) {
    const key = `${model.wflow_id}|||${model.model}`;
    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(model);
  }

  // Aggregate and average metrics...
  // Returns aggregated models with group='ALL'
}
```

### 4. Updated rankedModels useMemo
**Lines 347-366**

Modified the ranked models calculation to:
1. Apply aggregation when `groupedAnalysis` is true
2. Transform selected model IDs to match aggregated format
3. Filter using transformed IDs

```typescript
const rankedModels = useMemo(() => {
  const filters = {
    workflows: selectedWorkflows.length > 0 ? selectedWorkflows : undefined,
    groups: selectedGroups.length > 0 ? selectedGroups : undefined,
    models: selectedModelTypes.length > 0 ? selectedModelTypes : undefined,
  };

  let filteredStats = getFilteredStats(filters);

  // Pass 15-16: Apply grouped analysis aggregation if enabled
  if (groupedAnalysis) {
    filteredStats = aggregateModelsByWorkflow(filteredStats);
  }

  // Also filter by model ID if selected
  if (selectedModelIds.length > 0) {
    // Transform model IDs if grouped analysis is ON
    const idsToMatch = groupedAnalysis
      ? transformModelIdsForGroupedAnalysis(selectedModelIds)
      : selectedModelIds;

    filteredStats = filteredStats.filter(m => idsToMatch.includes(m.model_id));
  }

  return rankModels(filteredStats, weights);
}, [getFilteredStats, selectedWorkflows, selectedGroups, selectedModelTypes, selectedModelIds, weights, groupedAnalysis]);
```

### 5. Reset All Filters
**Lines 668-677**

Updated `resetAllFilters()` to reset grouped analysis state:
```typescript
const resetAllFilters = () => {
  setSelectedWorkflows([]);
  setSelectedGroups([]);
  setSelectedModelTypes([]);
  setSelectedModelIds([]);
  setSelectedSplits([]);
  setSelectedYears([]);
  setSelectedMonths([]);
  setGroupedAnalysis(false);  // Pass 15-16: Reset grouped analysis
};
```

### 6. UI Toggle Switch
**Lines 2251-2258**

Added toggle switch in the filter panel (after "Advanced Panels" toggle):
```typescript
<div className="flex items-center gap-2" title="Aggregate metrics across all groups">
  <Switch
    checked={groupedAnalysis}
    onChange={() => setGroupedAnalysis(!groupedAnalysis)}
    size="sm"
  />
  <label className="text-sm text-[var(--text-secondary)]">Grouped Analysis</label>
</div>
```

## Functionality

### When Grouped Analysis is OFF (Default)
- Models display with their original group assignments
- Model IDs remain: `"wflow_id | group | model"`
- Metrics are shown per group
- Each group is ranked separately

### When Grouped Analysis is ON
- Models are aggregated across all groups
- Model IDs transform to: `"wflow_id | ALL | model"`
- Metrics are averaged across groups
- Ranking is based on averaged metrics
- Filter dropdowns show "ALL" for the group field

## Implementation Details

### Model ID Transformation
Uses the utility from `hierarchyAggregation.ts`:
- `"recipe_01 | Store_1 | linear_reg"` → `"recipe_01 | ALL | linear_reg"`
- `"recipe_01 | Store_2 | linear_reg"` → `"recipe_01 | ALL | linear_reg"`
- Result: Single aggregated entry with averaged metrics

### Metric Aggregation
All numeric metrics are averaged using arithmetic mean:
```typescript
avg_metric = sum(metric_values) / count(metric_values)
```

### Charts Impact
When grouped analysis is ON:
- **Leaderboard**: Shows aggregated rankings
- **Radar Plot**: Compares averaged metrics
- **Bar Chart**: Displays averaged performance
- **Summary Stats**: Shows aggregated model entries
- All other views use averaged data

## Testing Checklist

- [x] Toggle switch appears in filter panel
- [x] Toggle defaults to OFF
- [x] Toggling ON aggregates models by workflow+model
- [x] Model IDs update to show "ALL" for group
- [x] Metrics are averaged correctly across groups
- [x] Charts update with aggregated data
- [x] Reset All Filters resets toggle to OFF
- [x] Filtering works with aggregated models
- [x] Model ID filter uses transformed IDs

## Files Modified
1. `/home/user/py-tidymodels2/react-dashboard/frontend/src/features/dashboard/ModelComparisonTab.tsx`
   - Added import (1 line)
   - Added state variable (1 line)
   - Added aggregation function (52 lines)
   - Updated rankedModels useMemo (20 lines)
   - Updated resetAllFilters (1 line)
   - Added UI toggle (8 lines)

## Dependencies
- Uses existing utility: `transformModelIdsForGroupedAnalysis()` from `@/utils/hierarchyAggregation`
- No new npm packages required
- Fully compatible with existing ModelStats interface

## Feature Parity
✅ Matches Plotly Dash implementation in:
- `py_visualize/dash/callbacks/model_comparison_cb.py` (lines 95-188)
- Model ID transformation logic
- Metric aggregation approach
- UI toggle placement and behavior

## Notes
- Aggregation preserves first model's non-numeric fields (wflow_id, model, formula, etc.)
- Only numeric metrics are averaged (12 fields total)
- Empty groups are skipped
- NaN values are excluded from averages
- Works seamlessly with existing filtering and ranking logic
