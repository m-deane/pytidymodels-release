# Hierarchy Aggregation Usage Examples

## Quick Reference

```typescript
import {
  addHierarchyColumns,
  transformModelIdsForGroupedAnalysis,
  aggregateByHierarchy,
  getHierarchyLabel,
  combineHierarchyPeriods,
  getAvailableHierarchyLevels,
  hasHierarchyColumns,
  type OutputRow,
  type OutputWithHierarchy,
  type HierarchyLevel,
} from '@/utils/hierarchyAggregation';
```

## Example 1: Adding Hierarchy Columns

```typescript
// Input data with dates
const outputs = [
  { date: '2023-01-15', model: 'linear_reg', rmse: 10.5, mae: 8.2 },
  { date: '2023-02-20', model: 'linear_reg', rmse: 11.2, mae: 8.9 },
  { date: '2023-06-10', model: 'rf', rmse: 9.8, mae: 7.5 },
];

// Add hierarchy columns
const withHierarchy = addHierarchyColumns(outputs);

// Result:
// [
//   {
//     date: '2023-01-15',
//     model: 'linear_reg',
//     rmse: 10.5,
//     mae: 8.2,
//     year: 2023,
//     quarter: 'Q1',
//     month: '2023-01',
//     month_label: 'Jan',
//     week: 'W02',
//     season: 'Winter'
//   },
//   ...
// ]
```

## Example 2: Aggregating by Time Period

```typescript
// Aggregate by month
const monthlyData = aggregateByHierarchy(
  withHierarchy,
  ['month'],           // hierarchy levels
  ['rmse', 'mae']      // value columns to aggregate (mean)
);

// Result:
// [
//   {
//     month: '2023-01',
//     rmse: 10.5,
//     mae: 8.2,
//     period: '2023-01'
//   },
//   {
//     month: '2023-02',
//     rmse: 11.2,
//     mae: 8.9,
//     period: '2023-02'
//   },
//   ...
// ]
```

## Example 3: Aggregating by Multiple Levels

```typescript
// Aggregate by year and quarter
const quarterlyData = aggregateByHierarchy(
  withHierarchy,
  ['year', 'quarter'],
  ['rmse', 'mae']
);

// Result:
// [
//   {
//     year: 2023,
//     quarter: 'Q1',
//     rmse: 10.85,  // mean of Jan and Feb
//     mae: 8.55,
//     period: '2023 | Q1'
//   },
//   ...
// ]
```

## Example 4: Aggregating by Time + Model

```typescript
// Aggregate by month and model
const monthlyByModel = aggregateByHierarchy(
  withHierarchy,
  ['month'],
  ['rmse', 'mae'],
  ['model']  // additional group columns
);

// Result:
// [
//   {
//     model: 'linear_reg',
//     month: '2023-01',
//     rmse: 10.5,
//     mae: 8.2,
//     period: '2023-01'
//   },
//   {
//     model: 'rf',
//     month: '2023-06',
//     rmse: 9.8,
//     mae: 7.5,
//     period: '2023-06'
//   },
//   ...
// ]
```

## Example 5: Transforming Model IDs for Grouped Analysis

```typescript
// Original model IDs from nested modeling
const modelIds = [
  'wflow_001 | store_a | linear_reg',
  'wflow_001 | store_b | linear_reg',
  'wflow_001 | store_c | linear_reg',
  'wflow_002 | store_a | rf',
  'wflow_002 | store_b | rf',
];

// Transform to aggregated format
const aggregatedIds = transformModelIdsForGroupedAnalysis(modelIds);

// Result (duplicates removed):
// [
//   'wflow_001 | ALL | linear_reg',
//   'wflow_002 | ALL | rf'
// ]
```

## Example 6: Seasonal Analysis

```typescript
// Aggregate by season
const seasonalData = aggregateByHierarchy(
  withHierarchy,
  ['season'],
  ['rmse', 'mae']
);

// Result:
// [
//   {
//     season: 'Winter',  // Dec, Jan, Feb
//     rmse: 10.85,
//     mae: 8.55,
//     period: 'Winter'
//   },
//   {
//     season: 'Summer',  // Jun, Jul, Aug
//     rmse: 9.8,
//     mae: 7.5,
//     period: 'Summer'
//   },
//   ...
// ]
```

## Example 7: Weekly Analysis

```typescript
// Aggregate by week
const weeklyData = aggregateByHierarchy(
  withHierarchy,
  ['week'],
  ['rmse', 'mae']
);

// Result:
// [
//   { week: 'W02', rmse: 10.5, mae: 8.2, period: 'W02' },
//   { week: 'W08', rmse: 11.2, mae: 8.9, period: 'W08' },
//   ...
// ]
```

## Example 8: Complex Hierarchy

```typescript
// Aggregate by year, season, and model
const complexData = aggregateByHierarchy(
  withHierarchy,
  ['year', 'season'],
  ['rmse', 'mae'],
  ['model']
);

// Result:
// [
//   {
//     model: 'linear_reg',
//     year: 2023,
//     season: 'Winter',
//     rmse: 10.85,
//     mae: 8.55,
//     period: '2023 | Winter'
//   },
//   ...
// ]
```

## Example 9: Helper Functions

```typescript
// Get human-readable labels
getHierarchyLabel('month');  // 'Month'
getHierarchyLabel('quarter');  // 'Quarter'
getHierarchyLabel('season');  // 'Season'

// Combine period values
const row = {
  date: '2023-01-15',
  year: 2023,
  quarter: 'Q1',
  month: '2023-01'
};
combineHierarchyPeriods(['year', 'quarter', 'month'], row);
// Result: '2023 | Q1 | 2023-01'

// Check for hierarchy columns
const withHierarchy = addHierarchyColumns(data);
hasHierarchyColumns(withHierarchy);  // true
hasHierarchyColumns(data);  // false

// Get available hierarchy levels
getAvailableHierarchyLevels(withHierarchy);
// Result: ['year', 'quarter', 'month', 'month_label', 'week', 'season']
```

## Example 10: Model Comparison Tab Integration

```typescript
// Complete workflow for Model Comparison tab
import { useQuery } from '@tanstack/react-query';
import {
  addHierarchyColumns,
  aggregateByHierarchy,
  transformModelIdsForGroupedAnalysis,
} from '@/utils/hierarchyAggregation';

function ModelComparisonTab() {
  // 1. Fetch outputs data
  const { data: outputs } = useQuery({
    queryKey: ['outputs'],
    queryFn: fetchOutputs,
  });

  // 2. Add hierarchy columns
  const withHierarchy = useMemo(
    () => outputs ? addHierarchyColumns(outputs) : [],
    [outputs]
  );

  // 3. User selects aggregation
  const [hierarchyLevel, setHierarchyLevel] = useState<HierarchyLevel>('month');

  // 4. Aggregate data
  const aggregatedData = useMemo(() => {
    if (!withHierarchy.length) return [];

    return aggregateByHierarchy(
      withHierarchy,
      [hierarchyLevel],
      ['rmse', 'mae', 'mape'],
      ['model']
    );
  }, [withHierarchy, hierarchyLevel]);

  // 5. Transform model IDs for grouped analysis
  const selectedModels = ['wflow_001 | store_a | linear_reg', ...];
  const aggregatedModels = useMemo(
    () => transformModelIdsForGroupedAnalysis(selectedModels),
    [selectedModels]
  );

  // 6. Render with aggregated data
  return (
    <div>
      <select value={hierarchyLevel} onChange={(e) => setHierarchyLevel(e.target.value)}>
        <option value="month">Month</option>
        <option value="quarter">Quarter</option>
        <option value="year">Year</option>
        <option value="season">Season</option>
        <option value="week">Week</option>
      </select>

      <MetricChart data={aggregatedData} />
    </div>
  );
}
```

## Hierarchy Level Reference

| Level | Format | Example | Description |
|-------|--------|---------|-------------|
| `year` | YYYY | 2023 | Full year |
| `quarter` | Q1-Q4 | Q1, Q2, Q3, Q4 | Quarter of year |
| `month` | YYYY-MM | 2023-01, 2023-12 | Year and month |
| `month_label` | MMM | Jan, Feb, Dec | Short month name |
| `week` | W01-W53 | W01, W23, W52 | ISO week number |
| `season` | Season | Winter, Spring, Summer, Fall | Meteorological season |
| `split` | Custom | train, test | Train/test split |

## Season Definitions

- **Winter**: December, January, February (months 12, 1, 2)
- **Spring**: March, April, May (months 3, 4, 5)
- **Summer**: June, July, August (months 6, 7, 8)
- **Fall**: September, October, November (months 9, 10, 11)

## Notes

- All aggregations use **mean** for numeric value columns
- Null and NaN values are excluded from aggregation
- Missing/invalid dates are handled gracefully (row returned as-is)
- ISO week numbers match Python's `dt.isocalendar().week`
- All formats match Plotly Dash implementation exactly
- TypeScript type safety throughout
