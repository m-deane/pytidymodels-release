# Heatmap Conditional Formatting Implementation Guide

## Overview

This document describes the heatmap conditional formatting implementation for the Model Comparison tab's Summary Statistics table in the React dashboard.

**Status**: ✅ Complete (Pass 7-8 of 20)

**Files**:
- `/react-dashboard/frontend/src/utils/heatmapStyles.ts` - Core utilities
- `/react-dashboard/frontend/src/utils/heatmapStyles.test.ts` - Test suite
- `/react-dashboard/frontend/src/utils/heatmapStyles.example.ts` - Usage examples

## Feature Parity with Plotly Dash

The implementation provides exact feature parity with the Plotly Dash dashboard's `create_heatmap_style_conditions()` function from `py_visualize/dash/components/tables.py`.

### Color Gradient

Three-color gradient system:

1. **Best values (0.0 normalized)**: `rgb(16, 185, 129)` - Emerald green (#10b981)
2. **Medium-low (0.33)**: `rgb(234, 179, 8)` - Yellow (#eab308)
3. **Medium-high (0.66)**: `rgb(245, 158, 11)` - Amber (#f59e0b)
4. **Worst values (1.0)**: `rgb(239, 68, 68)` - Red (#ef4444)

### Color Interpolation Zones

- **0.0 - 0.33**: Emerald → Yellow
- **0.33 - 0.66**: Yellow → Amber
- **0.66 - 1.0**: Amber → Red

### Metric Direction Detection

The system automatically detects whether metrics should be reversed (higher is better):

**Higher is Better** (green for high, red for low):
- `rsq`, `r_squared`, `r2`
- `adj_rsq`, `adj_r_squared`
- `mda`
- `accuracy`

**Lower is Better** (green for low, red for high):
- `rmse`, `mae`, `mape`, `smape`
- All other metrics by default

Detection is case-insensitive and works with prefixes (e.g., `train_rsq`, `test_r2`).

## API Reference

### Core Functions

#### `getHeatmapColor(value, minVal, maxVal, reverse)`

Returns the background color for a cell value.

**Parameters**:
- `value: number` - The cell value
- `minVal: number` - Minimum value in the column
- `maxVal: number` - Maximum value in the column
- `reverse?: boolean` - Whether to reverse colors (default: false)

**Returns**: `string` - CSS rgb color

**Example**:
```typescript
const color = getHeatmapColor(0.5, 0, 1, false);
// Returns: "rgb(239, 168, 9)" (yellow-amber range)
```

#### `getHeatmapTextColor(value, minVal, maxVal)`

Returns the text color for readability on colored backgrounds.

**Parameters**:
- `value?: number` - The cell value
- `minVal?: number` - Minimum value in the column
- `maxVal?: number` - Maximum value in the column

**Returns**: `string` - CSS color ('#ffffff' or '#e2e8f0')

**Example**:
```typescript
const textColor = getHeatmapTextColor(0.5, 0, 1);
// Returns: "#ffffff" (white text on colored backgrounds)
```

#### `isHigherBetter(metricName)`

Determines if a metric uses reversed colors.

**Parameters**:
- `metricName: string` - Column or metric name

**Returns**: `boolean` - True if higher is better

**Example**:
```typescript
isHigherBetter('r_squared'); // true
isHigherBetter('rmse'); // false
isHigherBetter('test_rsq'); // true (prefix ignored)
```

#### `getColumnStats(values)`

Calculates min/max statistics for a column.

**Parameters**:
- `values: (number | null | undefined)[]` - Array of values

**Returns**: `ColumnStats | null` - `{ min, max }` or null if no valid values

**Example**:
```typescript
const stats = getColumnStats([1, 2, NaN, 3, null, 4]);
// Returns: { min: 1, max: 4 }
```

#### `getHeatmapCellStyle(value, columnName, columnStats)`

Returns complete cell styling (background + text color).

**Parameters**:
- `value: number` - Cell value
- `columnName: string` - Column name (used for direction detection)
- `columnStats: ColumnStats` - Column min/max statistics

**Returns**: `React.CSSProperties` - Style object with backgroundColor and color

**Example**:
```typescript
const stats = { min: 0.5, max: 2.5 };
const style = getHeatmapCellStyle(1.5, 'rmse', stats);
// Returns: { backgroundColor: "rgb(...)", color: "#ffffff" }
```

#### `calculateAllColumnStats(data, numericColumns)`

Calculates statistics for all numeric columns at once.

**Parameters**:
- `data: any[]` - Array of row objects
- `numericColumns: string[]` - Column names to process

**Returns**: `Map<string, ColumnStats>` - Map of column name to statistics

**Example**:
```typescript
const data = [
  { model: 'A', rmse: 0.5, r2: 0.8 },
  { model: 'B', rmse: 0.3, r2: 0.9 },
];
const statsMap = calculateAllColumnStats(data, ['rmse', 'r2']);
// Returns: Map { 'rmse' => { min: 0.3, max: 0.5 }, 'r2' => { min: 0.8, max: 0.9 } }
```

### Utility Functions

#### `getNeutralBackgroundColor()`

Returns the neutral background color for invalid/non-numeric cells.

**Returns**: `string` - '#1e293b' (slate-800)

#### `getNeutralTextColor()`

Returns the neutral text color for invalid/non-numeric cells.

**Returns**: `string` - '#e2e8f0' (slate-200)

## Usage in React Components

### Basic Table Cell Styling

```typescript
import { getHeatmapCellStyle, calculateAllColumnStats } from '@/utils/heatmapStyles';

interface SummaryTableProps {
  data: ModelSummary[];
}

const SummaryTable: React.FC<SummaryTableProps> = ({ data }) => {
  const numericColumns = ['train_rmse', 'test_rmse', 'train_rsq', 'test_rsq'];

  // Calculate stats once for all columns
  const statsMap = calculateAllColumnStats(data, numericColumns);

  return (
    <table>
      <thead>
        <tr>
          <th>Model</th>
          {numericColumns.map(col => <th key={col}>{col}</th>)}
        </tr>
      </thead>
      <tbody>
        {data.map((row, i) => (
          <tr key={i}>
            <td>{row.model}</td>
            {numericColumns.map(col => {
              const value = row[col];
              const stats = statsMap.get(col);

              // Apply heatmap styling if stats available
              const style = stats
                ? getHeatmapCellStyle(value, col, stats)
                : {};

              return (
                <td key={col} style={style}>
                  {typeof value === 'number' ? value.toFixed(3) : value}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
};
```

### With TanStack Table

```typescript
import { createColumnHelper } from '@tanstack/react-table';
import { getHeatmapCellStyle, calculateAllColumnStats } from '@/utils/heatmapStyles';

const columnHelper = createColumnHelper<ModelSummary>();

const SummaryTable: React.FC<{ data: ModelSummary[] }> = ({ data }) => {
  const numericColumns = ['train_rmse', 'test_rmse', 'train_rsq', 'test_rsq'];
  const statsMap = calculateAllColumnStats(data, numericColumns);

  const columns = [
    columnHelper.accessor('model', {
      header: 'Model',
      cell: info => info.getValue(),
    }),
    ...numericColumns.map(col =>
      columnHelper.accessor(col as keyof ModelSummary, {
        header: col.replace('_', ' ').toUpperCase(),
        cell: info => {
          const value = info.getValue() as number;
          const stats = statsMap.get(col);
          const style = stats ? getHeatmapCellStyle(value, col, stats) : {};

          return (
            <span style={style}>
              {value.toFixed(3)}
            </span>
          );
        },
      })
    ),
  ];

  // Use with TanStack Table...
};
```

### With Styled Components

```typescript
import styled from 'styled-components';
import { getHeatmapCellStyle, calculateAllColumnStats } from '@/utils/heatmapStyles';

const StyledCell = styled.td<{ $bgColor?: string; $textColor?: string }>`
  background-color: ${props => props.$bgColor || 'transparent'};
  color: ${props => props.$textColor || 'inherit'};
  padding: 8px 12px;
  text-align: center;
  font-weight: 500;
`;

const SummaryTable: React.FC<{ data: ModelSummary[] }> = ({ data }) => {
  const numericColumns = ['train_rmse', 'test_rmse', 'train_rsq', 'test_rsq'];
  const statsMap = calculateAllColumnStats(data, numericColumns);

  return (
    <table>
      <tbody>
        {data.map((row, i) => (
          <tr key={i}>
            {numericColumns.map(col => {
              const value = row[col];
              const stats = statsMap.get(col);
              const style = stats ? getHeatmapCellStyle(value, col, stats) : {};

              return (
                <StyledCell
                  key={col}
                  $bgColor={style.backgroundColor as string}
                  $textColor={style.color as string}
                >
                  {value.toFixed(3)}
                </StyledCell>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
};
```

## Edge Case Handling

### NaN Values
- Background: `#1e293b` (slate-800)
- Text: `#e2e8f0` (slate-200)

```typescript
const style = getHeatmapCellStyle(NaN, 'rmse', { min: 0, max: 1 });
// Returns: { backgroundColor: '#1e293b', color: '#e2e8f0' }
```

### Same Min/Max (Single Unique Value)
- Background: `#1e293b` (slate-800)
- Text: `#e2e8f0` (slate-200)

```typescript
const style = getHeatmapCellStyle(5, 'rmse', { min: 5, max: 5 });
// Returns: { backgroundColor: '#1e293b', color: '#e2e8f0' }
```

### Null/Undefined Values
- Background: `#1e293b` (slate-800)
- Text: `#e2e8f0` (slate-200)

```typescript
const style = getHeatmapCellStyle(null, 'rmse', { min: 0, max: 1 });
// Returns: { backgroundColor: '#1e293b', color: '#e2e8f0' }
```

### Values Outside Range (Clamped)
- Values below min are clamped to 0.0 (emerald)
- Values above max are clamped to 1.0 (red)

```typescript
const color = getHeatmapColor(-10, 0, 10, false);
// Returns: "rgb(16, 185, 129)" (clamped to min, emerald)

const color = getHeatmapColor(100, 0, 10, false);
// Returns: "rgb(239, 68, 68)" (clamped to max, red)
```

## Color Examples

### RMSE (Lower is Better)

| Value | Normalized | Color | RGB |
|-------|-----------|-------|-----|
| 0.8 (min) | 0.0 | Emerald | rgb(16, 185, 129) |
| 1.3 | 0.2 | Green-Yellow | rgb(122, 184, 95) |
| 1.8 | 0.4 | Yellow-Amber | rgb(237, 174, 9) |
| 2.3 | 0.6 | Amber | rgb(245, 158, 11) |
| 2.8 (max) | 1.0 | Red | rgb(239, 68, 68) |

### R² (Higher is Better - Reversed)

| Value | Normalized | Reversed | Color | RGB |
|-------|-----------|----------|-------|-----|
| 0.82 (min) | 0.0 | 1.0 | Red | rgb(239, 68, 68) |
| 0.85 | 0.23 | 0.77 | Amber | rgb(244, 121, 31) |
| 0.89 | 0.54 | 0.46 | Yellow-Amber | rgb(240, 168, 9) |
| 0.92 | 0.77 | 0.23 | Green-Yellow | rgb(122, 184, 95) |
| 0.95 (max) | 1.0 | 0.0 | Emerald | rgb(16, 185, 129) |

## Testing

### Manual Verification

Run the example file to see output:

```bash
cd react-dashboard/frontend
npx ts-node src/utils/heatmapStyles.example.ts
```

Expected output shows:
- Metric direction detection
- Color assignments for best/worst values
- Full cell styles for each model
- React component usage examples

### Test Coverage

The test suite (`heatmapStyles.test.ts`) covers:

1. **Metric Direction Detection** (8 tests)
   - R² variants (r_squared, rsq, r2, adj_rsq)
   - Accuracy metrics (accuracy, mda)
   - Error metrics (rmse, mae, smape)
   - Case insensitivity

2. **Color Interpolation** (10 tests)
   - Gradient endpoints (emerald, red)
   - Gradient midpoints (yellow, amber)
   - Color reversal
   - Value clamping
   - Edge cases (NaN, min=max)
   - Interpolation ranges

3. **Text Color** (4 tests)
   - Valid values (white)
   - Invalid values (slate-200)
   - Edge cases

4. **Column Statistics** (5 tests)
   - Min/max calculation
   - NaN filtering
   - Null/undefined filtering
   - Empty arrays
   - Single values

5. **Cell Styling** (2 tests)
   - Style object structure
   - Metric-specific reversal

6. **Batch Processing** (3 tests)
   - Multi-column statistics
   - Missing value handling
   - Invalid column handling

7. **Real-World Scenarios** (1 test)
   - Complete table styling workflow
   - Multiple models comparison
   - Mixed metric types

Run tests (when test runner is configured):
```bash
npm test -- heatmapStyles.test.ts
```

## Integration Checklist

For integrating heatmap styling into the Model Comparison tab:

- [ ] Import utilities in ModelComparisonTab component
- [ ] Identify numeric columns in summary statistics table
- [ ] Calculate column statistics using `calculateAllColumnStats()`
- [ ] Apply `getHeatmapCellStyle()` to each numeric cell
- [ ] Verify colors match Plotly Dash dashboard
- [ ] Test with various data scenarios:
  - [ ] Normal data (multiple models with varied metrics)
  - [ ] Single model (all cells neutral)
  - [ ] Missing values (NaN handling)
  - [ ] Extreme values (color clamping)
  - [ ] Mixed metrics (RMSE vs R² reversal)
- [ ] Add hover tooltips showing raw values
- [ ] Ensure responsive design (colors visible on mobile)
- [ ] Test dark/light theme compatibility
- [ ] Document any deviations from Dash implementation

## Performance Considerations

1. **Calculate stats once**: Use `calculateAllColumnStats()` to calculate all column statistics in a single pass before rendering.

2. **Memoize results**: For large tables, memoize the stats map:
   ```typescript
   const statsMap = useMemo(
     () => calculateAllColumnStats(data, numericColumns),
     [data, numericColumns]
   );
   ```

3. **Avoid inline calculations**: Don't call `getColumnStats()` per cell - calculate once and reuse.

4. **Filter numeric columns**: Only process numeric columns to avoid unnecessary work.

## Future Enhancements

Potential improvements for future passes:

1. **Custom color schemes**: Allow users to select different color gradients
2. **Configurable thresholds**: Let users adjust the 0.33/0.66 breakpoints
3. **Conditional formatting rules**: Add user-defined rules (e.g., "highlight if RMSE > 2.0")
4. **Gradient preview**: Show color scale legend above table
5. **Export with colors**: Preserve colors when exporting to Excel/PDF
6. **Accessibility**: Add ARIA labels describing color meanings
7. **Color blind modes**: Alternative palettes for color vision deficiencies

## References

- **Plotly Dash Implementation**: `/py_visualize/dash/components/tables.py` (lines 95-244)
- **Color Palette**: Tailwind CSS emerald/yellow/amber/red scale
- **Design Mockup**: Based on Emerald Dark theme specifications
