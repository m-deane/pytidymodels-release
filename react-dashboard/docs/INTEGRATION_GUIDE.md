# Heatmap Integration Guide for Model Comparison Tab

## Quick Start

This guide shows exactly how to integrate the heatmap utilities into the Model Comparison tab's Summary Statistics table.

## Step-by-Step Integration

### Step 1: Import Utilities

Add to the top of your ModelComparisonTab component:

```typescript
import {
  getHeatmapCellStyle,
  calculateAllColumnStats,
  type ColumnStats,
} from '@/utils/heatmapStyles';
```

### Step 2: Identify Numeric Columns

In your component, define which columns should have heatmap styling:

```typescript
const NUMERIC_COLUMNS = [
  'train_rmse',
  'test_rmse',
  'train_mae',
  'test_mae',
  'train_smape',
  'test_smape',
  'train_rsq',
  'test_rsq',
  'train_mda',
  'test_mda',
  'cv_rmse',
  'cv_mae',
  'cv_rsq',
  'durbin_watson',
  'max_p_value',
];
```

### Step 3: Calculate Column Statistics

Before rendering the table, calculate statistics for all numeric columns:

```typescript
const ModelComparisonTab: React.FC<Props> = ({ data }) => {
  // Calculate column stats once for the entire table
  const columnStatsMap = useMemo(() => {
    return calculateAllColumnStats(data, NUMERIC_COLUMNS);
  }, [data]);

  // ... rest of component
};
```

### Step 4: Apply Heatmap Styling to Cells

When rendering table cells, apply the heatmap style:

#### Option A: Direct Table Rendering

```typescript
<tbody>
  {data.map((row, rowIndex) => (
    <tr key={rowIndex}>
      <td>{row.model}</td>
      {NUMERIC_COLUMNS.map(column => {
        const value = row[column];
        const stats = columnStatsMap.get(column);

        // Apply heatmap styling if stats available and value is numeric
        const style = stats && typeof value === 'number'
          ? getHeatmapCellStyle(value, column, stats)
          : {};

        return (
          <td key={column} style={style}>
            {typeof value === 'number' ? value.toFixed(3) : value || '-'}
          </td>
        );
      })}
    </tr>
  ))}
</tbody>
```

#### Option B: With TanStack Table (Recommended)

If using TanStack Table (React Table):

```typescript
import { createColumnHelper } from '@tanstack/react-table';

const columnHelper = createColumnHelper<ModelSummary>();

const ModelComparisonTab: React.FC<Props> = ({ data }) => {
  const columnStatsMap = useMemo(() => {
    return calculateAllColumnStats(data, NUMERIC_COLUMNS);
  }, [data]);

  const columns = useMemo(() => [
    // Model name column (no heatmap)
    columnHelper.accessor('model', {
      header: 'Model',
      cell: info => info.getValue(),
    }),

    // Numeric columns with heatmap
    ...NUMERIC_COLUMNS.map(col =>
      columnHelper.accessor(col as keyof ModelSummary, {
        header: col.replace('_', ' ').toUpperCase(),
        cell: info => {
          const value = info.getValue() as number;
          const stats = columnStatsMap.get(col);

          // Get heatmap style
          const style = stats && typeof value === 'number'
            ? getHeatmapCellStyle(value, col, stats)
            : {};

          return (
            <span style={style}>
              {typeof value === 'number' ? value.toFixed(3) : '-'}
            </span>
          );
        },
      })
    ),
  ], [columnStatsMap]);

  // Use with TanStack Table...
  const table = useReactTable({
    data,
    columns,
    // ... other options
  });

  return (
    <table>
      {/* ... render table using table.getHeaderGroups(), table.getRowModel() */}
    </table>
  );
};
```

#### Option C: With AG Grid

If using AG Grid:

```typescript
const columnDefs = useMemo(() => [
  {
    field: 'model',
    headerName: 'Model',
    pinned: 'left',
  },
  ...NUMERIC_COLUMNS.map(col => ({
    field: col,
    headerName: col.replace('_', ' ').toUpperCase(),
    cellStyle: (params: any) => {
      const value = params.value;
      const stats = columnStatsMap.get(col);

      return stats && typeof value === 'number'
        ? getHeatmapCellStyle(value, col, stats)
        : {};
    },
    valueFormatter: (params: any) => {
      return typeof params.value === 'number'
        ? params.value.toFixed(3)
        : '-';
    },
  })),
], [columnStatsMap]);
```

### Step 5: Handle Missing Values

Ensure missing values are styled appropriately:

```typescript
const renderCell = (value: number | null | undefined, column: string) => {
  const stats = columnStatsMap.get(column);

  // For missing values, return neutral styled cell
  if (value === null || value === undefined || isNaN(value)) {
    return (
      <td style={{
        backgroundColor: '#1e293b', // slate-800
        color: '#e2e8f0', // slate-200
      }}>
        -
      </td>
    );
  }

  // For valid values, apply heatmap
  const style = stats ? getHeatmapCellStyle(value, column, stats) : {};

  return (
    <td style={style}>
      {value.toFixed(3)}
    </td>
  );
};
```

### Step 6: Add Tooltips (Optional Enhancement)

Add hover tooltips to show additional context:

```typescript
import Tooltip from '@/components/ui/Tooltip';

const renderCell = (value: number, column: string, allValues: number[]) => {
  const stats = columnStatsMap.get(column);
  const style = stats ? getHeatmapCellStyle(value, column, stats) : {};

  // Calculate percentile
  const sorted = [...allValues].sort((a, b) => a - b);
  const index = sorted.indexOf(value);
  const percentile = ((index / (sorted.length - 1)) * 100).toFixed(0);

  // Determine if this is best/worst
  const isBest = value === Math.min(...allValues) && !isHigherBetter(column) ||
                 value === Math.max(...allValues) && isHigherBetter(column);
  const isWorst = value === Math.max(...allValues) && !isHigherBetter(column) ||
                  value === Math.min(...allValues) && isHigherBetter(column);

  return (
    <Tooltip content={
      <div>
        <div><strong>{column}</strong>: {value.toFixed(4)}</div>
        <div>Percentile: {percentile}%</div>
        {isBest && <div>🏆 Best</div>}
        {isWorst && <div>⚠️ Worst</div>}
        <div>Range: {stats?.min.toFixed(3)} - {stats?.max.toFixed(3)}</div>
      </div>
    }>
      <td style={style}>
        {value.toFixed(3)}
      </td>
    </Tooltip>
  );
};
```

## Complete Example Component

Here's a complete example component with all features:

```typescript
import React, { useMemo } from 'react';
import { useTable, Column } from 'react-table';
import {
  getHeatmapCellStyle,
  calculateAllColumnStats,
  isHigherBetter,
} from '@/utils/heatmapStyles';

interface ModelSummary {
  model: string;
  formula?: string;
  train_rmse: number;
  test_rmse: number;
  train_rsq: number;
  test_rsq: number;
  train_mae: number;
  test_mae: number;
  max_p_value?: number;
}

const NUMERIC_COLUMNS = [
  'train_rmse', 'test_rmse',
  'train_rsq', 'test_rsq',
  'train_mae', 'test_mae',
  'max_p_value',
];

export const ModelComparisonTable: React.FC<{ data: ModelSummary[] }> = ({ data }) => {
  // Calculate column statistics once
  const columnStatsMap = useMemo(() => {
    return calculateAllColumnStats(data, NUMERIC_COLUMNS);
  }, [data]);

  // Define columns
  const columns = useMemo<Column<ModelSummary>[]>(() => [
    {
      Header: 'Model',
      accessor: 'model',
      Cell: ({ value }) => value,
    },
    ...NUMERIC_COLUMNS.map(col => ({
      Header: col.replace('_', ' ').toUpperCase(),
      accessor: col as keyof ModelSummary,
      Cell: ({ value }: { value: number }) => {
        const stats = columnStatsMap.get(col);

        // Handle missing values
        if (value === null || value === undefined || isNaN(value)) {
          return (
            <span style={{
              backgroundColor: '#1e293b',
              color: '#e2e8f0',
              padding: '4px 8px',
              borderRadius: '4px',
            }}>
              -
            </span>
          );
        }

        // Apply heatmap styling
        const style = stats
          ? {
              ...getHeatmapCellStyle(value, col, stats),
              padding: '4px 8px',
              borderRadius: '4px',
              fontWeight: 500,
            }
          : { padding: '4px 8px' };

        return (
          <span style={style} title={`${col}: ${value.toFixed(4)}`}>
            {value.toFixed(3)}
          </span>
        );
      },
    })),
  ], [columnStatsMap]);

  // Create table instance
  const tableInstance = useTable({ columns, data });
  const { getTableProps, getTableBodyProps, headerGroups, rows, prepareRow } = tableInstance;

  return (
    <div className="overflow-x-auto">
      <table {...getTableProps()} className="min-w-full divide-y divide-gray-700">
        <thead className="bg-slate-800">
          {headerGroups.map(headerGroup => (
            <tr {...headerGroup.getHeaderGroupProps()}>
              {headerGroup.headers.map(column => (
                <th
                  {...column.getHeaderProps()}
                  className="px-4 py-3 text-left text-xs font-medium text-gray-300 uppercase tracking-wider"
                >
                  {column.render('Header')}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody {...getTableBodyProps()} className="bg-slate-900 divide-y divide-gray-700">
          {rows.map(row => {
            prepareRow(row);
            return (
              <tr {...row.getRowProps()} className="hover:bg-slate-800">
                {row.cells.map(cell => (
                  <td {...cell.getCellProps()} className="px-4 py-3 whitespace-nowrap text-sm">
                    {cell.render('Cell')}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};
```

## Styling Considerations

### Dark Theme (Default)

The heatmap colors are designed for dark backgrounds:
- Table background: `#0f172a` (slate-900)
- Row hover: `#1e293b` (slate-800)
- Neutral cells: `#1e293b` (slate-800)
- Text on neutral: `#e2e8f0` (slate-200)
- Text on colored: `#ffffff` (white)

### Light Theme (Optional)

For light theme, adjust the neutral colors:

```typescript
import {
  getHeatmapCellStyle,
  calculateAllColumnStats,
} from '@/utils/heatmapStyles';

// Override neutral colors for light theme
const getLightThemeStyle = (value: number, column: string, stats: ColumnStats) => {
  const style = getHeatmapCellStyle(value, column, stats);

  // For light theme, use lighter neutral background
  if (style.backgroundColor === '#1e293b') {
    return {
      backgroundColor: '#f1f5f9', // slate-100
      color: '#475569', // slate-600
    };
  }

  return style;
};
```

## Performance Optimization

### Memoization

Always memoize the column stats to avoid recalculation:

```typescript
const columnStatsMap = useMemo(() => {
  console.log('Calculating column stats...'); // Should only log once
  return calculateAllColumnStats(data, NUMERIC_COLUMNS);
}, [data]); // Only recalculate when data changes
```

### Virtualization (For Large Tables)

For tables with 100+ rows, consider using virtualization:

```typescript
import { useVirtual } from 'react-virtual';

const ModelComparisonTable: React.FC<{ data: ModelSummary[] }> = ({ data }) => {
  const parentRef = React.useRef<HTMLDivElement>(null);

  const rowVirtualizer = useVirtual({
    size: data.length,
    parentRef,
    estimateSize: React.useCallback(() => 35, []),
  });

  // ... render only visible rows
};
```

## Testing Integration

### Visual Testing

1. Load real data with varied metrics
2. Verify color gradient:
   - Best values should be emerald green
   - Worst values should be red
   - Medium values should be yellow/amber
3. Check reversal:
   - R² columns: high values are green
   - RMSE columns: low values are green
4. Test edge cases:
   - Missing values show neutral styling
   - Single-value columns show neutral styling

### Automated Testing

Add integration tests:

```typescript
import { render, screen } from '@testing-library/react';
import { ModelComparisonTable } from './ModelComparisonTable';

describe('ModelComparisonTable', () => {
  const testData = [
    { model: 'A', train_rmse: 0.5, test_rsq: 0.9 },
    { model: 'B', train_rmse: 1.0, test_rsq: 0.7 },
  ];

  it('applies heatmap styling to numeric cells', () => {
    render(<ModelComparisonTable data={testData} />);

    // Check that cells have background colors
    const cells = screen.getAllByRole('cell');
    const numericCells = cells.filter(c => c.textContent?.match(/\d+\.\d+/));

    numericCells.forEach(cell => {
      const style = window.getComputedStyle(cell);
      expect(style.backgroundColor).not.toBe('transparent');
    });
  });

  it('reverses colors for R² metrics', () => {
    render(<ModelComparisonTable data={testData} />);

    // Model A has higher R² (0.9) - should be greener than Model B (0.7)
    // This is hard to test without visual inspection, but we can check
    // that different values get different colors
  });
});
```

## Troubleshooting

### Colors Not Appearing

**Problem**: Cells don't have colored backgrounds

**Solutions**:
1. Check that `columnStatsMap` is calculated: `console.log(columnStatsMap)`
2. Verify numeric columns are spelled correctly
3. Ensure data has numeric values: `console.log(typeof data[0].train_rmse)`
4. Check that styles are applied: `console.log(getHeatmapCellStyle(...))`

### Wrong Colors (Red vs Green)

**Problem**: Best values are red instead of green

**Solutions**:
1. Verify metric name includes "r2", "rsq", or "accuracy" for reversal
2. Check column name spelling
3. Test `isHigherBetter(columnName)` manually

### All Cells Same Color

**Problem**: All cells in a column have the same color

**Solutions**:
1. Check if min equals max: `console.log(columnStatsMap.get('column'))`
2. Verify data has variation: `console.log(data.map(d => d.column))`
3. Check for data transformation issues

### Performance Issues

**Problem**: Table is slow to render

**Solutions**:
1. Ensure `columnStatsMap` is memoized with `useMemo`
2. Use `React.memo` for cell components
3. Consider virtualization for large tables
4. Profile with React DevTools

## Next Steps

After integration:

1. **Visual verification**: Compare with Plotly Dash dashboard
2. **User testing**: Get feedback on color choices
3. **Accessibility audit**: Test with screen readers
4. **Performance testing**: Measure render time with large datasets
5. **Documentation**: Update user guide with heatmap feature

## Support

For questions or issues:
- Review `/react-dashboard/HEATMAP_IMPLEMENTATION.md`
- Check `/react-dashboard/HEATMAP_COLORS_REFERENCE.md`
- See examples in `/react-dashboard/frontend/src/utils/heatmapStyles.example.ts`
- Run verification: `node react-dashboard/verify-heatmap.js`
