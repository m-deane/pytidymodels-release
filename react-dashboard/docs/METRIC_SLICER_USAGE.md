# MetricSlicer Component Usage

The MetricSlicer component provides a Power BI-style metric range filter with mini histogram visualization.

## Features

- **Mini histogram** showing distribution of metric values
- **Range slider** with min/max numeric inputs
- **Robust range calculation** using percentiles (clip_percentile=2.0 to handle outliers)
- **Proper formatting** of metric names (train_smape → Train SMAPE)
- **Color scheme**: emerald-500 (#10b981) for selected bars, slate-500 dimmed for out of range
- **KDE overlay** when histogram has few bins (optional, shown when < 8 non-empty bins)
- **Reset button** to reset to full range
- **Theme-aware styling** (dark/light)

## Import

```typescript
import { MetricSlicer, formatMetricName, calculateRobustRange } from '@/components/charts';
```

## Basic Usage

```typescript
import { useState } from 'react';
import { MetricSlicer } from '@/components/charts';

function ModelComparisonTab() {
  // Example metric values from your models
  const trainSmapeValues = [12.5, 15.2, 14.8, 13.1, 16.7, 14.2, 15.9, 13.5];

  // Track the current filter range
  const [smapeRange, setSmapeRange] = useState<[number, number]>([0, 100]);

  return (
    <div>
      <MetricSlicer
        metricId="train_smape"
        label="Train SMAPE"
        values={trainSmapeValues}
        currentRange={smapeRange}
        onRangeChange={setSmapeRange}
        isDark={true}
        showKDE={true}
        clipPercentile={2.0}
      />
    </div>
  );
}
```

## Props

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `metricId` | `string` | required | Unique metric identifier |
| `label` | `string` | required | Display label for the metric |
| `values` | `number[]` | required | Array of metric values from all models |
| `currentRange` | `[number, number]` | required | Current selected range [min, max] |
| `onRangeChange` | `(range: [number, number]) => void` | required | Callback when range changes |
| `isDark` | `boolean` | `true` | Dark theme flag |
| `showKDE` | `boolean` | `true` | Show KDE overlay when histogram is sparse |
| `clipPercentile` | `number` | `2.0` | Percentile for robust range calculation |

## Advanced Usage: Multiple Slicers

```typescript
import { useState, useMemo } from 'react';
import { MetricSlicer, formatMetricName } from '@/components/charts';

interface MetricFilter {
  id: string;
  range: [number, number];
}

function ModelComparisonTab() {
  // Model metrics data
  const modelMetrics = [
    { id: 'model1', train_smape: 12.5, test_smape: 14.2, train_rsq: 0.85 },
    { id: 'model2', train_smape: 15.2, test_smape: 16.1, train_rsq: 0.82 },
    { id: 'model3', train_smape: 14.8, test_smape: 15.5, train_rsq: 0.83 },
  ];

  // Track filters for each metric
  const [filters, setFilters] = useState<Record<string, [number, number]>>({
    train_smape: [0, 100],
    test_smape: [0, 100],
    train_rsq: [0, 1],
  });

  // Extract metric values
  const metricValues = useMemo(() => ({
    train_smape: modelMetrics.map(m => m.train_smape),
    test_smape: modelMetrics.map(m => m.test_smape),
    train_rsq: modelMetrics.map(m => m.train_rsq),
  }), [modelMetrics]);

  // Filter models based on all metric ranges
  const filteredModels = useMemo(() => {
    return modelMetrics.filter(model => {
      return Object.entries(filters).every(([metricId, [min, max]]) => {
        const value = model[metricId as keyof typeof model];
        return typeof value === 'number' && value >= min && value <= max;
      });
    });
  }, [modelMetrics, filters]);

  // Handle range change for a specific metric
  const handleRangeChange = (metricId: string) => (range: [number, number]) => {
    setFilters(prev => ({ ...prev, [metricId]: range }));
  };

  return (
    <div className="metric-slicers-container" style={{
      display: 'flex',
      gap: '12px',
      marginBottom: '16px',
      overflowX: 'auto',
    }}>
      {Object.keys(filters).map(metricId => (
        <MetricSlicer
          key={metricId}
          metricId={metricId}
          label={formatMetricName(metricId)}
          values={metricValues[metricId as keyof typeof metricValues]}
          currentRange={filters[metricId]}
          onRangeChange={handleRangeChange(metricId)}
          isDark={true}
        />
      ))}

      <div>
        <p>Showing {filteredModels.length} of {modelMetrics.length} models</p>
      </div>
    </div>
  );
}
```

## Helper Functions

### `formatMetricName(metric: string): string`

Formats metric names for display:
- `train_smape` → "Train SMAPE"
- `test_rmse` → "Test RMSE"
- `adj_rsq` → "Adj R²"

```typescript
import { formatMetricName } from '@/components/charts';

const label = formatMetricName('train_smape'); // "Train SMAPE"
```

### `calculateRobustRange(values: number[], clipPercentile?: number): [number, number]`

Calculates robust min/max using percentile clipping to handle outliers:

```typescript
import { calculateRobustRange } from '@/components/charts';

const values = [1, 2, 3, 4, 5, 100]; // 100 is an outlier
const range = calculateRobustRange(values, 2.0); // [1.1, 5.98] (clips outliers)
```

## Integration with Model Comparison Tab

This component matches the Plotly Dash implementation in `py_visualize/dash/components/metric_slicers.py`. It should be integrated into the Model Comparison tab to enable filtering models by metrics.

### Example Integration

```typescript
// In ModelComparisonTab.tsx

// 1. Calculate metrics for all models
const modelMetrics = useMemo(() => {
  return calculateModelMetrics(outputs, stats, coefficients, cvResults);
}, [outputs, stats, coefficients, cvResults]);

// 2. Get available metrics
const availableMetrics = useMemo(() => {
  return getAvailableMetrics(modelMetrics);
}, [modelMetrics]);

// 3. Render slicers
<div className="metric-slicers-section">
  {selectedMetrics.map(metricId => (
    <MetricSlicer
      key={metricId}
      metricId={metricId}
      label={formatMetricName(metricId)}
      values={modelMetrics.map(m => m[metricId]).filter(v => v !== undefined)}
      currentRange={metricFilters[metricId] || calculateRobustRange(values)}
      onRangeChange={(range) => handleMetricFilterChange(metricId, range)}
      isDark={theme === 'dark'}
    />
  ))}
</div>
```

## Styling

The component uses inline styles for maximum portability and matches the emerald theme:

- **Selected bars**: `rgba(16, 185, 129, 0.85)` (emerald-500)
- **Out of range bars**: `rgba(100, 116, 139, 0.3)` (slate-500 dimmed)
- **KDE overlay**: `rgba(251, 191, 36, 0.8)` (amber-400)
- **Reset button**: emerald-500 border with hover effect

## Performance

- Uses `useMemo` for expensive calculations (histogram, KDE, range calculations)
- Efficient range slider with dual thumbs (HTML5 range inputs)
- Debounced input changes to prevent excessive re-renders
- Adaptive binning based on data distribution (quantile-based for skewed data)

## Accessibility

- Proper ARIA labels for screen readers
- Keyboard navigation support on all inputs
- Focus indicators on slider thumbs
- Reset button for quick restoration of full range
