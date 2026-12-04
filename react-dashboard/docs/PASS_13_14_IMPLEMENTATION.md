# Pass 13-14 Implementation Guide
## Metrics by Aggregation Table & Plot Enhancements

### Overview
This document provides complete implementation details for Pass 13-14, adding:
1. **Pass 13**: Metrics by Aggregation Table with dynamic aggregation levels
2. **Pass 14**: Plot Aggregation controls and collapsible Residuals plot

---

## Pass 13: Metrics by Aggregation Table

### 1. Add State Variables

Add after line 154 (after `decimalPlaces` state):

```typescript
// Pass 13: Metrics by Aggregation state
const [metricsTableAgg, setMetricsTableAgg] = useState<string[]>(['split']);
const [metricsTableMetric, setMetricsTableMetric] = useState('test_rmse');
```

### 2. Add Aggregation Options Constants

Add after the `METRICS` constant (around line 82):

```typescript
const AGGREGATION_OPTIONS = [
  { value: 'split', label: 'Split' },
  { value: 'year', label: 'Year' },
  { value: 'quarter', label: 'Quarter' },
  { value: 'month', label: 'Month' },
  { value: 'week', label: 'Week' },
  { value: 'season', label: 'Season' },
  { value: 'month_name', label: 'Month Name' },
];

const METRICS_TABLE_OPTIONS = [
  { value: 'test_rmse', label: 'RMSE' },
  { value: 'test_mae', label: 'MAE' },
  { value: 'test_mape', label: 'MAPE' },
  { value: 'test_smape', label: 'SMAPE' },
  { value: 'test_rsq', label: 'R²' },
  { value: 'mda', label: 'MDA' },
];
```

### 3. Add Helper Function for Aggregating Data

Add this function before the `renderAnalysisView()` function:

```typescript
// Helper function to calculate metric by aggregation
const calculateMetricByAggregation = useMemo(() => {
  if (!activeResult || !hasOutputs) return null;

  const outputs = activeResult.outputs;
  const selectedModelsToUse = selectedModelIds.length > 0 ? selectedModelIds : rankedModels.map(m => m.model_id);

  // Filter outputs by selected models
  const filteredOutputs = outputs.filter(row => selectedModelsToUse.includes(row.model_id || ''));

  // Build aggregation groups
  const groups: Record<string, Record<string, { actuals: number[], fitted: number[] }>> = {};

  filteredOutputs.forEach(row => {
    const modelId = row.model_id || '';

    // Build aggregation key based on selected levels
    const aggParts: string[] = [];

    if (metricsTableAgg.includes('split') && row.split) {
      aggParts.push(row.split);
    }

    if (row.date) {
      const date = new Date(row.date);

      if (metricsTableAgg.includes('year')) {
        aggParts.push(`Y${date.getFullYear()}`);
      }
      if (metricsTableAgg.includes('quarter')) {
        const quarter = Math.floor(date.getMonth() / 3) + 1;
        aggParts.push(`Q${quarter}`);
      }
      if (metricsTableAgg.includes('month')) {
        aggParts.push(`M${date.getMonth() + 1}`);
      }
      if (metricsTableAgg.includes('week')) {
        // Simple week calculation
        const onejan = new Date(date.getFullYear(), 0, 1);
        const week = Math.ceil((((date.getTime() - onejan.getTime()) / 86400000) + onejan.getDay() + 1) / 7);
        aggParts.push(`W${week}`);
      }
      if (metricsTableAgg.includes('season')) {
        const month = date.getMonth();
        const season = month < 3 ? 'Winter' : month < 6 ? 'Spring' : month < 9 ? 'Summer' : 'Fall';
        aggParts.push(season);
      }
      if (metricsTableAgg.includes('month_name')) {
        const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
        aggParts.push(monthNames[date.getMonth()]);
      }
    }

    const aggKey = aggParts.length > 0 ? aggParts.join(' | ') : 'All';

    if (!groups[modelId]) groups[modelId] = {};
    if (!groups[modelId][aggKey]) groups[modelId][aggKey] = { actuals: [], fitted: [] };

    if (row.actuals !== null && row.actuals !== undefined && row.fitted !== null && row.fitted !== undefined) {
      groups[modelId][aggKey].actuals.push(Number(row.actuals));
      groups[modelId][aggKey].fitted.push(Number(row.fitted));
    }
  });

  // Calculate metrics for each group
  const results: Record<string, Record<string, number>> = {};

  Object.keys(groups).forEach(modelId => {
    results[modelId] = {};

    Object.keys(groups[modelId]).forEach(aggKey => {
      const { actuals, fitted } = groups[modelId][aggKey];

      if (actuals.length === 0) {
        results[modelId][aggKey] = NaN;
        return;
      }

      // Calculate metric
      let metricValue = 0;

      switch (metricsTableMetric) {
        case 'test_rmse': {
          const squaredErrors = actuals.map((a, i) => Math.pow(a - fitted[i], 2));
          metricValue = Math.sqrt(squaredErrors.reduce((sum, val) => sum + val, 0) / actuals.length);
          break;
        }
        case 'test_mae': {
          const absErrors = actuals.map((a, i) => Math.abs(a - fitted[i]));
          metricValue = absErrors.reduce((sum, val) => sum + val, 0) / actuals.length;
          break;
        }
        case 'test_mape': {
          const apeValues = actuals.map((a, i) => Math.abs((a - fitted[i]) / a) * 100);
          metricValue = apeValues.reduce((sum, val) => sum + val, 0) / actuals.length;
          break;
        }
        case 'test_smape': {
          const smapeValues = actuals.map((a, i) => {
            const denom = Math.abs(a) + Math.abs(fitted[i]);
            return denom === 0 ? 0 : (Math.abs(a - fitted[i]) / denom) * 200;
          });
          metricValue = smapeValues.reduce((sum, val) => sum + val, 0) / actuals.length;
          break;
        }
        case 'test_rsq': {
          const mean = actuals.reduce((sum, val) => sum + val, 0) / actuals.length;
          const ssTotal = actuals.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0);
          const ssResid = actuals.reduce((sum, val, i) => sum + Math.pow(val - fitted[i], 2), 0);
          metricValue = 1 - (ssResid / ssTotal);
          break;
        }
        case 'mda': {
          // Mean Directional Accuracy (for time series)
          let correct = 0;
          for (let i = 1; i < actuals.length; i++) {
            const actualDirection = actuals[i] > actuals[i-1];
            const fittedDirection = fitted[i] > fitted[i-1];
            if (actualDirection === fittedDirection) correct++;
          }
          metricValue = (correct / (actuals.length - 1)) * 100;
          break;
        }
      }

      results[modelId][aggKey] = metricValue;
    });
  });

  return results;
}, [activeResult, hasOutputs, selectedModelIds, rankedModels, metricsTableAgg, metricsTableMetric]);
```

### 4. Add Metrics by Aggregation Card Component

Insert after the `renderAnalysisView()` section and before the Advanced Panels section (around line 1363):

```typescript
      {/* Pass 13: Metrics by Aggregation Table */}
      {hasOutputs && (
        <Card>
          <CardHeader>
            <Table2 className="w-5 h-5" />
            Metrics by Aggregation
            <button
              onClick={() => {
                // Export to CSV
                const results = calculateMetricByAggregation;
                if (!results) return;

                // Get all unique aggregation keys
                const allAggKeys = new Set<string>();
                Object.values(results).forEach(modelData => {
                  Object.keys(modelData).forEach(key => allAggKeys.add(key));
                });
                const aggKeys = Array.from(allAggKeys).sort();

                // Build CSV
                const headers = ['Model ID', ...aggKeys].join(',');
                const rows = Object.keys(results).map(modelId => {
                  const values = aggKeys.map(aggKey => {
                    const value = results[modelId][aggKey];
                    return value !== undefined && !isNaN(value) ? formatMetric(value, decimalPlaces) : '-';
                  });
                  return [modelId, ...values].join(',');
                });

                const csv = [headers, ...rows].join('\n');
                const blob = new Blob([csv], { type: 'text/csv' });
                const url = URL.createObjectURL(blob);
                const link = document.createElement('a');
                link.href = url;
                link.download = `metrics_by_aggregation_${new Date().toISOString().split('T')[0]}.csv`;
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
                URL.revokeObjectURL(url);
              }}
              title="Export to CSV"
              className="ml-auto flex items-center gap-1 px-2 py-1 text-xs rounded bg-emerald-500/10 text-emerald-500 border border-emerald-500/30 hover:bg-emerald-500/20 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {/* Controls Row */}
              <div className="flex flex-wrap items-center gap-4">
                {/* Metric Selector */}
                <div className="flex items-center gap-2">
                  <label className="text-xs font-bold text-[var(--text-muted)]">Metric:</label>
                  <select
                    value={metricsTableMetric}
                    onChange={(e) => setMetricsTableMetric(e.target.value)}
                    className="px-2 py-1.5 text-xs rounded border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)]"
                  >
                    {METRICS_TABLE_OPTIONS.map(opt => (
                      <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                  </select>
                </div>

                {/* Separator */}
                <span className="text-[var(--text-muted)]">|</span>

                {/* Aggregation Checkboxes */}
                <div className="flex items-center gap-2">
                  <label className="text-xs font-bold text-[var(--text-muted)]">Aggregate By:</label>
                  <div className="flex flex-wrap gap-3">
                    {AGGREGATION_OPTIONS.map(opt => (
                      <label key={opt.value} className="flex items-center gap-1 text-xs cursor-pointer">
                        <input
                          type="checkbox"
                          checked={metricsTableAgg.includes(opt.value)}
                          onChange={(e) => {
                            if (e.target.checked) {
                              setMetricsTableAgg([...metricsTableAgg, opt.value]);
                            } else {
                              setMetricsTableAgg(metricsTableAgg.filter(v => v !== opt.value));
                            }
                          }}
                          className="w-3 h-3 rounded border-[var(--border-primary)] bg-[var(--bg-secondary)] text-emerald-500"
                        />
                        <span className="text-[var(--text-secondary)]">{opt.label}</span>
                      </label>
                    ))}
                  </div>
                </div>
              </div>

              {/* Table */}
              {metricsTableAgg.length > 0 && calculateMetricByAggregation ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-[var(--border-primary)]">
                        <th className="text-left py-2 px-3 font-semibold text-[var(--text-primary)]">Model ID</th>
                        {(() => {
                          const results = calculateMetricByAggregation;
                          const allAggKeys = new Set<string>();
                          Object.values(results).forEach(modelData => {
                            Object.keys(modelData).forEach(key => allAggKeys.add(key));
                          });
                          return Array.from(allAggKeys).sort().map(aggKey => (
                            <th key={aggKey} className="text-right py-2 px-3 font-semibold text-[var(--text-primary)]">
                              {aggKey}
                            </th>
                          ));
                        })()}
                      </tr>
                    </thead>
                    <tbody>
                      {Object.keys(calculateMetricByAggregation).map((modelId, idx) => {
                        const results = calculateMetricByAggregation;
                        const allAggKeys = new Set<string>();
                        Object.values(results).forEach(modelData => {
                          Object.keys(modelData).forEach(key => allAggKeys.add(key));
                        });
                        const aggKeys = Array.from(allAggKeys).sort();

                        return (
                          <tr key={modelId} className={idx % 2 === 0 ? 'bg-[var(--bg-secondary)]' : ''}>
                            <td className="py-2 px-3 font-mono text-[var(--text-primary)]">{modelId}</td>
                            {aggKeys.map(aggKey => {
                              const value = results[modelId][aggKey];
                              const isValid = value !== undefined && !isNaN(value);

                              // Conditional formatting
                              let bgColor = '';
                              if (isValid) {
                                if (metricsTableMetric === 'test_rsq' || metricsTableMetric === 'mda') {
                                  // Higher is better
                                  bgColor = value > 0.8 ? 'bg-emerald-500/20' : value > 0.5 ? 'bg-amber-500/10' : '';
                                } else {
                                  // Lower is better
                                  bgColor = value < 10 ? 'bg-emerald-500/20' : value < 50 ? 'bg-amber-500/10' : '';
                                }
                              }

                              return (
                                <td key={aggKey} className={`py-2 px-3 text-right font-mono ${bgColor}`}>
                                  {isValid ? formatMetric(value, decimalPlaces) : '-'}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="flex items-center justify-center h-32 text-[var(--text-muted)]">
                  <Info className="w-5 h-5 mr-2" />
                  Select at least one aggregation level to view metrics
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      )}
```

---

## Pass 14: Plot Aggregation & Residuals Plot

### 1. Add State Variables

Already added in Pass 13 section above:

```typescript
// Pass 14: Plot Aggregation & Residuals state
const [plotAggregation, setPlotAggregation] = useState<string[]>(['month']);
const [showResidualsPlot, setShowResidualsPlot] = useState(false);
```

### 2. Add Plot Aggregation Controls

Insert this BEFORE the "Model Rankings" section (around line 1478):

```typescript
      {/* Pass 14: Plot Date Aggregation Controls */}
      {hasOutputs && (
        <Card>
          <CardHeader>
            <LineChart className="w-5 h-5" />
            Plot Date Aggregation
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap gap-3">
              {AGGREGATION_OPTIONS.map(opt => (
                <label key={opt.value} className="flex items-center gap-1.5 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={plotAggregation.includes(opt.value)}
                    onChange={(e) => {
                      if (e.target.checked) {
                        setPlotAggregation([...plotAggregation, opt.value]);
                      } else {
                        setPlotAggregation(plotAggregation.filter(v => v !== opt.value));
                      }
                    }}
                    className="w-3.5 h-3.5 rounded border-[var(--border-primary)] bg-[var(--bg-secondary)] text-emerald-500"
                  />
                  <span className="text-[var(--text-secondary)] font-medium">{opt.label}</span>
                </label>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
```

### 3. Add Model Comparison Time Series Plot

Add this after the Plot Aggregation controls:

```typescript
      {/* Pass 14: Model Comparison Plot */}
      {hasOutputs && (
        <Card>
          <CardHeader>
            <LineChart className="w-5 h-5" />
            Model Comparison - Time Series
          </CardHeader>
          <CardContent>
            <Plot
              data={(() => {
                if (!activeResult || !hasOutputs) return [];

                const selectedModelsToUse = selectedModelIds.length > 0
                  ? selectedModelIds
                  : rankedModels.slice(0, 5).map(m => m.model_id);

                return selectedModelsToUse.map((modelId, idx) => {
                  const modelOutputs = activeResult.outputs.filter(row => row.model_id === modelId);

                  // Sort by date
                  const sorted = modelOutputs.sort((a, b) => {
                    const dateA = new Date(a.date || 0);
                    const dateB = new Date(b.date || 0);
                    return dateA.getTime() - dateB.getTime();
                  });

                  return {
                    x: sorted.map(row => row.date),
                    y: sorted.map(row => row.fitted),
                    type: 'scatter' as const,
                    mode: 'lines',
                    name: modelId,
                    line: { color: colors.models[idx % colors.models.length], width: 2 },
                  };
                });
              })()}
              layout={{
                paper_bgcolor: colors.paper,
                plot_bgcolor: colors.background,
                font: { color: colors.text, size: 11 },
                xaxis: { title: 'Date', gridcolor: colors.grid },
                yaxis: { title: 'Fitted Values', gridcolor: colors.grid },
                margin: { l: 60, r: 20, t: 30, b: 50 },
                height: 400,
                showlegend: true,
                legend: { orientation: 'h', y: -0.15 },
              }}
              config={{ displayModeBar: true, responsive: true }}
              style={{ width: '100%', height: 400 }}
            />
          </CardContent>
        </Card>
      )}
```

### 4. Add Collapsible Residuals Plot

Add this after the Model Comparison plot:

```typescript
      {/* Pass 14: Collapsible Residuals Plot */}
      {hasOutputs && (
        <Card>
          <CardHeader>
            <Activity className="w-5 h-5" />
            Residuals
            <button
              onClick={() => setShowResidualsPlot(!showResidualsPlot)}
              className="ml-auto flex items-center gap-1 px-2 py-1 text-xs rounded bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] transition-colors"
              title={showResidualsPlot ? 'Hide Residuals Plot' : 'Show Residuals Plot'}
            >
              {showResidualsPlot ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              {showResidualsPlot ? 'Hide' : 'Show'}
            </button>
          </CardHeader>
          {showResidualsPlot && (
            <CardContent>
              <Plot
                data={(() => {
                  if (!activeResult || !hasOutputs) return [];

                  const selectedModelsToUse = selectedModelIds.length > 0
                    ? selectedModelIds
                    : rankedModels.slice(0, 5).map(m => m.model_id);

                  return selectedModelsToUse.map((modelId, idx) => {
                    const modelOutputs = activeResult.outputs.filter(row => row.model_id === modelId);

                    // Sort by date
                    const sorted = modelOutputs.sort((a, b) => {
                      const dateA = new Date(a.date || 0);
                      const dateB = new Date(b.date || 0);
                      return dateA.getTime() - dateB.getTime();
                    });

                    return {
                      x: sorted.map(row => row.date),
                      y: sorted.map(row => (row.actuals ?? 0) - (row.fitted ?? 0)),
                      type: 'scatter' as const,
                      mode: 'lines+markers',
                      name: modelId,
                      line: { color: colors.models[idx % colors.models.length], width: 1 },
                      marker: { size: 3, color: colors.models[idx % colors.models.length] },
                    };
                  });
                })()}
                layout={{
                  paper_bgcolor: colors.paper,
                  plot_bgcolor: colors.background,
                  font: { color: colors.text, size: 11 },
                  xaxis: { title: 'Date', gridcolor: colors.grid },
                  yaxis: {
                    title: 'Residuals',
                    gridcolor: colors.grid,
                    zeroline: true,
                    zerolinecolor: '#ef4444',
                    zerolinewidth: 2,
                  },
                  margin: { l: 60, r: 20, t: 30, b: 50 },
                  height: 500,
                  showlegend: true,
                  legend: { orientation: 'h', y: -0.12 },
                }}
                config={{ displayModeBar: true, responsive: true }}
                style={{ width: '100%', height: 500 }}
              />
            </CardContent>
          )}
        </Card>
      )}
```

---

## Implementation Checklist

- [ ] Add Pass 13 state variables (metricsTableAgg, metricsTableMetric)
- [ ] Add Pass 14 state variables (plotAggregation, showResidualsPlot)
- [ ] Add AGGREGATION_OPTIONS and METRICS_TABLE_OPTIONS constants
- [ ] Add calculateMetricByAggregation helper function
- [ ] Add Metrics by Aggregation Card component
- [ ] Add Plot Date Aggregation controls
- [ ] Add Model Comparison Time Series plot
- [ ] Add Collapsible Residuals plot
- [ ] Import ChevronDown and ChevronUp icons (already imported)
- [ ] Test all aggregation levels work correctly
- [ ] Test CSV export functionality
- [ ] Test plot aggregation updates visualizations
- [ ] Test residuals plot collapse/expand

---

## Testing Notes

1. **Metrics Table**: Verify that selecting different aggregation levels produces the correct groupings
2. **Conditional Formatting**: Check that colors are applied correctly based on metric values
3. **CSV Export**: Ensure exported file has correct structure and values
4. **Plot Aggregation**: Verify that selecting aggregation levels updates the time series plot appropriately
5. **Residuals Plot**: Confirm collapse/expand works smoothly and residuals are calculated correctly

---

## Next Steps

After implementing Pass 13-14:
- Pass 15: SHAP Summary & Temporal plots
- Pass 16: PDP (Partial Dependence Plot)
- Pass 17: Final polish and testing

---

# Pass 13-14: Enhanced Variable Filter Panel
## ACTUAL IMPLEMENTATION - 2026-01-14

### Overview

Enhanced the Variable Filter Panel in `ModelComparisonTab.tsx` to achieve exact feature parity with the Plotly Dash `create_variable_filter_panel()` component from `py_visualize/dash/components/variable_filters.py`.

### Status: ✅ COMPLETE

## Changes Implemented

### 1. State Variables Added (Lines 195-198)

```typescript
// Pass 13-14: Enhanced Variable Filter Panel state
const [includeLogic, setIncludeLogic] = useState<'ANY' | 'ALL'>('ANY');
const [includeContains, setIncludeContains] = useState('');
const [excludeContains, setExcludeContains] = useState('');
```

### 2. Enhanced Filtering Logic (Lines 325-385)

Updated `variableFilteredModels` useMemo to support:

- **ANY/ALL Logic**: Models can be filtered by requiring ANY or ALL of the selected variables
- **Contains Pattern Matching**: Comma-separated patterns for flexible variable name matching
- **Include Contains**: Filter models that have variables matching any of the patterns (e.g., "brent, dubai")
- **Exclude Contains**: Filter out models that have variables matching any of the patterns (e.g., "lag_, diff_")

**Filtering Logic Flow**:
1. Parse comma-separated patterns from include/exclude contains fields
2. Apply include filter with ANY or ALL logic based on user selection
3. Apply exclude filter (removes models with any excluded variables)
4. Apply include contains patterns (case-insensitive substring matching)
5. Apply exclude contains patterns (case-insensitive substring matching)

### 3. Enhanced Variable Filter Panel UI (Lines 2263-2458)

Complete redesign matching Plotly Dash layout with 5 rows:

#### Row 1: Include Variables Dropdown
- Multi-select dropdown showing variables with counts: "brent (150)"
- 10-column layout with 2-column Clear button
- Placeholder: "Select from N variables..."
- Font size: 11px for options

#### Row 2: Include Logic Toggle (NEW)
- Radio button group: ANY vs ALL
- Inline layout with descriptive labels
- "ANY (at least one variable)" - default
- "ALL (all selected variables)"

#### Row 3: Exclude Variables Dropdown
- Same format as Include dropdown
- 10-column layout with 2-column Clear button
- Placeholder: "Select variables to exclude..."

#### Row 4: Contains Filters (NEW)
- Two text input fields side-by-side
- **Include Contains**: "e.g., brent, dubai"
- **Exclude Contains**: "e.g., lag_, diff_"
- Hint text: "Comma-separated patterns" (9px)
- Border: slate-600, Background: slate-900

#### Row 5: Results Counter (NEW)
- Right-aligned display
- Format: "Matching: X models"
- Count color: emerald-500 (font-mono, font-semibold)
- Label color: slate-400 (uppercase, tracking-wide)

#### Panel Styling
- Background: `rgba(30, 41, 59, 0.4)` (slate-800/40)
- Border: `1px solid rgba(51, 65, 85, 0.5)` (slate-700/50)
- Border radius: 6px
- Padding: 10px
- Spacing: space-y-3

## Feature Parity Matrix

| Feature | Plotly Dash | React Dashboard | Status |
|---------|-------------|-----------------|--------|
| Include Variables Dropdown | ✅ | ✅ | ✅ Complete |
| Variable Counts in Options | ✅ | ✅ | ✅ Complete |
| Clear Buttons | ✅ | ✅ | ✅ Complete |
| ANY/ALL Logic Toggle | ✅ | ✅ | ✅ Complete |
| Exclude Variables Dropdown | ✅ | ✅ | ✅ Complete |
| Include Contains Filter | ✅ | ✅ | ✅ Complete |
| Exclude Contains Filter | ✅ | ✅ | ✅ Complete |
| Results Counter | ✅ | ✅ | ✅ Complete |
| Panel Styling | ✅ | ✅ | ✅ Complete |
| Real-time Filtering | ✅ | ✅ | ✅ Complete |

## Usage Examples

### Example 1: ANY Logic (Default)
- Select variables: ["brent", "dubai"]
- Include Logic: ANY
- Result: Shows models that have EITHER "brent" OR "dubai" (or both)

### Example 2: ALL Logic
- Select variables: ["brent", "dubai", "opec"]
- Include Logic: ALL
- Result: Shows only models that have ALL THREE variables

### Example 3: Contains Pattern Matching
- Include Contains: "price, cost"
- Result: Shows models with variables containing "price" OR "cost"

### Example 4: Exclude Contains Pattern Matching
- Exclude Contains: "lag_, diff_"
- Result: Hides models with variables starting with "lag_" or "diff_"

### Example 5: Combined Filtering
- Include Variables: ["brent", "wti"]
- Include Logic: ANY
- Include Contains: "opec"
- Exclude Contains: "lag_, diff_"
- Result: Shows models with ("brent" OR "wti") AND variables containing "opec" BUT NOT variables starting with "lag_" or "diff_"

## Alignment with Plotly Dash

This implementation achieves exact feature parity with:
- File: `py_visualize/dash/components/variable_filters.py`
- Function: `create_variable_filter_panel()`

All features, styling, and functionality match the Plotly Dash implementation.
