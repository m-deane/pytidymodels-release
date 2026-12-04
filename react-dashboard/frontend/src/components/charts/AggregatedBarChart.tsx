/**
 * AggregatedBarChart - Groups data by a category column,
 * aggregates a value column (mean/sum/count/median), and
 * renders a sorted bar chart.
 */

import { SafePlot as Plot } from './SafePlot';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';

export interface AggregatedBarChartProps {
  data: Record<string, unknown>[];
  categoryColumn: string;
  valueColumn: string;
  aggregation: 'mean' | 'sum' | 'count' | 'median';
  height?: number;
  facetColumn?: string | null;
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function aggregateValues(values: number[], aggregation: 'mean' | 'sum' | 'count' | 'median'): number {
  switch (aggregation) {
    case 'count':
      return values.length;
    case 'sum':
      return values.reduce((a, b) => a + b, 0);
    case 'median':
      return computeMedian(values);
    case 'mean':
    default:
      return values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : 0;
  }
}

export function AggregatedBarChart({
  data,
  categoryColumn,
  valueColumn,
  aggregation,
  height = 350,
  facetColumn,
}: AggregatedBarChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  // Bar fills cycle the active palette colourway.
  const barColorway = getPlotlyThemeTokens().colorway;

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const aggLabel =
    aggregation === 'count'
      ? 'Count'
      : `${aggregation.charAt(0).toUpperCase() + aggregation.slice(1)} of ${valueColumn}`;

  // The bridge themes the primary `xaxis`/`yaxis`; faceted subplots create
  // `xaxisN`/`yaxisN` we must theme per-axis, so pull the resolved grid colour
  // out of the themed layout once.
  const themedXAxis = themedLayout.xaxis as Partial<Plotly.LayoutAxis> | undefined;
  const gridColor = themedXAxis?.gridcolor;

  // Faceted mode
  if (facetColumn) {
    const facetValues = [...new Set(data.map((r) => String(r[facetColumn] ?? '(empty)')))].sort();
    if (facetValues.length > 1 && facetValues.length <= 20) {
      const cols = Math.min(facetValues.length, 3);
      const rows = Math.ceil(facetValues.length / cols);
      const plotHeight = Math.max(height, rows * 280);

      const traces: Plotly.Data[] = [];
      let globalMax = 0;

      facetValues.forEach((fv, idx) => {
        const facetRows = data.filter((r) => String(r[facetColumn] ?? '(empty)') === fv);
        const groups = new Map<string, number[]>();
        for (const row of facetRows) {
          const key = String(row[categoryColumn] ?? '(empty)');
          const val = Number(row[valueColumn]);
          if (!groups.has(key)) groups.set(key, []);
          if (!isNaN(val)) groups.get(key)!.push(val);
        }

        const aggregated: { label: string; value: number }[] = [];
        for (const [label, values] of groups) {
          aggregated.push({ label, value: aggregateValues(values, aggregation) });
        }
        aggregated.sort((a, b) => b.value - a.value);

        const maxVal = aggregated.length > 0 ? Math.max(...aggregated.map((a) => a.value)) : 0;
        if (maxVal > globalMax) globalMax = maxVal;

        const axIdx = idx === 0 ? '' : String(idx + 1);
        traces.push({
          x: aggregated.map((d) => d.label),
          y: aggregated.map((d) => d.value),
          type: 'bar',
          marker: { color: barColorway[idx % barColorway.length], opacity: 0.85 },
          xaxis: `x${axIdx}`,
          yaxis: `y${axIdx}`,
          showlegend: false,
          hovertemplate: '<b>%{x}</b><br>' + aggLabel + ': %{y:.3f}<extra></extra>',
        } as Plotly.Data);
      });

      // Dynamic faceted layout: extra `xaxisN`/`yaxisN` keys are not modelled by
      // Plotly's typings, so build it as a scalar-keyed record and merge the
      // palette chrome under it. Annotation/axis font colours inherit from the
      // themed `font.color`.
      const facetLayout: Record<string, unknown> = {
        font: { size: 10 },
        height: plotHeight,
        showlegend: false,
        margin: { l: 50, r: 20, t: 30, b: 50 },
        grid: { rows, columns: cols, pattern: 'independent' as const, xgap: 0.08, ygap: 0.12 },
        annotations: facetValues.map((fv, idx) => ({
          text: fv,
          xref: `x${idx === 0 ? '' : idx + 1} domain`,
          yref: `y${idx === 0 ? '' : idx + 1} domain`,
          x: 0.5,
          y: 1.12,
          showarrow: false,
          font: { size: 11 },
        })),
      };

      const yPad = globalMax * 0.1 || 1;
      facetValues.forEach((_, idx) => {
        const axIdx = idx === 0 ? '' : String(idx + 1);
        const isBottomRow = idx >= facetValues.length - cols;
        const isLeftCol = idx % cols === 0;
        facetLayout[`yaxis${axIdx}`] = {
          gridcolor: gridColor,
          range: [0, globalMax + yPad],
          title: isLeftCol ? { text: aggLabel, font: { size: 10 } } : undefined,
        };
        facetLayout[`xaxis${axIdx}`] = {
          gridcolor: gridColor,
          title: isBottomRow ? { text: categoryColumn, font: { size: 10 } } : undefined,
        };
      });

      const layout = deepMergeLayout(themedLayout, facetLayout as Partial<Plotly.Layout>);

      return (
        <Plot
          key={themeKey}
          data={traces}
          layout={layout}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%', minHeight: plotHeight }}
        />
      );
    }
  }

  // Non-faceted (original)
  const groups = new Map<string, number[]>();
  for (const row of data) {
    const key = String(row[categoryColumn] ?? '(empty)');
    const val = Number(row[valueColumn]);
    if (!groups.has(key)) groups.set(key, []);
    if (!isNaN(val)) groups.get(key)!.push(val);
  }

  const aggregated: { label: string; value: number }[] = [];
  for (const [label, values] of groups) {
    aggregated.push({ label, value: aggregateValues(values, aggregation) });
  }

  // Sort descending by value
  aggregated.sort((a, b) => b.value - a.value);

  const labels = aggregated.map((d) => d.label);
  const values = aggregated.map((d) => d.value);
  const barColors = labels.map((_, i) => barColorway[i % barColorway.length]);

  const trace: Plotly.Data = {
    x: labels,
    y: values,
    type: 'bar',
    marker: { color: barColors, opacity: 0.85 },
    text: values.map((v) => v.toFixed(2)),
    textposition: 'outside',
    hovertemplate: '<b>%{x}</b><br>' + aggLabel + ': %{y:.3f}<extra></extra>',
  };

  return (
    <Plot
      key={themeKey}
      data={[trace]}
      layout={deepMergeLayout(themedLayout, {
        font: { size: 11 },
        xaxis: {
          title: { text: categoryColumn, font: { size: 12 } },
          tickangle: labels.length > 10 ? -45 : 0,
        },
        yaxis: { title: { text: aggLabel, font: { size: 12 } } },
        margin: { l: 60, r: 20, t: 10, b: labels.length > 10 ? 80 : 50 },
        height,
        showlegend: false,
      })}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
