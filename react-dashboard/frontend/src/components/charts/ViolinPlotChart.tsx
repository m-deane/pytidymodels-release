/**
 * ViolinPlotChart - Plotly violin plot with optional group-awareness.
 * One violin per group when groupColumn is provided; otherwise a single violin.
 */

import { SafePlot as Plot } from './SafePlot';
import { minMax } from '../../utils/cellValues';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';

export interface ViolinPlotChartProps {
  data: Record<string, unknown>[];
  column: string;
  groupColumn?: string | null;
  groups?: string[];
  showBox?: boolean;
  height?: number;
  facetColumn?: string | null;
}

export function ViolinPlotChart({
  data,
  column,
  groupColumn,
  groups,
  showBox = true,
  height = 350,
  facetColumn,
}: ViolinPlotChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  const groupColorway = getPlotlyThemeTokens().colorway;
  // Single-violin fill uses the palette's primary series colour.
  const defaultColor = groupColorway[0];

  // The bridge themes the primary axes; faceted subplots add `xaxisN`/`yaxisN`
  // we theme per-axis using the resolved grid colour.
  const themedXAxis = themedLayout.xaxis as Partial<Plotly.LayoutAxis> | undefined;
  const gridColor = themedXAxis?.gridcolor;

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Faceted mode: one subplot per facet value
  if (facetColumn) {
    const facetValues = [...new Set(data.map((r) => String(r[facetColumn] ?? '(empty)')))].sort();
    if (facetValues.length > 1 && facetValues.length <= 20) {
      const cols = Math.min(facetValues.length, 3);
      const rows = Math.ceil(facetValues.length / cols);
      const plotHeight = Math.max(height, rows * 280);

      const traces: Plotly.Data[] = [];
      facetValues.forEach((fv, idx) => {
        const facetRows = data.filter((r) => String(r[facetColumn] ?? '(empty)') === fv);
        const values = facetRows.map((r) => Number(r[column])).filter((n) => !isNaN(n));
        const axIdx = idx === 0 ? '' : String(idx + 1);
        traces.push({
          y: values,
          type: 'violin',
          name: fv,
          box: { visible: showBox },
          meanline: { visible: true },
          marker: { color: groupColorway[idx % groupColorway.length] },
          line: { color: groupColorway[idx % groupColorway.length] },
          xaxis: `x${axIdx}`,
          yaxis: `y${axIdx}`,
          showlegend: false,
          hovertemplate: `<b>${fv}</b><br>%{y:.3f}<extra></extra>`,
        } as Plotly.Data);
      });

      // Dynamic faceted layout: `xaxisN`/`yaxisN` keys are not in Plotly's
      // typings, so build a scalar-keyed record and merge palette chrome under it.
      const facetLayout: Record<string, unknown> = {
        font: { size: 10 },
        height: plotHeight,
        showlegend: false,
        margin: { l: 50, r: 20, t: 30, b: 40 },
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

      // Share y-axis range
      const allValues = data.map((r) => Number(r[column])).filter((n) => !isNaN(n));
      const yRange = minMax(allValues);
      const yMin = yRange ? yRange.min : 0;
      const yMax = yRange ? yRange.max : 0;
      const yPad = (yMax - yMin) * 0.05 || 1;
      facetValues.forEach((_, idx) => {
        const axIdx = idx === 0 ? '' : String(idx + 1);
        facetLayout[`yaxis${axIdx}`] = { gridcolor: gridColor, range: [yMin - yPad, yMax + yPad] };
        facetLayout[`xaxis${axIdx}`] = { gridcolor: gridColor };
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

  const traces: Plotly.Data[] = [];

  if (groupColumn && groups && groups.length > 0) {
    groups.forEach((group, idx) => {
      const groupRows = data.filter((r) => String(r[groupColumn]) === group);
      const values = groupRows.map((r) => Number(r[column])).filter((n) => !isNaN(n));
      traces.push({
        y: values,
        type: 'violin',
        name: group,
        box: { visible: showBox },
        meanline: { visible: true },
        marker: { color: groupColorway[idx % groupColorway.length] },
        line: { color: groupColorway[idx % groupColorway.length] },
        hovertemplate: `<b>${group}</b><br>%{y:.3f}<extra></extra>`,
      } as Plotly.Data);
    });
  } else {
    const values = data.map((r) => Number(r[column])).filter((n) => !isNaN(n));
    traces.push({
      y: values,
      type: 'violin',
      name: column,
      box: { visible: showBox },
      meanline: { visible: true },
      marker: { color: defaultColor },
      line: { color: defaultColor },
      hovertemplate: `<b>${column}</b><br>%{y:.3f}<extra></extra>`,
    } as Plotly.Data);
  }

  return (
    <Plot
      key={themeKey}
      data={traces}
      layout={deepMergeLayout(themedLayout, {
        font: { size: 11 },
        yaxis: { title: column },
        margin: { l: 60, r: 20, t: 10, b: 40 },
        height,
        showlegend: groups ? groups.length > 1 : false,
      })}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
