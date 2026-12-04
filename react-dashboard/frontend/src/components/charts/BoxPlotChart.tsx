/**
 * BoxPlotChart - Plotly box plot with optional group-awareness.
 * One box per group when groupColumn is provided; otherwise a single box.
 *
 * Top-level palette chrome (paper/plot background, font, base axis colours) comes
 * from the central bridge through SafePlot. Per-box marker colours use the active
 * palette's `--series-*` colourway. The faceted mode builds dynamic subplot axes
 * (`xaxis2`, `yaxis2`, …) that the bridge can't reach, so its gridlines and facet
 * labels read the grid/text tokens directly. All token reads are keyed on the
 * palette so they recompute on a theme switch.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { minMax } from '../../utils/cellValues';

export interface BoxPlotChartProps {
  data: Record<string, unknown>[];
  column: string;
  groupColumn?: string | null;
  groups?: string[];
  showAllPoints?: boolean;
  height?: number;
  facetColumn?: string | null;
}

export function BoxPlotChart({
  data,
  column,
  groupColumn,
  groups,
  showAllPoints = false,
  height = 350,
  facetColumn,
}: BoxPlotChartProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Live palette tokens: series colourway for the boxes, grid/text for the faceted
  // subplot axes the bridge can't merge into. `getPlotlyThemeTokens()` reads live CSS
  // tokens off the document root, so `palette` is the intended recompute trigger even
  // though the linter can't see the dependency statically.
  const { seriesColors, gridColor, textColor } = useMemo(() => {
    const tokens = getPlotlyThemeTokens();
    return { seriesColors: tokens.colorway, gridColor: tokens.grid, textColor: tokens.text };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [palette]);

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
          type: 'box',
          name: fv,
          boxpoints: showAllPoints ? 'all' : 'outliers',
          marker: { color: seriesColors[idx % seriesColors.length] },
          xaxis: `x${axIdx}`,
          yaxis: `y${axIdx}`,
          showlegend: false,
          hovertemplate: `<b>${fv}</b><br>%{y:.3f}<extra></extra>`,
        } as Plotly.Data);
      });

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const layout: any = {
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
          font: { size: 11, color: textColor },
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
        layout[`yaxis${axIdx}`] = { gridcolor: gridColor, range: [yMin - yPad, yMax + yPad] };
        layout[`xaxis${axIdx}`] = { gridcolor: gridColor };
      });

      return (
        <SafePlot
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
        type: 'box',
        name: group,
        boxpoints: showAllPoints ? 'all' : 'outliers',
        marker: { color: seriesColors[idx % seriesColors.length] },
        hovertemplate: `<b>${group}</b><br>%{y:.3f}<extra></extra>`,
      });
    });
  } else {
    const values = data.map((r) => Number(r[column])).filter((n) => !isNaN(n));
    traces.push({
      y: values,
      type: 'box',
      name: column,
      boxpoints: showAllPoints ? 'all' : 'outliers',
      marker: { color: seriesColors[0] },
      hovertemplate: `<b>${column}</b><br>%{y:.3f}<extra></extra>`,
    });
  }

  return (
    <SafePlot
      data={traces}
      layout={{
        font: { size: 11 },
        yaxis: { title: column },
        xaxis: {},
        margin: { l: 60, r: 20, t: 10, b: 40 },
        height,
        showlegend: groups ? groups.length > 1 : false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
