/**
 * PairPlotChart - Scatter plot matrix (SPLOM) for multiple numeric columns.
 * Uses a Plotly splom trace, lower half only; the diagonal cells (a column
 * against itself) can be turned off.
 */

import { SafePlot } from './SafePlot';
import { getPlotlySeriesColors, getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { cellNumber } from '../../utils/cellValues';

export interface PairPlotChartProps {
  data: Record<string, unknown>[];
  columns: string[];
  height?: number;
  /** Draw the diagonal cells (each column against itself). Default true. */
  diagonal?: boolean;
}

export function PairPlotChart({
  data,
  columns,
  height = 500,
  diagonal = true,
}: PairPlotChartProps) {
  // Subscribe to the palette so SPLOM axes + point colour recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const tokens = getPlotlyThemeTokens();
  const points = getPlotlySeriesColors()[0];
  const grid = tokens.grid;
  const axisLine = tokens.axisLine;

  if (!data.length || columns.length < 2) {
    return <div className="text-center text-[var(--text-muted)] py-8">Need at least 2 columns</div>;
  }

  const cols = columns.slice(0, 5);
  const dimensions = cols.map((col) => ({
    label: col,
    // A missing cell is null (left out), never 0.
    values: data.map((r) => cellNumber(r[col])).map((v) => (isNaN(v) ? null : v)),
  }));

  const trace: Plotly.Data = {
    type: 'splom',
    dimensions,
    marker: { color: points, size: 3, opacity: 0.5 },
    showupperhalf: false,
    diagonal: { visible: diagonal },
  } as Plotly.Data;

  // SPLOM uses xaxis/xaxis2.. + yaxis/yaxis2..; SafePlot only themes the base
  // xaxis/yaxis, so stamp the palette grid/line tokens onto every sub-axis here.
  const layoutAxes: Record<string, unknown> = {};
  for (let i = 1; i <= cols.length; i++) {
    const xKey = i === 1 ? 'xaxis' : `xaxis${i}`;
    const yKey = i === 1 ? 'yaxis' : `yaxis${i}`;
    layoutAxes[xKey] = { gridcolor: grid, showline: true, linecolor: axisLine, zeroline: false };
    layoutAxes[yKey] = { gridcolor: grid, showline: true, linecolor: axisLine, zeroline: false };
  }

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        font: { size: 10 },
        margin: { l: 60, r: 20, t: 20, b: 60 },
        height,
        showlegend: false,
        ...layoutAxes,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
