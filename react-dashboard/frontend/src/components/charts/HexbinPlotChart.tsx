/**
 * HexbinPlotChart - 2D histogram (hexbin-style) plot using Plotly histogram2d.
 * Visualizes density of bivariate data as a heatmap grid.
 */

import { SafePlot } from './SafePlot';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface HexbinPlotChartProps {
  data: Record<string, unknown>[];
  xColumn: string;
  yColumn: string;
  height?: number;
}

export function HexbinPlotChart({
  data,
  xColumn,
  yColumn,
  height = 350,
}: HexbinPlotChartProps) {
  // Re-key the plot on palette switch; chrome comes from SafePlot's themed merge.
  // The YlGnBu density scale is a sequential count encoding, kept across palettes.
  const palette = useOrbitalTheme((s) => s.theme);

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const pairs = data
    .map((r) => [Number(r[xColumn]), Number(r[yColumn])] as [number, number])
    .filter(([x, y]) => !isNaN(x) && !isNaN(y));

  const x = pairs.map((p) => p[0]);
  const y = pairs.map((p) => p[1]);

  const trace: Plotly.Data = {
    x, y,
    type: 'histogram2d',
    colorscale: 'YlGnBu',
    showscale: true,
    hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<br>Count: %{z}<extra></extra>`,
  } as Plotly.Data;

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        font: { size: 11 },
        xaxis: { title: xColumn },
        yaxis: { title: yColumn },
        margin: { l: 60, r: 20, t: 10, b: 50 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
