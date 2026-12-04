/**
 * ContourPlotChart - 2D contour density plot using Plotly histogram2dcontour.
 * Shows the density of point distributions between two numeric columns.
 */

import { SafePlot as Plot } from './SafePlot';
import { usePlotlyThemeLayout, deepMergeLayout } from './plotlyTheme';

export interface ContourPlotChartProps {
  data: Record<string, unknown>[];
  xColumn: string;
  yColumn: string;
  height?: number;
}

export function ContourPlotChart({
  data,
  xColumn,
  yColumn,
  height = 350,
}: ContourPlotChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const pairs = data
    .map((r) => [Number(r[xColumn]), Number(r[yColumn])] as [number, number])
    .filter(([x, y]) => !isNaN(x) && !isNaN(y));

  const x = pairs.map((p) => p[0]);
  const y = pairs.map((p) => p[1]);

  const contourTrace: Plotly.Data = {
    x, y,
    type: 'histogram2dcontour',
    // Viridis is a perceptually-uniform sequential DENSITY scale (semantic):
    // it encodes point density, not a palette series, so it is kept as-is and
    // reads on every theme (its dark end stays dark behind the white overlay).
    colorscale: 'Viridis',
    contours: { coloring: 'fill' },
    showscale: true,
    hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<extra></extra>`,
  } as Plotly.Data;

  const scatterTrace: Plotly.Data = {
    x, y,
    type: 'scatter',
    mode: 'markers',
    // White overlay dots sit on the dark end of the Viridis fill for contrast —
    // semantic to the density overlay, independent of the active palette.
    marker: { color: 'white', size: 2, opacity: 0.3 },
    hoverinfo: 'skip',
  };

  return (
    <Plot
      key={themeKey}
      data={[contourTrace, scatterTrace]}
      layout={deepMergeLayout(themedLayout, {
        font: { size: 11 },
        xaxis: { title: xColumn },
        yaxis: { title: yColumn },
        margin: { l: 60, r: 20, t: 10, b: 50 },
        height,
        showlegend: false,
      })}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
