/**
 * JointPlotChart - Scatter plot with marginal histograms.
 * Main scatter in the center with a top histogram for X and right histogram for Y.
 */

import { SafePlot } from './SafePlot';
import { getPlotlySeriesColors, getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface JointPlotChartProps {
  data: Record<string, unknown>[];
  xColumn: string;
  yColumn: string;
  height?: number;
  colorColumn?: string | null;
  colorValues?: string[];
  colorPalette?: string[];
}

export function JointPlotChart({
  data,
  xColumn,
  yColumn,
  height = 450,
  colorColumn,
  colorValues,
  colorPalette,
}: JointPlotChartProps) {
  // Subscribe to the palette so category/point/hist colours recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = getPlotlySeriesColors();
  const grid = getPlotlyThemeTokens().grid;
  // Default the color-by category palette to the active series colourway; an
  // explicit colorPalette prop still wins.
  const categoryPalette = colorPalette ?? series;
  const points = series[0];
  const hist = series[2];

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Build color-aware scatter traces when a color column is provided
  const useColorBy = !!(colorColumn && colorValues && colorValues.length > 1);
  const categories = useColorBy ? colorValues! : ['all'];

  let scatterTraces: Plotly.Data[];
  if (useColorBy) {
    scatterTraces = categories.map((cat, idx) => {
      const catData = data.filter((r) => String(r[colorColumn!] ?? '') === cat);
      const xv = catData.map((r) => Number(r[xColumn])).filter((n) => !isNaN(n));
      const yv = catData.map((r) => Number(r[yColumn])).filter((n) => !isNaN(n));
      const len = Math.min(xv.length, yv.length);
      return {
        x: xv.slice(0, len),
        y: yv.slice(0, len),
        type: 'scatter' as const,
        mode: 'markers' as const,
        marker: { color: categoryPalette[idx % categoryPalette.length], size: 4, opacity: 0.6 },
        name: cat,
        xaxis: 'x',
        yaxis: 'y',
        hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<br>${colorColumn}: ${cat}<extra></extra>`,
      } as Plotly.Data;
    });
  } else {
    const xVals = data.map((r) => Number(r[xColumn])).filter((n) => !isNaN(n));
    const yVals = data.map((r) => Number(r[yColumn])).filter((n) => !isNaN(n));
    const len = Math.min(xVals.length, yVals.length);
    const x = xVals.slice(0, len);
    const y = yVals.slice(0, len);
    scatterTraces = [{
      x, y,
      type: 'scatter',
      mode: 'markers',
      marker: { color: points, size: 4, opacity: 0.6 },
      xaxis: 'x',
      yaxis: 'y',
      hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<extra></extra>`,
    } as Plotly.Data];
  }

  const allX = data.map((r) => Number(r[xColumn])).filter((n) => !isNaN(n));
  const allY = data.map((r) => Number(r[yColumn])).filter((n) => !isNaN(n));
  const len = Math.min(allX.length, allY.length);
  const x = allX.slice(0, len);
  const y = allY.slice(0, len);

  const topHist: Plotly.Data = {
    x,
    type: 'histogram',
    marker: { color: hist, opacity: 0.7 },
    xaxis: 'x',
    yaxis: 'y2',
    showlegend: false,
    hoverinfo: 'skip',
  };

  const rightHist: Plotly.Data = {
    y,
    type: 'histogram',
    marker: { color: hist, opacity: 0.7 },
    xaxis: 'x2',
    yaxis: 'y',
    showlegend: false,
    hoverinfo: 'skip',
  };

  return (
    <SafePlot
      key={palette}
      data={[...scatterTraces, topHist, rightHist]}
      layout={{
        font: { size: 11 },
        showlegend: useColorBy,
        legend: useColorBy ? { font: { size: 10 }, bgcolor: 'rgba(0,0,0,0)', x: 0.85, xanchor: 'left', y: 0.75 } : undefined,
        margin: { l: 60, r: 20, t: 10, b: 50 },
        height,
        xaxis: {
          title: xColumn,
          domain: [0, 0.82],
        },
        yaxis: {
          title: yColumn,
          domain: [0, 0.82],
        },
        // Marginal-histogram axes are not themed by SafePlot (only base x/y are),
        // so stamp the palette grid token here.
        xaxis2: {
          domain: [0.85, 1],
          gridcolor: grid,
          showticklabels: false,
        },
        yaxis2: {
          domain: [0.85, 1],
          gridcolor: grid,
          showticklabels: false,
        },
        bargap: 0.05,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
