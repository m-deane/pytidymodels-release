/**
 * DensityPlotChart - Client-side KDE density plot with optional group-awareness.
 * Uses Gaussian kernel density estimation evaluated at 200 evenly-spaced points.
 *
 * Palette chrome (paper/plot background, font, axis grid/line colours) comes from
 * the central bridge through SafePlot. Per-group / single-series line + fill colours
 * are drawn from the active palette's `--series-*` colourway (read live, keyed on
 * the palette) so the densities follow the active theme.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface DensityPlotChartProps {
  data: Record<string, unknown>[];
  column: string;
  groupColumn?: string | null;
  groups?: string[];
  height?: number;
}

function gaussianKDE(values: number[], points: number[]): number[] {
  const n = values.length;
  const std = Math.sqrt(
    values.reduce((s, v) => s + (v - values.reduce((a, b) => a + b, 0) / n) ** 2, 0) / n
  );
  const bandwidth = 1.06 * (std || 1) * Math.pow(n, -0.2);

  return points.map((x) => {
    const sum = values.reduce((acc, v) => {
      const z = (x - v) / bandwidth;
      return acc + Math.exp(-0.5 * z * z);
    }, 0);
    return sum / (n * bandwidth * Math.sqrt(2 * Math.PI));
  });
}

export function DensityPlotChart({
  data,
  column,
  groupColumn,
  groups,
  height = 350,
}: DensityPlotChartProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Series colourway from the active palette. `getPlotlyThemeTokens()` reads live CSS
  // tokens off the document root, so `palette` is the intended recompute trigger even
  // though the linter can't see the dependency statically.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const seriesColors = useMemo(() => getPlotlyThemeTokens().colorway, [palette]);

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const traces: Plotly.Data[] = [];

  const buildTrace = (values: number[], name: string, color: string) => {
    if (values.length < 2) return;
    const sorted = [...values].sort((a, b) => a - b);
    const min = sorted[0];
    const max = sorted[sorted.length - 1];
    const range = max - min || 1;
    const evalPoints = Array.from({ length: 200 }, (_, i) => min - range * 0.1 + (range * 1.2 * i) / 199);
    const density = gaussianKDE(sorted, evalPoints);

    traces.push({
      x: evalPoints,
      y: density,
      type: 'scatter',
      mode: 'lines',
      fill: 'tozeroy',
      name,
      line: { color, width: 2 },
      fillcolor: color + '33',
      hovertemplate: `<b>${name}</b><br>Value: %{x:.3f}<br>Density: %{y:.4f}<extra></extra>`,
    });
  };

  if (groupColumn && groups && groups.length > 0) {
    groups.forEach((group, idx) => {
      const values = data
        .filter((r) => String(r[groupColumn]) === group)
        .map((r) => Number(r[column]))
        .filter((n) => !isNaN(n));
      buildTrace(values, group, seriesColors[idx % seriesColors.length]);
    });
  } else {
    const values = data.map((r) => Number(r[column])).filter((n) => !isNaN(n));
    buildTrace(values, column, seriesColors[0]);
  }

  return (
    <SafePlot
      data={traces}
      layout={{
        font: { size: 11 },
        xaxis: { title: column },
        yaxis: { title: 'Density' },
        margin: { l: 60, r: 20, t: 10, b: 40 },
        height,
        showlegend: groups ? groups.length > 1 : false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
