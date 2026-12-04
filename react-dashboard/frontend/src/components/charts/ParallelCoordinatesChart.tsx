/**
 * ParallelCoordinatesChart - Multi-metric model comparison via parallel coordinates.
 * Each line = one model, each axis = one metric. Color by selected metric value.
 *
 * Paper/plot background and base font come from the central bridge through SafePlot.
 * `parcoords` carries its own label/tick/range/colourbar fonts (it has no x/y axis
 * for the bridge to merge into), so those text colours are read from the live
 * palette tokens. The good→bad colourscale is semantically required and kept literal.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface ParallelCoordinatesModel {
  name: string;
  metrics: Record<string, number>;
}

export interface ParallelCoordinatesChartProps {
  models: ParallelCoordinatesModel[];
  colorByMetric?: string;
  height?: number;
}

export function ParallelCoordinatesChart({
  models,
  colorByMetric,
  height = 400,
}: ParallelCoordinatesChartProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Text colour for the parcoords labels/ticks/colourbar follows the palette.
  // `getPlotlyThemeTokens()` reads live CSS tokens off the document root, so
  // `palette` is the intended recompute trigger even though the linter can't see
  // the dependency statically.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const textColor = useMemo(() => getPlotlyThemeTokens().text, [palette]);

  if (!models.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No model data available
      </div>
    );
  }

  // Collect all metric names
  const metricNames = Array.from(
    new Set(models.flatMap((m) => Object.keys(m.metrics)))
  );

  if (metricNames.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No metrics available
      </div>
    );
  }

  // Build dimensions for parcoords
  const dimensions = metricNames.map((metric) => {
    const values = models.map((m) => m.metrics[metric] ?? 0);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min;

    return {
      label: metric.toUpperCase(),
      values,
      range: [min - range * 0.05, max + range * 0.05] as [number, number],
    };
  });

  // Color by selected metric or first metric
  const colorMetric = colorByMetric && metricNames.includes(colorByMetric)
    ? colorByMetric
    : metricNames[0];
  const colorValues = models.map((m) => m.metrics[colorMetric] ?? 0);

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const trace: any = {
    type: 'parcoords',
    line: {
      color: colorValues,
      // Good→bad scale for the color-by metric; kept literal and chosen to read
      // on both light and dark surfaces.
      colorscale: [
        [0, '#10b981'],
        [0.5, '#f59e0b'],
        [1, '#ef4444'],
      ],
      showscale: true,
      colorbar: {
        title: { text: colorMetric.toUpperCase(), font: { color: textColor } },
        tickfont: { color: textColor },
        thickness: 15,
        len: 0.8,
      },
    },
    dimensions,
    labelfont: { color: textColor, size: 11 },
    tickfont: { color: textColor, size: 10 },
    rangefont: { color: textColor, size: 10 },
  };

  const layout: Partial<Plotly.Layout> = {
    title: {
      text: 'Model Comparison: Parallel Coordinates',
      font: { size: 14 },
    },
    margin: { l: 80, r: 80, t: 50, b: 30 },
    height,
  };

  return (
    <SafePlot
      data={[trace]}
      layout={layout}
      config={{ displayModeBar: true, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
