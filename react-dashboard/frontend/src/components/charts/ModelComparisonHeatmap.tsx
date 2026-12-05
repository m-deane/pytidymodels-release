/**
 * ModelComparisonHeatmap - Plotly heatmap of models vs metrics.
 * Rows = models, columns = metrics, cells colored by normalized rank.
 * Green = better, red = worse (respects metric direction via isHigherBetter).
 * Text annotations show actual values.
 *
 * Palette chrome (paper/plot background, font, axis colours) is supplied by the
 * central bridge through SafePlot; only the diverging worst→best colourscale is
 * kept literal because it is semantically required (and chosen to read on every
 * palette, light included). The colourbar/annotation text colour is read from the
 * live palette tokens so it follows the active theme.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { isHigherBetter } from '../../utils/metricThresholds';
import { minMax } from '../../utils/cellValues';

export interface HeatmapModel {
  name: string;
  metrics: Record<string, number>;
}

export interface ModelComparisonHeatmapProps {
  models: HeatmapModel[];
  title?: string;
  height?: number;
}

export function ModelComparisonHeatmap({
  models,
  title = 'Model Comparison Heatmap',
  height = 400,
}: ModelComparisonHeatmapProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Text colour follows the active palette. `getPlotlyThemeTokens()` reads live CSS
  // tokens off the document root, so `palette` is the intended recompute trigger even
  // though the linter can't see the dependency statically.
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

  // Build normalized matrix: 0 = worst, 1 = best (respecting metric direction)
  const modelNames = models.map((m) => m.name);

  // Raw value matrix for annotations
  const rawMatrix: number[][] = models.map((model) =>
    metricNames.map((metric) => model.metrics[metric] ?? NaN)
  );

  // Normalized matrix for coloring
  const normalizedMatrix: number[][] = [];
  for (let i = 0; i < models.length; i++) {
    normalizedMatrix.push(new Array(metricNames.length).fill(0.5));
  }

  metricNames.forEach((metric, colIdx) => {
    const values = models
      .map((m) => m.metrics[metric])
      .filter((v): v is number => typeof v === 'number' && !isNaN(v));

    if (values.length <= 1) {
      // Single value or no values: neutral
      models.forEach((_, rowIdx) => {
        normalizedMatrix[rowIdx][colIdx] = 0.5;
      });
      return;
    }

    const { min, max } = minMax(values) ?? { min: 0, max: 0 };
    const range = max - min || 1;
    const higher = isHigherBetter(metric);

    models.forEach((model, rowIdx) => {
      const val = model.metrics[metric];
      if (val === undefined || isNaN(val)) {
        normalizedMatrix[rowIdx][colIdx] = 0.5;
      } else {
        let normalized = (val - min) / range;
        // If higher is NOT better (or null/neutral), invert so lower = better = 1
        if (higher !== true) {
          normalized = 1 - normalized;
        }
        normalizedMatrix[rowIdx][colIdx] = normalized;
      }
    });
  });

  // Text annotations: show raw values
  const textMatrix: string[][] = rawMatrix.map((row) =>
    row.map((val) => (isNaN(val) ? '-' : val.toFixed(3)))
  );

  // Hover text
  const hoverMatrix: string[][] = rawMatrix.map((row, i) =>
    row.map((val, j) =>
      `${modelNames[i]}<br>${metricNames[j]}: ${isNaN(val) ? 'N/A' : val.toFixed(4)}`
    )
  );

  const trace: Plotly.Data = {
    z: normalizedMatrix,
    x: metricNames.map((m) => m.toUpperCase()),
    y: modelNames,
    type: 'heatmap',
    // Diverging worst→best scale is semantically required; these hues read on
    // both light and dark surfaces so the scale stays legible on every palette.
    colorscale: [
      [0, '#ef4444'],    // red (worst)
      [0.25, '#fbbf24'], // amber
      [0.5, '#fef08a'],  // yellow (neutral)
      [0.75, '#6ee7b7'], // light green
      [1, '#10b981'],    // green (best)
    ],
    zmin: 0,
    zmax: 1,
    text: textMatrix as unknown as string[],
    texttemplate: '%{text}',
    textfont: { size: 11 },
    hovertext: hoverMatrix as unknown as string[],
    hovertemplate: '%{hovertext}<extra></extra>',
    showscale: true,
    colorbar: {
      title: { text: 'Rank', font: { size: 11, color: textColor } },
      tickvals: [0, 0.5, 1],
      ticktext: ['Worst', 'Mid', 'Best'],
      tickfont: { color: textColor, size: 10 },
      thickness: 12,
      len: 0.8,
    },
    xgap: 2,
    ygap: 2,
  };

  // Compute left margin from longest model name
  const maxNameLen = Math.max(...modelNames.map((n) => n.length));
  const leftMargin = Math.max(80, Math.min(200, maxNameLen * 6 + 20));

  return (
    <SafePlot
      data={[trace]}
      layout={{
        title: { text: title, font: { size: 14 } },
        xaxis: {
          tickangle: -45,
          tickfont: { size: 10 },
          automargin: true,
        },
        yaxis: {
          automargin: true,
          tickfont: { size: 10 },
        },
        margin: { l: leftMargin, r: 60, t: 40, b: 20 },
        height,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
