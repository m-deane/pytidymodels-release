/**
 * StripPlotChart - Strip (jittered dot) plot for visualizing distributions by category.
 * Uses invisible box traces with all points shown and jitter applied.
 *
 * Chrome (paper/plot bg, font, gridlines) comes from the central palette bridge
 * via SafePlot; the per-category marker colours come from the live `--series-*`
 * tokens (read through the bridge tokens, keyed on the active palette) so the
 * dots track whatever Orbital palette is active.
 */

import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface StripPlotChartProps {
  data: Record<string, unknown>[];
  column: string;
  categoryColumn: string;
  height?: number;
}

export function StripPlotChart({
  data,
  column,
  categoryColumn,
  height = 350,
}: StripPlotChartProps) {
  // Subscribe to the active palette and re-read the live `--series-*` tokens
  // keyed on it, so the marker colourway tracks `data-orbital-theme` switches.
  const palette = useOrbitalTheme((s) => s.theme);
  const groupColors = useMemo(() => {
    const { colorway } = getPlotlyThemeTokens();
    return { palette, colorway };
  }, [palette]).colorway;

  const categories = useMemo(
    () => [...new Set(data.map((r) => String(r[categoryColumn] ?? '(empty)')))],
    [data, categoryColumn],
  );

  const traces = useMemo<Plotly.Data[]>(
    () =>
      categories.map((cat, idx) => {
        const values = data
          .filter((r) => String(r[categoryColumn] ?? '(empty)') === cat)
          .map((r) => Number(r[column]))
          .filter((n) => !isNaN(n));

        return {
          y: values,
          type: 'box',
          name: cat,
          boxpoints: 'all',
          pointpos: 0,
          jitter: 0.4,
          marker: { color: groupColors[idx % groupColors.length], size: 4, opacity: 0.6 },
          fillcolor: 'rgba(0,0,0,0)',
          line: { color: 'rgba(0,0,0,0)' },
          hoveron: 'points',
          hovertemplate: `<b>${cat}</b><br>${column}: %{y:.3f}<extra></extra>`,
        };
      }),
    [categories, data, categoryColumn, column, groupColors],
  );

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  return (
    <SafePlot
      data={traces}
      layout={{
        font: { size: 11 },
        xaxis: { title: categoryColumn },
        yaxis: { title: column },
        margin: { l: 60, r: 20, t: 10, b: 40 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
