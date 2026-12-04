/**
 * QuantileScatterChart - Scatter plot stratified by response-quantile group.
 *
 * Points are coloured by which quantile of the Y column they fall in,
 * making it easy to see if the x-y relationship changes at the tails.
 */

import { useMemo } from 'react';

import { SafePlot as Plot } from './SafePlot';
import { ChartFigure } from './ChartFigure';
import { seriesSummary } from './chartSummary';
import { usePlotlyThemeLayout, getPlotlyThemeTokens } from './plotlyTheme';

export interface QuantilePoint {
  x: number | null;
  y: number | null;
  quantile: string;
  quantile_index: number;
}

export interface QuantileStats {
  label: string;
  n: number;
  x_mean: number | null;
  y_mean: number | null;
}

export interface QuantileScatterData {
  points: QuantilePoint[];
  quantile_labels: string[];
  stats_per_quantile: QuantileStats[];
}

export interface QuantileScatterChartProps {
  data: QuantileScatterData;
  xLabel?: string;
  yLabel?: string;
  title?: string;
  height?: number;
}

export function QuantileScatterChart({
  data,
  xLabel = 'X',
  yLabel = 'Y',
  title = 'Quantile Scatter',
  height = 400,
}: QuantileScatterChartProps) {
  // Chrome (bg, font, grid, legend) comes from the central bridge via SafePlot.
  // The quantile-group swatch palette follows the active theme series colourway;
  // recompute on palette switch (themeKey) so marks + table swatches re-theme.
  const { themeKey } = usePlotlyThemeLayout();
  // themeKey is the intended trigger: the colourway is read off the live DOM, so
  // the palette key is what must re-run this memo on a palette switch.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const palette = useMemo(() => getPlotlyThemeTokens().colorway, [themeKey]);

  if (!data.points.length) {
    return (
      <div className="text-center text-[var(--text-muted)] py-8">
        No data available
      </div>
    );
  }

  const traces: Plotly.Data[] = data.quantile_labels.map((label, i) => {
    const pts = data.points.filter((p) => p.quantile === label);
    return {
      type: 'scatter' as const,
      mode: 'markers' as const,
      name: label,
      x: pts.map((p) => p.x),
      y: pts.map((p) => p.y),
      marker: {
        color: palette[i % palette.length],
        size: 6,
        opacity: 0.75,
      },
      hovertemplate: `${xLabel}: %{x:.3f}<br>${yLabel}: %{y:.3f}<br>${label}<extra></extra>`,
    };
  });

  return (
    <div>
      <ChartFigure
        label={title}
        summary={seriesSummary(
          data.quantile_labels,
          data.points.map((p) => p.y).filter((v): v is number => v != null),
          { unitLabel: yLabel }
        )}
      >
      <Plot
        data={traces}
        layout={{
          title: { text: title, font: { size: 14 } },
          font: { size: 11 },
          xaxis: { title: xLabel },
          yaxis: { title: yLabel },
          // legend.title is a valid Plotly property but missing from the local
          // Plotly typings; widen via `unknown` to bypass the excess-property
          // check without resorting to `any`. Font colour comes from the bridge.
          legend: {
            title: { text: `${yLabel} quantile` },
            font: { size: 10 },
            bgcolor: 'rgba(0,0,0,0)',
          } as unknown as Partial<Plotly.Legend>,
          margin: { t: 40, b: 60, l: 60, r: 20 },
          height,
        }}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height }}
      />
      </ChartFigure>

      {data.stats_per_quantile.length > 0 && (
        <table className="w-full text-xs mt-2 border-collapse">
          <thead>
            <tr className="border-b border-[var(--border-primary)]">
              <th className="text-left p-1 font-medium text-[var(--text-secondary)]">
                Quantile
              </th>
              <th className="text-right p-1 font-medium text-[var(--text-secondary)]">N</th>
              <th className="text-right p-1 font-medium text-[var(--text-secondary)]">
                Mean {xLabel}
              </th>
              <th className="text-right p-1 font-medium text-[var(--text-secondary)]">
                Mean {yLabel}
              </th>
            </tr>
          </thead>
          <tbody>
            {data.stats_per_quantile.map((s, i) => (
              <tr
                key={i}
                className="border-b border-[var(--border-secondary)] hover:bg-[var(--bg-tertiary)]"
              >
                <td className="p-1 flex items-center gap-1.5">
                  <span
                    className="inline-block w-2.5 h-2.5 rounded-full flex-shrink-0"
                    style={{ background: palette[i % palette.length] }}
                  />
                  {s.label}
                </td>
                <td className="text-right p-1 tabular-nums">{s.n}</td>
                <td className="text-right p-1 tabular-nums">
                  {s.x_mean != null ? s.x_mean.toFixed(3) : '—'}
                </td>
                <td className="text-right p-1 tabular-nums">
                  {s.y_mean != null ? s.y_mean.toFixed(3) : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export default QuantileScatterChart;
