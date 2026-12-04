/**
 * ForecastComponentsChart - Multi-panel decomposition for model-native components.
 * Stacked subplots sharing x-axis: trend, seasonal, residual, etc.
 *
 * Chrome (paper/plot bg, font, gridlines, axis colours) comes from the central
 * palette bridge: the themed layout is spread UNDER this chart's per-panel axis
 * layout (so the multi-axis domains win, the palette chrome fills the rest).
 * Component line colours come from the live `--series-*` tokens, keyed on the
 * active palette so they recompute on a switch.
 */

import { useMemo } from 'react';
import { SafePlot as Plot } from './SafePlot';
import { getPlotlyThemeLayout, getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface ForecastComponentsChartProps {
  dates: string[];
  components: Record<string, number[]>;
  title?: string;
  height?: number;
}

export function ForecastComponentsChart({
  dates,
  components,
  title = 'Forecast Components',
  height,
}: ForecastComponentsChartProps) {
  // Subscribe to the active palette and re-read the live tokens keyed on it so
  // chrome + series colours track `data-orbital-theme` switches.
  const palette = useOrbitalTheme((s) => s.theme);
  const themedLayout = useMemo(
    () => ({ palette, layout: getPlotlyThemeLayout() }),
    [palette],
  ).layout;
  const componentColors = useMemo(
    () => ({ palette, colorway: getPlotlyThemeTokens().colorway }),
    [palette],
  ).colorway;

  const componentNames = Object.keys(components);

  if (!dates.length || componentNames.length === 0) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No component data available
      </div>
    );
  }

  const numPanels = componentNames.length;
  const panelHeight = 150;
  const totalHeight = height ?? numPanels * panelHeight + 80;

  // Build traces with yaxis assignments
  const traces: Plotly.Data[] = componentNames.map((name, idx) => ({
    x: dates,
    y: components[name],
    type: 'scatter' as const,
    mode: 'lines' as const,
    name: name.charAt(0).toUpperCase() + name.slice(1),
    line: { color: componentColors[idx % componentColors.length], width: 1.5 },
    yaxis: idx === 0 ? 'y' : (`y${idx + 1}` as string),
    hovertemplate: `<b>${name}</b><br>%{x}<br>%{y:.2f}<extra></extra>`,
  }));

  // Build layout with stacked subplots sharing x-axis
  const gapFraction = 0.04;
  const totalGap = gapFraction * (numPanels - 1);
  const plotArea = 1 - totalGap;
  const panelFraction = plotArea / numPanels;

  // Themed chrome (bg/font/colorway/axis colours) spread UNDER the per-panel
  // layout; the multi-axis domains + titles below always win. Typed as a string
  // map so the dynamic `yaxis{N}` keys can be assigned without `any`.
  const layout: Record<string, unknown> = {
    ...themedLayout,
    title: { text: title, font: { size: 14 } },
    font: { ...themedLayout.font, size: 10 },
    showlegend: true,
    legend: { ...themedLayout.legend, orientation: 'h', y: -0.05, x: 0.5, xanchor: 'center' },
    margin: { l: 60, r: 20, t: 40, b: 60 },
    height: totalHeight,
  };

  // Create y-axes from top to bottom
  componentNames.forEach((name, idx) => {
    const domainTop = 1 - idx * (panelFraction + gapFraction);
    const domainBottom = domainTop - panelFraction;

    const axisKey = idx === 0 ? 'yaxis' : `yaxis${idx + 1}`;
    layout[axisKey] = {
      ...themedLayout.yaxis,
      title: { text: name.charAt(0).toUpperCase() + name.slice(1), font: { size: 10 } },
      domain: [Math.max(0, domainBottom), domainTop],
      anchor: idx === numPanels - 1 ? 'x' : 'free',
    };
  });

  // Shared x-axis at the bottom
  layout.xaxis = {
    ...themedLayout.xaxis,
    title: 'Date',
    anchor: `y${numPanels}`,
  };

  return (
    <div className="ipad-landscape-bleed min-w-0">
      <Plot
        data={traces}
        layout={layout as Partial<Plotly.Layout>}
        config={{ displayModeBar: true, responsive: true }}
        style={{ width: '100%', height: totalHeight }}
      />
    </div>
  );
}
