/**
 * PredictionIntervalBands - Helper for adding prediction interval bands to time series charts.
 * Standalone chart: prediction line plus toggleable interval bands.
 */

import { useMemo, useState } from 'react';
import { SafePlot as Plot } from './SafePlot';
import { deepMergeLayout, getPlotlyThemeTokens, usePlotlyThemeLayout } from './plotlyTheme';
import { createIntervalTraces } from './intervalTraces';
import { MODEBAR_TITLE_MARGIN_TOP, plotConfig, titleBelowModebar } from './plotTheme';

export interface PredictionIntervalBandsProps {
  dates: string[];
  pred: number[];
  predLower: number[];
  predUpper: number[];
  color?: string;
  title?: string;
  height?: number;
}

/**
 * Standalone component: prediction line + toggleable interval bands.
 */
export function PredictionIntervalBands({
  dates,
  pred,
  predLower,
  predUpper,
  color,
  title = 'Prediction with Intervals',
  height = 400,
}: PredictionIntervalBandsProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  const [showBands, setShowBands] = useState(true);

  // Resolve the line/band colour from the active palette when the caller did not
  // pass an explicit colour, so the chart re-derives it on a palette switch.
  const lineColor = useMemo(
    () => color ?? getPlotlyThemeTokens().colorway[0],
    [color, themeKey],
  );

  if (!dates.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No data available
      </div>
    );
  }

  const traces: Plotly.Data[] = [];

  // Add interval bands first (so they render behind the prediction line)
  if (showBands) {
    traces.push(...createIntervalTraces(dates, predLower, predUpper, lineColor));
  }

  // Prediction line
  traces.push({
    x: dates,
    y: pred,
    type: 'scatter',
    mode: 'lines',
    name: 'Prediction',
    line: { color: lineColor, width: 2 },
    hovertemplate: '<b>Prediction</b><br>%{x}<br>%{y:.2f}<extra></extra>',
  });

  // Chrome (bg / font / axis colours) comes from the palette bridge; only
  // chart-specific keys (titles, ranges, legend layout) are set here and win
  // via the deep-merge.
  const layout = deepMergeLayout(themedLayout, {
    title: titleBelowModebar(title, { size: 14 }),
    xaxis: { title: 'Date' },
    yaxis: { title: 'Value' },
    legend: { orientation: 'h', y: -0.15, x: 0.5, xanchor: 'center' },
    margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
    hovermode: 'x unified',
    height,
  });

  return (
    <div>
      <div className="flex justify-end mb-1">
        <label className="form-switch-hit flex items-center gap-1.5 text-xs text-[var(--text-muted)] cursor-pointer">
          <input
            type="checkbox"
            checked={showBands}
            onChange={(e) => setShowBands(e.target.checked)}
            className="rounded border-slate-500"
          />
          Show intervals
        </label>
      </div>
      <Plot
        key={themeKey}
        data={traces}
        layout={layout}
        config={plotConfig()}
        style={{ width: '100%', height }}
      />
    </div>
  );
}
