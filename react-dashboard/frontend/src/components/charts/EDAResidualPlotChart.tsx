/**
 * EDAResidualPlotChart - Residuals vs fitted values from client-side OLS.
 * Scatter of residuals with a zero reference line and a simple moving average smoother.
 */

import { SafePlot } from './SafePlot';
import { getPlotlySeriesColors, getPlotlyThemeTokens } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { ChartFigure } from './ChartFigure';
import { distributionSummary } from './chartSummary';

export interface EDAResidualPlotChartProps {
  data: Record<string, unknown>[];
  xColumn: string;
  yColumn: string;
  height?: number;
}

export function EDAResidualPlotChart({
  data,
  xColumn,
  yColumn,
  height = 350,
}: EDAResidualPlotChartProps) {
  // Subscribe to the palette so data-mark colours recompute on switch; chrome
  // (bg/font/grid/legend) is supplied by SafePlot's themed layout merge.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = getPlotlySeriesColors();
  const tokens = getPlotlyThemeTokens();
  const points = series[0];
  const zero = tokens.accent; // zero reference line — palette accent, not a sign colour
  const smoother = series[1];

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const pairs = data
    .map((r) => [Number(r[xColumn]), Number(r[yColumn])] as [number, number])
    .filter(([x, y]) => !isNaN(x) && !isNaN(y));

  if (pairs.length < 3) {
    return <div className="text-center text-[var(--text-muted)] py-8">Need at least 3 data points</div>;
  }

  const x = pairs.map((p) => p[0]);
  const y = pairs.map((p) => p[1]);
  const n = x.length;
  const xMean = x.reduce((a, b) => a + b, 0) / n;
  const yMean = y.reduce((a, b) => a + b, 0) / n;
  const ssXX = x.reduce((s, v) => s + (v - xMean) ** 2, 0);
  const ssXY = x.reduce((s, v, i) => s + (v - xMean) * (y[i] - yMean), 0);
  const slope = ssXX > 0 ? ssXY / ssXX : 0;
  const intercept = yMean - slope * xMean;

  const fitted = x.map((v) => intercept + slope * v);
  const residuals = y.map((v, i) => v - fitted[i]);

  // Sort by fitted for smoother
  const sortedIdx = fitted.map((_, i) => i).sort((a, b) => fitted[a] - fitted[b]);
  const fittedSorted = sortedIdx.map((i) => fitted[i]);
  const residSorted = sortedIdx.map((i) => residuals[i]);

  // Simple moving average smoother
  const windowSize = Math.max(3, Math.floor(n / 10));
  const smoothed = residSorted.map((_, i) => {
    const start = Math.max(0, i - Math.floor(windowSize / 2));
    const end = Math.min(n, start + windowSize);
    const slice = residSorted.slice(start, end);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });

  const scatterTrace: Plotly.Data = {
    x: fitted, y: residuals,
    type: 'scatter',
    mode: 'markers',
    marker: { color: points, size: 5, opacity: 0.6 },
    name: 'Residuals',
    hovertemplate: 'Fitted: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>',
  };

  const zeroLine: Plotly.Data = {
    x: [Math.min(...fitted), Math.max(...fitted)],
    y: [0, 0],
    type: 'scatter',
    mode: 'lines',
    line: { color: zero, width: 1.5, dash: 'dash' },
    name: 'Zero',
    hoverinfo: 'skip',
  };

  const smootherTrace: Plotly.Data = {
    x: fittedSorted, y: smoothed,
    type: 'scatter',
    mode: 'lines',
    line: { color: smoother, width: 2 },
    name: 'Smoother',
    hoverinfo: 'skip',
  };

  return (
    <ChartFigure
      label="Residuals vs fitted"
      summary={distributionSummary('Residuals', residuals)}
    >
      <SafePlot
        key={palette}
        data={[scatterTrace, zeroLine, smootherTrace]}
        layout={{
          font: { size: 11 },
          title: { text: 'Residuals vs Fitted', font: { size: 14 } },
          xaxis: { title: { text: 'Fitted Values' } },
          yaxis: { title: { text: 'Residuals' } },
          margin: { l: 60, r: 20, t: 40, b: 50 },
          height,
          showlegend: true,
          legend: { x: 0.02, y: 0.98 },
        }}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height }}
      />
    </ChartFigure>
  );
}
