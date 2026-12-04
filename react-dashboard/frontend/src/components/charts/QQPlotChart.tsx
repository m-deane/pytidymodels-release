/**
 * QQPlotChart - Normal Q-Q plot.
 * Computes theoretical normal quantiles client-side and plots sample vs theoretical
 * with a 45-degree reference line.
 */

import { SafePlot } from './SafePlot';
import { getPlotlySeriesColors, getPlotlySemanticColors } from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

export interface QQPlotChartProps {
  data: Record<string, unknown>[];
  column: string;
  height?: number;
}

/**
 * Rational approximation for the inverse normal CDF (probit function).
 * Abramowitz & Stegun formula 26.2.23 — accurate to ~4.5e-4.
 */
function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;

  // Coefficients for rational approximation
  const a1 = -3.969683028665376e1;
  const a2 =  2.209460984245205e2;
  const a3 = -2.759285104469687e2;
  const a4 =  1.383577518672690e2;
  const a5 = -3.066479806614716e1;
  const a6 =  2.506628277459239e0;

  const b1 = -5.447609879822406e1;
  const b2 =  1.615858368580409e2;
  const b3 = -1.556989798598866e2;
  const b4 =  6.680131188771972e1;
  const b5 = -1.328068155288572e1;

  const c1 = -7.784894002430293e-3;
  const c2 = -3.223964580411365e-1;
  const c3 = -2.400758277161838e0;
  const c4 = -2.549732539343734e0;
  const c5 =  4.374664141464968e0;
  const c6 =  2.938163982698783e0;

  const d1 =  7.784695709041462e-3;
  const d2 =  3.224671290700398e-1;
  const d3 =  2.445134137142996e0;
  const d4 =  3.754408661907416e0;

  const pLow = 0.02425;
  const pHigh = 1 - pLow;

  let q: number;
  let r: number;

  if (p < pLow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1);
  } else if (p <= pHigh) {
    q = p - 0.5;
    r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1);
  } else {
    q = Math.sqrt(-2 * Math.log(1 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1);
  }
}

export function QQPlotChart({
  data,
  column,
  height = 350,
}: QQPlotChartProps) {
  // Subscribe to the active palette so data-mark colours recompute on switch;
  // chrome (bg/font/grid) is supplied by SafePlot's themed layout merge.
  const palette = useOrbitalTheme((s) => s.theme);
  const points = getPlotlySeriesColors()[0];
  const line = getPlotlySemanticColors().negative;

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Extract and sort sample values
  const sampleValues = data
    .map((r) => Number(r[column]))
    .filter((n) => !isNaN(n))
    .sort((a, b) => a - b);

  const n = sampleValues.length;
  if (n === 0) {
    return <div className="text-center text-[var(--text-muted)] py-8">No numeric data</div>;
  }

  // Compute theoretical quantiles using plotting positions (i - 0.5) / n
  const theoreticalQuantiles = sampleValues.map((_, i) => normalQuantile((i + 0.5) / n));

  // 45-degree reference line (min to max of theoretical quantiles)
  const mean = sampleValues.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(sampleValues.reduce((a, v) => a + (v - mean) ** 2, 0) / n);
  const tMin = theoreticalQuantiles[0];
  const tMax = theoreticalQuantiles[n - 1];
  const lineX = [tMin, tMax];
  const lineY = [mean + std * tMin, mean + std * tMax];

  const scatterTrace: Plotly.Data = {
    x: theoreticalQuantiles,
    y: sampleValues,
    type: 'scatter',
    mode: 'markers',
    marker: { color: points, size: 5, opacity: 0.7 },
    name: 'Sample',
    hovertemplate: 'Theoretical: %{x:.3f}<br>Sample: %{y:.3f}<extra></extra>',
  };

  const lineTrace: Plotly.Data = {
    x: lineX,
    y: lineY,
    type: 'scatter',
    mode: 'lines',
    line: { color: line, width: 2, dash: 'dash' },
    name: 'Reference',
    hoverinfo: 'skip',
  };

  return (
    <SafePlot
      key={palette}
      data={[scatterTrace, lineTrace]}
      layout={{
        title: { text: `Q-Q Plot: ${column}`, font: { size: 14 } },
        font: { size: 11 },
        xaxis: { title: 'Theoretical Quantiles' },
        yaxis: { title: 'Sample Quantiles' },
        margin: { l: 60, r: 20, t: 40, b: 50 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
