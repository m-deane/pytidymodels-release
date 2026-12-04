/**
 * CorrelationPairsChart - Grid of scatter subplots for the top N most correlated column pairs.
 * Computes Pearson correlations client-side and displays the strongest relationships.
 */

import { useMemo } from 'react';
import { SafePlot as Plot } from './SafePlot';
import { usePlotlyThemeLayout, deepMergeLayout, getPlotlyThemeTokens } from './plotlyTheme';

export interface CorrelationPairsChartProps {
  data: Record<string, unknown>[];
  columns: string[];
  maxPairs?: number;
  height?: number;
}

function pearsonR(x: number[], y: number[]): number {
  const n = x.length;
  if (n < 3) return 0;
  const xMean = x.reduce((a, b) => a + b, 0) / n;
  const yMean = y.reduce((a, b) => a + b, 0) / n;
  let num = 0, denomX = 0, denomY = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - xMean;
    const dy = y[i] - yMean;
    num += dx * dy;
    denomX += dx * dx;
    denomY += dy * dy;
  }
  const denom = Math.sqrt(denomX * denomY);
  return denom > 0 ? num / denom : 0;
}

export function CorrelationPairsChart({
  data,
  columns,
  maxPairs = 6,
  height = 500,
}: CorrelationPairsChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Per-pair marker colours follow the active palette's series colourway, and the
  // shared grid/tick tokens are reused for the per-subplot axes (the bridge only
  // themes the base xaxis/yaxis, so xaxis2+/yaxis2+ are themed here). Recompute on
  // palette switch (themeKey changes) so the dots and grid re-theme.
  const { colorway: pairColors, grid, axisLine, textMuted } = useMemo(
    () => getPlotlyThemeTokens(),
    // themeKey is the intended trigger: tokens are read off the live DOM, so the
    // palette key is what must re-run this memo on a palette switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [themeKey],
  );

  if (!data.length || columns.length < 2) {
    return <div className="text-center text-[var(--text-muted)] py-8">Need at least 2 columns</div>;
  }

  // Extract numeric columns
  const colVals: Record<string, number[]> = {};
  for (const col of columns) {
    colVals[col] = data.map((r) => Number(r[col])).map((v) => (isNaN(v) ? NaN : v));
  }

  // Compute all pairwise correlations
  const pairs: { col1: string; col2: string; r: number }[] = [];
  for (let i = 0; i < columns.length; i++) {
    for (let j = i + 1; j < columns.length; j++) {
      const validIdx = colVals[columns[i]]
        .map((v, k) => (!isNaN(v) && !isNaN(colVals[columns[j]][k]) ? k : -1))
        .filter((k) => k >= 0);
      const xv = validIdx.map((k) => colVals[columns[i]][k]);
      const yv = validIdx.map((k) => colVals[columns[j]][k]);
      pairs.push({ col1: columns[i], col2: columns[j], r: pearsonR(xv, yv) });
    }
  }

  // Sort by absolute correlation, take top N
  pairs.sort((a, b) => Math.abs(b.r) - Math.abs(a.r));
  const topPairs = pairs.slice(0, maxPairs);

  if (topPairs.length === 0) {
    return <div className="text-center text-[var(--text-muted)] py-8">No valid pairs</div>;
  }

  const nCols = Math.min(3, topPairs.length);
  const nRows = Math.ceil(topPairs.length / nCols);

  const traces: Plotly.Data[] = [];
  const layoutAxes: Record<string, unknown> = {};

  topPairs.forEach((pair, idx) => {
    const row = Math.floor(idx / nCols);
    const col = idx % nCols;
    const xAxisId = idx === 0 ? 'x' : `x${idx + 1}`;
    const yAxisId = idx === 0 ? 'y' : `y${idx + 1}`;

    const validIdx = colVals[pair.col1]
      .map((v, k) => (!isNaN(v) && !isNaN(colVals[pair.col2][k]) ? k : -1))
      .filter((k) => k >= 0);

    traces.push({
      x: validIdx.map((k) => colVals[pair.col1][k]),
      y: validIdx.map((k) => colVals[pair.col2][k]),
      type: 'scatter',
      mode: 'markers',
      marker: { color: pairColors[idx % pairColors.length], size: 3, opacity: 0.5 },
      xaxis: xAxisId,
      yaxis: yAxisId,
      name: `r=${pair.r.toFixed(2)}`,
      showlegend: false,
      hovertemplate: `${pair.col1}: %{x:.3f}<br>${pair.col2}: %{y:.3f}<extra>r=${pair.r.toFixed(3)}</extra>`,
    });

    const xDomain = [col / nCols + 0.05, (col + 1) / nCols - 0.02];
    const yDomain = [1 - (row + 1) / nRows + 0.08, 1 - row / nRows - 0.02];

    const xKey = idx === 0 ? 'xaxis' : `xaxis${idx + 1}`;
    const yKey = idx === 0 ? 'yaxis' : `yaxis${idx + 1}`;
    layoutAxes[xKey] = {
      title: { text: `${pair.col1}`, font: { size: 9, color: textMuted } },
      domain: xDomain,
      gridcolor: grid,
      linecolor: axisLine,
      tickfont: { size: 8, color: textMuted },
    };
    layoutAxes[yKey] = {
      title: { text: `${pair.col2} (r=${pair.r.toFixed(2)})`, font: { size: 9, color: textMuted } },
      domain: yDomain,
      gridcolor: grid,
      linecolor: axisLine,
      tickfont: { size: 8, color: textMuted },
    };
  });

  return (
    <Plot
      key={themeKey}
      data={traces}
      layout={deepMergeLayout(themedLayout, {
        font: { size: 10 },
        margin: { l: 50, r: 10, t: 10, b: 50 },
        height,
        showlegend: false,
        ...layoutAxes,
      })}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
