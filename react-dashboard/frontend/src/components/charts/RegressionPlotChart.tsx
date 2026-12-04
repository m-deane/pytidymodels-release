/**
 * RegressionPlotChart - Scatter plot with OLS trendline, R-squared, and confidence band.
 * Computes simple linear regression client-side.
 */

import { useMemo } from 'react';
import { SafePlot as Plot } from './SafePlot';
import { usePlotlyThemeLayout, deepMergeLayout, getPlotlyThemeTokens } from './plotlyTheme';

export interface RegressionPlotChartProps {
  data: Record<string, unknown>[];
  xColumn: string;
  yColumn: string;
  height?: number;
  colorColumn?: string | null;
  colorValues?: string[];
  /** Per-group categorical palette. Defaults to the active theme series colourway. */
  colorPalette?: string[];
}

export function RegressionPlotChart({
  data,
  xColumn,
  yColumn,
  height = 350,
  colorColumn,
  colorValues,
  colorPalette,
}: RegressionPlotChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Data-mark colours from the active palette: series colourway for points/groups,
  // accent for the OLS fit line + its translucent confidence band. Recompute on
  // palette switch so marks re-theme.
  const { points, line, band, groupPalette } = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      points: t.colorway[0] ?? t.accent,
      line: t.accent,
      band: t.accent,
      groupPalette: t.colorway,
    };
    // themeKey is the intended trigger: tokens are read off the live DOM, so the
    // palette key is what must re-run this memo on a palette switch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);

  const palette = colorPalette ?? groupPalette;

  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const useColorBy = !!(colorColumn && colorValues && colorValues.length > 1);

  // When color grouping is active, render per-group regression lines
  if (useColorBy) {
    const allTraces: Plotly.Data[] = [];

    colorValues!.forEach((cat, idx) => {
      const catData = data.filter((r) => String(r[colorColumn!] ?? '') === cat);
      const catPairs = catData
        .map((r) => [Number(r[xColumn]), Number(r[yColumn])] as [number, number])
        .filter(([xv, yv]) => !isNaN(xv) && !isNaN(yv));
      if (catPairs.length < 3) return;

      const cx = catPairs.map((p) => p[0]);
      const cy = catPairs.map((p) => p[1]);
      const cn = cx.length;
      const cxMean = cx.reduce((a, b) => a + b, 0) / cn;
      const cyMean = cy.reduce((a, b) => a + b, 0) / cn;
      const cSsXX = cx.reduce((s, v) => s + (v - cxMean) ** 2, 0);
      const cSsXY = cx.reduce((s, v, i) => s + (v - cxMean) * (cy[i] - cyMean), 0);
      const cSlope = cSsXX > 0 ? cSsXY / cSsXX : 0;
      const cIntercept = cyMean - cSlope * cxMean;
      const cPredicted = cx.map((v) => cIntercept + cSlope * v);
      const cSsRes = cy.reduce((s, v, i) => s + (v - cPredicted[i]) ** 2, 0);
      const cSsTot = cy.reduce((s, v) => s + (v - cyMean) ** 2, 0);
      const cR2 = cSsTot > 0 ? 1 - cSsRes / cSsTot : 0;
      const cSe = Math.sqrt(cSsRes / Math.max(cn - 2, 1));
      const cSortedIdx = cx.map((_, i) => i).sort((a, b) => cx[a] - cx[b]);
      const cXSorted = cSortedIdx.map((i) => cx[i]);
      const cYLine = cXSorted.map((v) => cIntercept + cSlope * v);
      const cYUpper = cXSorted.map((v) => cIntercept + cSlope * v + 1.96 * cSe * Math.sqrt(1 + 1 / cn + (v - cxMean) ** 2 / cSsXX));
      const cYLower = cXSorted.map((v) => cIntercept + cSlope * v - 1.96 * cSe * Math.sqrt(1 + 1 / cn + (v - cxMean) ** 2 / cSsXX));
      const catColor = palette[idx % palette.length];

      allTraces.push({
        x: cx, y: cy,
        type: 'scatter', mode: 'markers',
        marker: { color: catColor, size: 5, opacity: 0.5 },
        name: cat,
        hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<br>${colorColumn}: ${cat}<extra></extra>`,
      } as Plotly.Data);
      allTraces.push({
        x: cXSorted, y: cYUpper,
        type: 'scatter', mode: 'lines', line: { width: 0 },
        showlegend: false, hoverinfo: 'skip',
      } as Plotly.Data);
      allTraces.push({
        x: cXSorted, y: cYLower,
        type: 'scatter', mode: 'lines', line: { width: 0 },
        fill: 'tonexty', fillcolor: catColor + '22',
        showlegend: false, hoverinfo: 'skip',
      } as Plotly.Data);
      allTraces.push({
        x: cXSorted, y: cYLine,
        type: 'scatter', mode: 'lines',
        line: { color: catColor, width: 2 },
        name: `${cat} (R²=${cR2.toFixed(2)})`,
        showlegend: false,
        hoverinfo: 'skip',
      } as Plotly.Data);
    });

    return (
      <Plot
        key={themeKey}
        data={allTraces}
        layout={deepMergeLayout(themedLayout, {
          font: { size: 11 },
          xaxis: { title: xColumn },
          yaxis: { title: yColumn },
          margin: { l: 60, r: 20, t: 10, b: 50 },
          height,
          showlegend: true,
          legend: { x: 0.02, y: 0.98 },
        })}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height }}
      />
    );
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

  const predicted = x.map((v) => intercept + slope * v);
  const ssRes = y.reduce((s, v, i) => s + (v - predicted[i]) ** 2, 0);
  const ssTot = y.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  const se = Math.sqrt(ssRes / (n - 2));

  // Sorted x for smooth line and band
  const sortedIdx = x.map((_, i) => i).sort((a, b) => x[a] - x[b]);
  const xSorted = sortedIdx.map((i) => x[i]);
  const yLine = xSorted.map((v) => intercept + slope * v);
  const yUpper = xSorted.map((v) => intercept + slope * v + 1.96 * se * Math.sqrt(1 + 1 / n + (v - xMean) ** 2 / ssXX));
  const yLower = xSorted.map((v) => intercept + slope * v - 1.96 * se * Math.sqrt(1 + 1 / n + (v - xMean) ** 2 / ssXX));

  const scatterTrace: Plotly.Data = {
    x, y,
    type: 'scatter',
    mode: 'markers',
    marker: { color: points, size: 5, opacity: 0.6 },
    name: 'Data',
    hovertemplate: `${xColumn}: %{x:.3f}<br>${yColumn}: %{y:.3f}<extra></extra>`,
  };

  const lineTrace: Plotly.Data = {
    x: xSorted, y: yLine,
    type: 'scatter',
    mode: 'lines',
    line: { color: line, width: 2 },
    name: `OLS (R²=${r2.toFixed(3)})`,
    hoverinfo: 'skip',
  };

  const upperBand: Plotly.Data = {
    x: xSorted, y: yUpper,
    type: 'scatter',
    mode: 'lines',
    line: { width: 0 },
    showlegend: false,
    hoverinfo: 'skip',
  };

  const lowerBand: Plotly.Data = {
    x: xSorted, y: yLower,
    type: 'scatter',
    mode: 'lines',
    line: { width: 0 },
    fill: 'tonexty',
    // Translucent accent fill (24/255 alpha) for the confidence band.
    fillcolor: `${band}22`,
    showlegend: false,
    hoverinfo: 'skip',
  };

  return (
    <Plot
      key={themeKey}
      data={[scatterTrace, upperBand, lowerBand, lineTrace]}
      layout={deepMergeLayout(themedLayout, {
        font: { size: 11 },
        xaxis: { title: xColumn },
        yaxis: { title: yColumn },
        margin: { l: 60, r: 20, t: 10, b: 50 },
        height,
        showlegend: true,
        legend: { x: 0.02, y: 0.98 },
      })}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
