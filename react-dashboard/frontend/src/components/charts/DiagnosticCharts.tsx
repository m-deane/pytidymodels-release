/**
 * Diagnostic Charts for Model Analysis
 * Includes Q-Q Plot, Residuals vs Fitted, Histogram, Scale-Location
 */

import { SafePlot as Plot } from './SafePlot';
import type { OutputRow } from '../../types/modelResults';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from './plotlyTheme';
import { readSemanticToken } from './semanticTokens';

interface DiagnosticChartsProps {
  data: OutputRow[];
  /** Retained for API compatibility; colours now come from the palette bridge. */
  theme?: 'dark' | 'light';
}

// Generate theoretical quantiles for Q-Q plot
function theoreticalQuantiles(n: number): number[] {
  const quantiles: number[] = [];
  for (let i = 1; i <= n; i++) {
    const p = (i - 0.5) / n;
    // Approximate inverse normal (Beasley-Springer-Moro algorithm simplified)
    const a = p - 0.5;
    const t = Math.sqrt(-2 * Math.log(Math.min(p, 1 - p)));
    const q = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) /
      (1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    quantiles.push(a < 0 ? -q : q);
  }
  return quantiles;
}

export function ResidualDiagnosticPlots({ data }: DiagnosticChartsProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Points follow the palette colourway; reference lines are semantic guides and
  // use the error token so they read on every palette (light included).
  const colors = {
    points: getPlotlyThemeTokens().colorway[0],
    line: readSemanticToken('error'),
  };

  const residuals = data.map(d => d.residuals);
  const fitted = data.map(d => d.fitted);
  const sortedResiduals = [...residuals].sort((a, b) => a - b);
  const theoreticalQ = theoreticalQuantiles(sortedResiduals.length);

  // Calculate standardized residuals
  const mean = residuals.reduce((a, b) => a + b, 0) / residuals.length;
  const std = Math.sqrt(residuals.reduce((s, r) => s + Math.pow(r - mean, 2), 0) / residuals.length);
  const standardizedResiduals = residuals.map(r => (r - mean) / std);

  // 1. Residuals vs Fitted
  const residVsFitted: Plotly.Data = {
    x: fitted,
    y: residuals,
    type: 'scatter',
    mode: 'markers',
    marker: { color: colors.points, size: 4, opacity: 0.6 },
    name: 'Residuals',
    hovertemplate: 'Fitted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>',
  };

  // 2. Q-Q Plot
  const qqPlot: Plotly.Data = {
    x: theoreticalQ,
    y: sortedResiduals,
    type: 'scatter',
    mode: 'markers',
    marker: { color: colors.points, size: 4, opacity: 0.6 },
    name: 'Q-Q',
    hovertemplate: 'Theoretical: %{x:.2f}<br>Sample: %{y:.2f}<extra></extra>',
  };

  const qqLine: Plotly.Data = {
    x: [Math.min(...theoreticalQ), Math.max(...theoreticalQ)],
    y: [Math.min(...sortedResiduals), Math.max(...sortedResiduals)],
    type: 'scatter',
    mode: 'lines',
    line: { color: colors.line, dash: 'dash' },
    showlegend: false,
  };

  // 3. Scale-Location
  const sqrtAbsStdResid = standardizedResiduals.map(r => Math.sqrt(Math.abs(r)));
  const scaleLocation: Plotly.Data = {
    x: fitted,
    y: sqrtAbsStdResid,
    type: 'scatter',
    mode: 'markers',
    marker: { color: colors.points, size: 4, opacity: 0.6 },
    name: 'Scale-Location',
    hovertemplate: 'Fitted: %{x:.2f}<br>√|Std Resid|: %{y:.2f}<extra></extra>',
  };

  // 4. Histogram
  const histogram = {
    x: residuals,
    type: 'histogram',
    nbinsx: 30,
    marker: { color: colors.points, opacity: 0.7 },
    name: 'Distribution',
  } as Plotly.Data;

  const subplotLayout = (title: string, xTitle: string, yTitle: string): Partial<Plotly.Layout> =>
    deepMergeLayout(themedLayout, {
      title: { text: title, font: { size: 12 } },
      font: { size: 10 },
      xaxis: { title: xTitle },
      yaxis: { title: yTitle },
      margin: { l: 50, r: 20, t: 40, b: 40 },
      height: 250,
      showlegend: false,
    });

  return (
    <div className="grid grid-cols-2 gap-4">
      <div>
        <Plot
          key={themeKey}
          data={[residVsFitted, {
            x: [Math.min(...fitted), Math.max(...fitted)],
            y: [0, 0],
            type: 'scatter',
            mode: 'lines',
            line: { color: colors.line, dash: 'dash' },
            showlegend: false,
          }]}
          layout={subplotLayout('Residuals vs Fitted', 'Fitted Values', 'Residuals')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
      <div>
        <Plot
          key={themeKey}
          data={[qqPlot, qqLine]}
          layout={subplotLayout('Normal Q-Q', 'Theoretical Quantiles', 'Sample Quantiles')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
      <div>
        <Plot
          key={themeKey}
          data={[scaleLocation]}
          layout={subplotLayout('Scale-Location', 'Fitted Values', '√|Standardized Residuals|')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
      <div>
        <Plot
          key={themeKey}
          data={[histogram]}
          layout={subplotLayout('Residual Distribution', 'Residuals', 'Count')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
    </div>
  );
}

/**
 * ACF/PACF Chart Component
 */
interface ACFChartProps {
  data: { lag: number; acf: number; pacf: number; ci: number }[];
  /** Retained for API compatibility; colours now come from the palette bridge. */
  theme?: 'dark' | 'light';
}

export function ACFPACFChart({ data }: ACFChartProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Bars use the palette colourway; the confidence-interval guides are semantic.
  const colors = {
    bar: getPlotlyThemeTokens().colorway[0],
    ci: readSemanticToken('error'),
  };

  const ci = data[0]?.ci || 0.1;

  // ACF bars
  const acfBars: Plotly.Data = {
    x: data.map(d => d.lag),
    y: data.map(d => d.acf),
    type: 'bar',
    marker: { color: colors.bar },
    name: 'ACF',
  };

  // PACF bars
  const pacfBars: Plotly.Data = {
    x: data.map(d => d.lag),
    y: data.map(d => d.pacf),
    type: 'bar',
    marker: { color: colors.bar },
    name: 'PACF',
  };

  // Confidence interval lines
  const ciUpper: Plotly.Data = {
    x: [0, Math.max(...data.map(d => d.lag))],
    y: [ci, ci],
    type: 'scatter',
    mode: 'lines',
    line: { color: colors.ci, dash: 'dash', width: 1 },
    showlegend: false,
  };

  const ciLower: Plotly.Data = {
    x: [0, Math.max(...data.map(d => d.lag))],
    y: [-ci, -ci],
    type: 'scatter',
    mode: 'lines',
    line: { color: colors.ci, dash: 'dash', width: 1 },
    showlegend: false,
  };

  const layoutBase = (title: string): Partial<Plotly.Layout> =>
    deepMergeLayout(themedLayout, {
      title: { text: title, font: { size: 12 } },
      font: { size: 10 },
      xaxis: { title: 'Lag' },
      yaxis: { title: 'Correlation', range: [-1, 1] },
      margin: { l: 50, r: 20, t: 40, b: 40 },
      height: 250,
      showlegend: false,
    });

  return (
    <div className="grid grid-cols-2 gap-4">
      <div>
        <Plot
          key={themeKey}
          data={[acfBars, ciUpper, ciLower]}
          layout={layoutBase('Autocorrelation Function (ACF)')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
      <div>
        <Plot
          key={themeKey}
          data={[pacfBars, ciUpper, ciLower]}
          layout={layoutBase('Partial Autocorrelation Function (PACF)')}
          config={{ displayModeBar: false, responsive: true }}
          style={{ width: '100%' }}
        />
      </div>
    </div>
  );
}

/**
 * Scatter Plot Component
 */
interface ScatterPlotProps {
  xData: number[];
  yData: number[];
  xLabel: string;
  yLabel: string;
  title?: string;
  /** Retained for API compatibility; colours now come from the palette bridge. */
  theme?: 'dark' | 'light';
  height?: number;
  colorBy?: number[];
  colorLabel?: string;
}

export function ScatterPlot({
  xData,
  yData,
  xLabel,
  yLabel,
  title = 'Scatter Plot',
  height = 400,
  colorBy,
  colorLabel,
}: ScatterPlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();
  const colors = {
    points: getPlotlyThemeTokens().colorway[0],
    line: readSemanticToken('error'),
  };

  const trace: Plotly.Data = {
    x: xData,
    y: yData,
    type: 'scatter',
    mode: 'markers',
    marker: colorBy ? {
      color: colorBy,
      colorscale: 'Viridis',
      showscale: true,
      colorbar: { title: { text: colorLabel ?? '' } },
      size: 6,
      opacity: 0.7,
    } : {
      color: colors.points,
      size: 6,
      opacity: 0.7,
    },
    hovertemplate: `${xLabel}: %{x:.2f}<br>${yLabel}: %{y:.2f}<extra></extra>`,
  };

  // Add regression line
  const n = xData.length;
  const sumX = xData.reduce((a, b) => a + b, 0);
  const sumY = yData.reduce((a, b) => a + b, 0);
  const sumXY = xData.reduce((s, x, i) => s + x * yData[i], 0);
  const sumX2 = xData.reduce((s, x) => s + x * x, 0);

  const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  const intercept = (sumY - slope * sumX) / n;

  const minX = Math.min(...xData);
  const maxX = Math.max(...xData);

  const regressionLine: Plotly.Data = {
    x: [minX, maxX],
    y: [slope * minX + intercept, slope * maxX + intercept],
    type: 'scatter',
    mode: 'lines',
    line: { color: colors.line, dash: 'dash', width: 2 },
    name: 'Regression Line',
  };

  return (
    <Plot
      key={themeKey}
      data={[trace, regressionLine]}
      layout={deepMergeLayout(themedLayout, {
        title: { text: title, font: { size: 14 } },
        xaxis: { title: xLabel },
        yaxis: { title: yLabel },
        margin: { l: 60, r: 20, t: 40, b: 60 },
        height,
        showlegend: false,
      })}
      config={{ displayModeBar: true, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
