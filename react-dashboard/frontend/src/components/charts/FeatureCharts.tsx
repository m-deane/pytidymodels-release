/**
 * Feature Importance and Correlation Charts
 * SHAP-like visualizations, PDP, and correlation heatmaps
 */

import { SafePlot } from './SafePlot';
import { shortenLabels } from '../../features/featureSelection/helpers';
import {
  getPlotlySeriesColors,
  getPlotlySemanticColors,
  getPlotlyThemeTokens,
} from './plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

/**
 * Apply an alpha to a token colour for translucent fills. Handles `#rgb`,
 * `#rrggbb`, and `rgb(...)`; anything else falls through to a Plotly-accepted
 * `rgba()` wrapper only when parseable, otherwise the opaque input is returned.
 */
function withAlpha(color: string, alpha: number): string {
  const c = color.trim();
  if (c.startsWith('#')) {
    let hex = c.slice(1);
    if (hex.length === 3) {
      hex = hex.split('').map((ch) => ch + ch).join('');
    }
    if (hex.length === 6) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
  }
  const rgbMatch = c.match(/^rgb\(([^)]+)\)$/i);
  if (rgbMatch) {
    return `rgba(${rgbMatch[1]}, ${alpha})`;
  }
  return c;
}

interface SHAPValue {
  variable: string;
  importance: number;
  direction: 'positive' | 'negative' | 'mixed';
}

interface SHAPChartProps {
  data: SHAPValue[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

/**
 * SHAP Summary Chart (Horizontal Bar Chart)
 */
export function SHAPSummaryChart({
  data,
  title = 'Feature Importance (SHAP)',
  height = 300,
}: SHAPChartProps) {
  // Subscribe to the palette so sign-coloured bars recompute on switch; chrome
  // comes from SafePlot's themed layout merge.
  const palette = useOrbitalTheme((s) => s.theme);
  const semantic = getPlotlySemanticColors();
  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  const sortedData = [...data].sort((a, b) => b.importance - a.importance);

  const trace: Plotly.Data = {
    y: sortedData.map(d => d.variable),
    x: sortedData.map(d => d.importance),
    type: 'bar',
    orientation: 'h',
    marker: {
      color: sortedData.map(d =>
        d.direction === 'positive' ? semantic.positive :
        d.direction === 'negative' ? semantic.negative :
        semantic.warning
      ),
    },
    text: sortedData.map(d => d.importance.toFixed(3)),
    textposition: 'outside',
    hovertemplate: '<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>',
  };

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        title: { text: title, font: { size: 14 } },
        font: { size: 11 },
        xaxis: { title: 'Mean |SHAP Value|' },
        yaxis: { automargin: true },
        margin: { l: 120, r: 60, t: 40, b: 40 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

/**
 * SHAP Beeswarm-like Plot (simplified as strip plot)
 */
export function SHAPBeeswarmChart({
  data,
  title = 'SHAP Values Distribution',
  height = 400,
}: SHAPChartProps) {
  // Subscribe to the palette so the feature-value colourscale recomputes on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = getPlotlySeriesColors();
  const semantic = getPlotlySemanticColors();
  // Low → high feature value: palette primary series → destructive (reads on light).
  const lowColor = series[0];
  const highColor = semantic.negative;

  const sortedData = [...data].sort((a, b) => b.importance - a.importance);

  // Generate synthetic points for beeswarm effect
  const traces: Plotly.Data[] = sortedData.map((d, idx) => {
    const nPoints = 50;
    const xValues: number[] = [];
    const yValues: number[] = [];
    const colorValues: number[] = [];

    for (let i = 0; i < nPoints; i++) {
      // Pre-existing synthetic beeswarm spread (demo distribution, unrelated to
      // palette theming). Math.random here is intentional jitter, not render
      // state, so the purity rule is disabled for these three lines only.
      /* eslint-disable react-hooks/purity */
      const shapValue = (Math.random() - 0.5) * d.importance * 2;
      xValues.push(shapValue);
      yValues.push(idx + (Math.random() - 0.5) * 0.3); // Jitter
      colorValues.push(Math.random()); // Feature value (normalized)
      /* eslint-enable react-hooks/purity */
    }

    return {
      x: xValues,
      y: yValues,
      type: 'scatter',
      mode: 'markers',
      marker: {
        color: colorValues,
        colorscale: [[0, lowColor], [1, highColor]],
        size: 5,
        opacity: 0.6,
      },
      name: d.variable,
      showlegend: false,
      hovertemplate: `<b>${d.variable}</b><br>SHAP: %{x:.3f}<extra></extra>`,
    };
  });

  return (
    <SafePlot
      key={palette}
      data={traces}
      layout={{
        title: { text: title, font: { size: 14 } },
        xaxis: { title: 'SHAP Value', zeroline: true },
        yaxis: {
          tickmode: 'array',
          tickvals: sortedData.map((_, i) => i),
          ticktext: sortedData.map(d => d.variable),
          automargin: true,
        },
        margin: { l: 120, r: 20, t: 40, b: 40 },
        height,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

interface CorrelationData {
  var1: string;
  var2: string;
  /** null = the pair has no correlation (a constant column); its cell stays blank. */
  correlation: number | null;
}

/** Compact heatmap: axis labels are cut to this many characters (full names stay in the hover). */
const COMPACT_LABEL_CHARS = 9;
/** Compact heatmap: cell values are drawn only up to this many variables per side. */
const COMPACT_MAX_LABELLED_CELLS = 6;

interface CorrelationHeatmapProps {
  data: CorrelationData[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

/**
 * Correlation Heatmap
 *
 * Diverging blue-white-red colorscale with -1 to +1 fixed range.
 * Displays values as text in cells, rotated labels, hover tooltips,
 * and dynamic font sizing based on matrix dimensions.
 */
export function CorrelationHeatmap({
  data,
  title = 'Correlation Matrix',
  height = 400,
  topN,
  showValues = true,
  compact = false,
  showXLabels = true,
}: CorrelationHeatmapProps & {
  /** Name the columns along the bottom. Turn off where the row names already do that job (a phone). */
  showXLabels?: boolean;
  topN?: number;
  /** Print r in each cell. Turn off where the cells are too small; hover keeps the value. */
  showValues?: boolean;
  /**
   * For a container too narrow for full column names (a phone): shortened
   * names on both axes, every column labelled, and the colour bar above the
   * grid, so the grid keeps most of the width. Cell values are drawn only
   * while the cells can hold them. Hover still gives the values and full names.
   */
  compact?: boolean;
}) {
  // Subscribe to the palette so colorbar chrome recomputes on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const tokens = getPlotlyThemeTokens();
  if (!data.length) {
    return <div className="text-center text-[var(--text-muted)] py-8">No data available</div>;
  }

  // Get unique variables
  let variables = [...new Set(data.map(d => d.var1))];

  // If topN is set, filter to top-N most correlated variables
  if (topN && topN > 0 && topN < variables.length) {
    // Calculate average absolute correlation per variable (excluding self)
    const avgCorr = new Map<string, number>();
    for (const v of variables) {
      const corrs = data
        .filter(d => d.var1 === v && d.var2 !== v)
        .map(d => Math.abs(d.correlation ?? 0));
      const avg = corrs.length > 0 ? corrs.reduce((a, b) => a + b, 0) / corrs.length : 0;
      avgCorr.set(v, avg);
    }
    variables = [...variables]
      .sort((a, b) => (avgCorr.get(b) || 0) - (avgCorr.get(a) || 0))
      .slice(0, topN);
  }

  const n = variables.length;

  // Create matrix
  const matrix: (number | null)[][] = [];
  variables.forEach((v1, i) => {
    matrix[i] = [];
    variables.forEach((v2, j) => {
      const found = data.find(d => d.var1 === v1 && d.var2 === v2);
      matrix[i][j] = found ? found.correlation : 0;
    });
  });

  // Build custom hover text with variable pair and exact value
  const hoverText: string[][] = matrix.map((row, i) =>
    row.map((val, j) =>
      `${variables[i]} vs ${variables[j]}<br>${val === null ? 'no correlation (constant or empty column)' : `r = ${val.toFixed(4)}`}`,
    )
  );

  // Dynamic font size: shrinks for larger matrices
  const cellFontSize = n <= 6 ? 13 : n <= 10 ? 11 : n <= 15 ? 9 : 8;
  const tickFontSize = compact ? (n <= 8 ? 10 : 8) : n <= 8 ? 11 : n <= 14 ? 10 : 9;
  // Compact axes name every column, cut in the middle so both ends survive.
  // Every column gets a tick: left to itself Plotly drops labels on a short axis.
  const compactTicks = {
    tickmode: 'array' as const,
    tickvals: variables,
    ticktext: compact ? shortenLabels(variables, COMPACT_LABEL_CHARS) : variables,
  };

  // Per-cell font color: white on strong (saturated) cells, dark on the light
  // diverging-scale centre. These read against the CELL FILL (not the page
  // surface), so they stay fixed across palettes.
  const cellFontColors: string[][] = matrix.map(row =>
    row.map(val => {
      const absVal = Math.abs(val ?? 0);
      return absVal > 0.45 ? '#ffffff' : '#1e293b';
    })
  );

  const trace: Plotly.Data = {
    z: matrix,
    x: variables,
    y: variables,
    type: 'heatmap',
    // Diverging blue–white–red scale encodes correlation SIGN + magnitude — a
    // fixed semantic convention. The white centre + blue/red endpoints read on
    // every palette (light included), so it stays literal by design.
    colorscale: [
      [0, '#3b82f6'],     // blue (-1)
      [0.25, '#93c5fd'],  // light blue (-0.5)
      [0.5, '#ffffff'],   // white (0)
      [0.75, '#fca5a5'],  // light red (+0.5)
      [1, '#ef4444'],     // red (+1)
    ],
    zmin: -1,
    zmax: 1,
    // A two-decimal value needs about 30px of cell; smaller cells keep it in the hover only.
    ...(showValues && !(compact && n > COMPACT_MAX_LABELLED_CELLS)
      ? {
          text: matrix.map(row => row.map(val => (val === null ? '' : val.toFixed(2)))) as unknown as string[],
          texttemplate: '%{text}',
          textfont: { size: cellFontSize, color: cellFontColors as unknown as string },
        }
      : {}),
    hovertext: hoverText as unknown as string[],
    hovertemplate: '%{hovertext}<extra></extra>',
    showscale: true,
    colorbar: compact
      ? ({
          orientation: 'h',
          title: { text: 'r', side: 'right', font: { size: 11, color: tokens.text } },
          tickfont: { color: tokens.textMuted, size: 9 },
          thickness: 8,
          len: 1,
          x: 0.5,
          xanchor: 'center',
          y: 1,
          yanchor: 'bottom',
          ypad: 6,
        } as unknown as Partial<Plotly.ColorBar>)
      : {
          title: { text: 'r', font: { size: 12, color: tokens.text } },
          tickfont: { color: tokens.textMuted, size: 10 },
          thickness: 12,
          len: 0.8,
        },
    xgap: 1,
    ygap: 1,
  };

  // Compute left margin based on longest variable name
  const maxLabelLen = Math.max(...variables.map(v => v.length));
  const leftMargin = Math.max(80, Math.min(160, maxLabelLen * 7 + 20));

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        title: { text: title, font: { size: 14 } },
        font: { size: tickFontSize },
        xaxis: {
          side: 'bottom',
          // Upright names in a compact grid: slanted ones run into each other.
          tickangle: compact ? -90 : -45,
          tickfont: { size: tickFontSize, color: tokens.text },
          automargin: true,
          ...compactTicks,
          showticklabels: showXLabels,
        },
        yaxis: {
          automargin: true,
          tickfont: { size: tickFontSize, color: tokens.text },
          ...compactTicks,
        },
        // Compact: automargin alone sizes the margins to the shortened names.
        margin: compact ? { l: 8, r: 8, t: 72, b: 8 } : { l: leftMargin, r: 60, t: 40, b: 20 },
        height,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

interface PDPData {
  x: number[];
  y: number[];
  variable: string;
}

interface PDPChartProps {
  data: PDPData;
  theme?: 'dark' | 'light';
  height?: number;
}

/**
 * Partial Dependence Plot
 */
export function PDPChart({
  data,
  height = 300,
}: PDPChartProps) {
  // Subscribe to the palette so the line/fill recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const line = getPlotlySeriesColors()[2]; // bluish-green primary series
  const fill = withAlpha(line, 0.2);

  const trace: Plotly.Data = {
    x: data.x,
    y: data.y,
    type: 'scatter',
    mode: 'lines',
    line: { color: line, width: 2 },
    fill: 'tozeroy',
    fillcolor: fill,
    name: data.variable,
    hovertemplate: `${data.variable}: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>`,
  };

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        title: { text: `Partial Dependence: ${data.variable}`, font: { size: 14 } },
        xaxis: { title: data.variable },
        yaxis: { title: 'Partial Dependence' },
        margin: { l: 60, r: 20, t: 40, b: 40 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

/**
 * Model Comparison Bar Chart
 */
interface MetricComparisonProps {
  models: { id: string; label: string }[];
  metrics: { [modelId: string]: { [metric: string]: number } };
  selectedMetric: string;
  theme?: 'dark' | 'light';
  height?: number;
}

export function MetricComparisonChart({
  models,
  metrics,
  selectedMetric,
  height = 300,
}: MetricComparisonProps) {
  // Subscribe to the palette so bar colours recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const bars = getPlotlySeriesColors();

  const traces: Plotly.Data[] = models.map((model, idx) => ({
    x: [model.label],
    y: [metrics[model.id]?.[selectedMetric] || 0],
    type: 'bar',
    name: model.label,
    marker: { color: bars[idx % bars.length] },
    text: [(metrics[model.id]?.[selectedMetric] || 0).toFixed(3)],
    textposition: 'outside',
  }));

  return (
    <SafePlot
      key={palette}
      data={traces}
      layout={{
        title: { text: `${selectedMetric.toUpperCase()} Comparison`, font: { size: 14 } },
        yaxis: { title: selectedMetric.toUpperCase() },
        margin: { l: 60, r: 20, t: 40, b: 60 },
        height,
        barmode: 'group',
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

/**
 * Metrics Radar Chart
 */
interface RadarChartProps {
  models: { id: string; label: string }[];
  metrics: { [modelId: string]: { [metric: string]: number } };
  metricNames: string[];
  theme?: 'dark' | 'light';
  height?: number;
}

export function MetricsRadarChart({
  models,
  metrics,
  metricNames,
  height = 400,
}: RadarChartProps) {
  // Subscribe to the palette so line/fill colours recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const lines = getPlotlySeriesColors();

  // Normalize metrics to 0-1 scale
  const normalizedMetrics: { [modelId: string]: number[] } = {};
  metricNames.forEach((metric, idx) => {
    const values = models.map(m => metrics[m.id]?.[metric] || 0);
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const range = maxVal - minVal || 1;

    models.forEach(m => {
      if (!normalizedMetrics[m.id]) normalizedMetrics[m.id] = [];
      // For metrics where lower is better (like rmse), invert
      const isLowerBetter = ['rmse', 'mae', 'smape', 'mape'].includes(metric.toLowerCase());
      const normalized = (metrics[m.id]?.[metric] || 0 - minVal) / range;
      normalizedMetrics[m.id][idx] = isLowerBetter ? 1 - normalized : normalized;
    });
  });

  const traces: Plotly.Data[] = models.map((model, idx) => ({
    type: 'scatterpolar',
    r: [...(normalizedMetrics[model.id] || []), normalizedMetrics[model.id]?.[0] || 0],
    theta: [...metricNames, metricNames[0]],
    fill: 'toself',
    fillcolor: withAlpha(lines[idx % lines.length], 0.125),
    line: { color: lines[idx % lines.length] },
    name: model.label,
  }));

  return (
    <SafePlot
      key={palette}
      data={traces}
      layout={{
        title: { text: 'Model Comparison Radar', font: { size: 14 } },
        polar: {
          bgcolor: 'transparent',
          radialaxis: { visible: true, range: [0, 1] },
          angularaxis: { direction: 'clockwise' },
        },
        margin: { l: 60, r: 60, t: 40, b: 40 },
        height,
        showlegend: true,
        legend: { x: 1.1, y: 0.5 },
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

/**
 * SHAP Waterfall Chart - explains a single prediction
 */
interface SHAPWaterfallValue {
  feature: string;
  contribution: number;
  featureValue?: string | number;
}

interface SHAPWaterfallProps {
  data: SHAPWaterfallValue[];
  baseValue: number;
  predictedValue: number;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

export function SHAPWaterfallChart({
  data,
  baseValue,
  predictedValue,
  title = 'SHAP Waterfall',
  height = 400,
}: SHAPWaterfallProps) {
  // Subscribe to the palette so sign-coloured bars recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const semantic = getPlotlySemanticColors();
  const positive = semantic.positive;
  const negative = semantic.negative;
  const connector = semantic.neutral;

  // Sort by absolute contribution (most important first)
  const sortedData = [...data].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  // Build waterfall data
  const features = ['Base Value', ...sortedData.map(d => d.feature), 'Prediction'];
  const measures = ['absolute', ...sortedData.map(() => 'relative'), 'total'];
  const values = [baseValue, ...sortedData.map(d => d.contribution), 0];
  const text = [
    baseValue.toFixed(2),
    ...sortedData.map(d => `${d.contribution > 0 ? '+' : ''}${d.contribution.toFixed(3)}`),
    predictedValue.toFixed(2),
  ];

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const trace: any = {
    type: 'waterfall',
    orientation: 'h',
    y: features,
    x: values,
    measure: measures,
    text: text,
    textposition: 'outside',
    connector: { line: { color: connector, width: 1, dash: 'dot' } },
    increasing: { marker: { color: positive } },
    decreasing: { marker: { color: negative } },
    totals: { marker: { color: connector } },
    hovertemplate: '<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>',
  };

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        title: { text: title, font: { size: 14 } },
        font: { size: 11 },
        xaxis: { title: 'SHAP Value' },
        yaxis: { automargin: true },
        margin: { l: 140, r: 80, t: 40, b: 40 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}

/**
 * SHAP Force Plot - shows feature contributions for a single prediction
 */
interface SHAPForceValue {
  feature: string;
  contribution: number;
  featureValue?: string | number;
}

interface SHAPForceProps {
  data: SHAPForceValue[];
  baseValue: number;
  predictedValue: number;
  theme?: 'dark' | 'light';
  height?: number;
}

export function SHAPForcePlot({
  data,
  baseValue,
  predictedValue,
  height = 120,
}: SHAPForceProps) {
  // Subscribe to the palette so the force arrows recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const tokens = getPlotlyThemeTokens();
  const semantic = getPlotlySemanticColors();
  const colors = {
    text: tokens.text,
    positive: semantic.negative, // red — pushes prediction higher (SHAP convention)
    negative: getPlotlySeriesColors()[0], // blue — pushes prediction lower
    baseText: tokens.textMuted,
  };

  // Separate positive and negative contributions
  const positiveFeatures = data.filter(d => d.contribution > 0).sort((a, b) => b.contribution - a.contribution);
  const negativeFeatures = data.filter(d => d.contribution < 0).sort((a, b) => a.contribution - b.contribution);

  // Calculate cumulative positions
  let posSum = 0;
  const positiveTraces = positiveFeatures.map(f => {
    const start = baseValue + posSum;
    posSum += f.contribution;
    return { feature: f, start, end: baseValue + posSum };
  });

  let negSum = 0;
  const negativeTraces = negativeFeatures.map(f => {
    const start = baseValue + negSum;
    negSum += f.contribution;
    return { feature: f, start, end: baseValue + negSum };
  });

  // Create arrow-like shapes for force plot
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const shapes: any[] = [];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const annotations: any[] = [];

  // Add positive contributions (red arrows pointing right)
  positiveTraces.forEach((t, i) => {
    const yPos = 0.5 + (i * 0.05);
    shapes.push({
      type: 'path',
      path: `M ${t.start} ${yPos - 0.15} L ${t.end - 0.01} ${yPos - 0.15} L ${t.end} ${yPos} L ${t.end - 0.01} ${yPos + 0.15} L ${t.start} ${yPos + 0.15} Z`,
      fillcolor: colors.positive,
      line: { width: 0 },
      opacity: 0.7,
    });
    if (t.feature.contribution > 0.01) {
      annotations.push({
        x: (t.start + t.end) / 2,
        y: yPos,
        text: t.feature.feature.slice(0, 10),
        showarrow: false,
        font: { color: '#fff', size: 9 },
      });
    }
  });

  // Add negative contributions (blue arrows pointing left)
  negativeTraces.forEach((t, i) => {
    const yPos = 0.5 - (i * 0.05) - 0.05;
    shapes.push({
      type: 'path',
      path: `M ${t.end} ${yPos - 0.15} L ${t.start + 0.01} ${yPos - 0.15} L ${t.start} ${yPos} L ${t.start + 0.01} ${yPos + 0.15} L ${t.end} ${yPos + 0.15} Z`,
      fillcolor: colors.negative,
      line: { width: 0 },
      opacity: 0.7,
    });
    if (Math.abs(t.feature.contribution) > 0.01) {
      annotations.push({
        x: (t.start + t.end) / 2,
        y: yPos,
        text: t.feature.feature.slice(0, 10),
        showarrow: false,
        font: { color: '#fff', size: 9 },
      });
    }
  });

  // Base value and prediction markers
  annotations.push({
    x: baseValue,
    y: 1.1,
    text: `E[f(X)] = ${baseValue.toFixed(2)}`,
    showarrow: false,
    font: { color: colors.baseText, size: 10 },
  });
  annotations.push({
    x: predictedValue,
    y: 1.1,
    text: `f(x) = ${predictedValue.toFixed(2)}`,
    showarrow: false,
    font: { color: colors.text, size: 11, weight: 700 },
  });

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-[var(--text-muted)] px-2">
        <span className="flex items-center gap-1">
          <span className="w-3 h-3 rounded" style={{ backgroundColor: colors.negative }}></span>
          Lower prediction
        </span>
        <span className="flex items-center gap-1">
          Higher prediction
          <span className="w-3 h-3 rounded" style={{ backgroundColor: colors.positive }}></span>
        </span>
      </div>
      <SafePlot
        key={palette}
        data={[{
          type: 'scatter',
          x: [baseValue, predictedValue],
          y: [0.5, 0.5],
          mode: 'markers',
          marker: { color: colors.text, size: 8 },
          showlegend: false,
        }]}
        layout={{
          xaxis: {
            showgrid: false,
            zeroline: false,
            range: [Math.min(baseValue, predictedValue) - 1, Math.max(baseValue, predictedValue) + 1],
          },
          yaxis: {
            showgrid: false,
            zeroline: false,
            showticklabels: false,
            range: [0, 1.2],
          },
          shapes,
          annotations,
          margin: { l: 20, r: 20, t: 30, b: 20 },
          height,
          showlegend: false,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any}
        config={{ displayModeBar: false, responsive: true }}
        style={{ width: '100%', height }}
      />
    </div>
  );
}

/**
 * Interactive SHAP Dependence Plot
 * Shows relationship between a feature and its SHAP values, colored by another feature
 */
interface SHAPDependenceData {
  featureValue: number;
  shapValue: number;
  colorValue?: number;
}

interface SHAPDependenceProps {
  data: SHAPDependenceData[];
  featureName: string;
  colorFeatureName?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

export function SHAPDependencePlot({
  data,
  featureName,
  colorFeatureName,
  height = 350,
}: SHAPDependenceProps) {
  // Subscribe to the palette so marker colours recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const series = getPlotlySeriesColors();
  const semantic = getPlotlySemanticColors();

  const hasColorFeature = data[0]?.colorValue !== undefined;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const markerConfig: any = hasColorFeature ? {
    color: data.map(d => d.colorValue || 0),
    // Low → high colour-feature value: palette primary → neutral → destructive.
    colorscale: [[0, series[0]], [0.5, semantic.neutral], [1, semantic.negative]],
    colorbar: { title: colorFeatureName, thickness: 15, len: 0.8 },
    size: 6,
    opacity: 0.7,
  } : {
    color: series[2],
    size: 6,
    opacity: 0.7,
  };

  const trace: Plotly.Data = {
    x: data.map(d => d.featureValue),
    y: data.map(d => d.shapValue),
    type: 'scatter',
    mode: 'markers',
    marker: markerConfig,
    hovertemplate: `${featureName}: %{x:.3f}<br>SHAP: %{y:.4f}<extra></extra>`,
  };

  return (
    <SafePlot
      key={palette}
      data={[trace]}
      layout={{
        title: { text: `SHAP Dependence: ${featureName}`, font: { size: 14 } },
        xaxis: { title: featureName },
        yaxis: { title: `SHAP value for ${featureName}`, zeroline: true },
        margin: { l: 60, r: hasColorFeature ? 100 : 20, t: 40, b: 50 },
        height,
        showlegend: false,
      }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: '100%', height }}
    />
  );
}
