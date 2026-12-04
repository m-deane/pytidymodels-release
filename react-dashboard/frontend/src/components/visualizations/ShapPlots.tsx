/**
 * SHAP Visualization Components
 * Comprehensive suite of SHAP (SHapley Additive exPlanations) visualizations
 * for model interpretability
 */

import { SafePlot as Plot } from '../charts/SafePlot';
import { useMemo } from 'react';
import {
  deepMergeLayout,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from '../charts/plotlyTheme';
import { readSemanticToken } from '../charts/semanticTokens';

// ============================================================================
// Data Types
// ============================================================================

export interface ShapValue {
  feature: string;
  shapValue: number;
  featureValue?: number | string;
  baseValue?: number;
}

export interface ShapSummaryData {
  features: string[];
  shapValues: number[][]; // [feature_idx][sample_idx]
  featureValues: number[][]; // [feature_idx][sample_idx]
}

export interface ShapWaterfallData {
  features: string[];
  shapValues: number[];
  featureValues: (number | string)[];
  baseValue: number;
  prediction: number;
}

export interface ShapForceData {
  features: string[];
  shapValues: number[];
  featureValues: (number | string)[];
  baseValue: number;
  prediction: number;
}

export interface ShapDependenceData {
  feature: string;
  featureValues: number[];
  shapValues: number[];
  interactionFeature?: string;
  interactionValues?: number[];
}

// ============================================================================
// SHAP Summary Plot (Beeswarm)
// ============================================================================

export interface ShapSummaryPlotProps {
  data: ShapSummaryData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  maxFeatures?: number;
}

/**
 * SHAP Summary Plot - Beeswarm-style visualization
 * Shows distribution of SHAP values for each feature across all samples
 *
 * @example
 * ```tsx
 * <ShapSummaryPlot
 *   data={{
 *     features: ['temp', 'humidity', 'wind'],
 *     shapValues: [[0.5, -0.3, 0.2], [0.1, 0.4, -0.2], [-0.1, 0.2, 0.3]],
 *     featureValues: [[20, 25, 30], [60, 70, 80], [5, 10, 15]]
 *   }}
 * />
 * ```
 */
export function ShapSummaryPlot({
  data,
  title = 'SHAP Summary Plot',
  height = 400,
  maxFeatures = 20,
}: ShapSummaryPlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Feature-value colour scale is semantic diverging (low → high). Source the
  // endpoints from per-palette tokens so the encoding reads on every palette.
  const featureScale = useMemo(() => ({
    low: getPlotlyThemeTokens().colorway[0],
    mid: readSemanticToken('textMuted'),
    high: readSemanticToken('error'),
  }), [themeKey]);

  const traces = useMemo(() => {
    if (!data.features.length || !data.shapValues.length) return [];

    // Calculate mean absolute SHAP value for each feature
    const featureImportance = data.features.map((_, idx) => {
      const values = data.shapValues[idx] || [];
      return values.reduce((sum, v) => sum + Math.abs(v), 0) / values.length;
    });

    // Sort by importance and take top features
    const sortedIndices = featureImportance
      .map((imp, idx) => ({ imp, idx }))
      .sort((a, b) => b.imp - a.imp)
      .slice(0, maxFeatures)
      .map(item => item.idx);

    const plotTraces: Plotly.Data[] = sortedIndices.reverse().map((featureIdx) => {
      const feature = data.features[featureIdx];
      const shapVals = data.shapValues[featureIdx] || [];
      const featureVals = data.featureValues[featureIdx] || [];

      // Normalize feature values for coloring
      const minFeat = Math.min(...featureVals);
      const maxFeat = Math.max(...featureVals);
      const range = maxFeat - minFeat || 1;
      const normalizedFeatureVals = featureVals.map(v => (v - minFeat) / range);

      return {
        x: shapVals,
        y: Array(shapVals.length).fill(feature),
        type: 'scatter',
        mode: 'markers',
        name: feature,
        marker: {
          color: normalizedFeatureVals,
          colorscale: [[0, featureScale.low], [0.5, featureScale.mid], [1, featureScale.high]],
          size: 6,
          opacity: 0.6,
          line: { width: 0 },
        },
        showlegend: false,
        hovertemplate: `<b>${feature}</b><br>` +
          `SHAP: %{x:.4f}<br>` +
          `Value: ${featureVals.length > 0 ? '%{text}' : 'N/A'}<extra></extra>`,
        text: featureVals.map(v => typeof v === 'number' ? v.toFixed(3) : v),
      };
    });

    return plotTraces;
  }, [data, maxFeatures, featureScale]);

  if (!data.features.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No SHAP data available
      </div>
    );
  }

  return (
    <div className="w-full space-y-2">
      <Plot
        key={themeKey}
        data={traces}
        layout={deepMergeLayout(themedLayout, {
          title: {
            text: title,
            font: { size: 14, family: 'Inter, sans-serif' },
          },
          font: { size: 11, family: 'Inter, sans-serif' },
          xaxis: {
            title: 'SHAP Value (impact on model output)',
            zeroline: true,
          },
          yaxis: {
            automargin: true,
          },
          margin: { l: 150, r: 20, t: 50, b: 60 },
          height,
          showlegend: false,
          hovermode: 'closest',
        })}
        config={{
          displayModeBar: true,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />

      <div className="flex items-center justify-center gap-4 text-xs text-[var(--text-muted)]">
        <div className="flex items-center gap-1">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: featureScale.low }}></span>
          <span>Low feature value</span>
        </div>
        <div className="flex items-center gap-1">
          <span className="w-3 h-3 rounded-full" style={{ backgroundColor: featureScale.high }}></span>
          <span>High feature value</span>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// SHAP Waterfall Plot
// ============================================================================

export interface ShapWaterfallPlotProps {
  data: ShapWaterfallData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  maxFeatures?: number;
}

/**
 * SHAP Waterfall Plot
 * Shows how each feature contributes to push prediction from base value
 * to the final prediction for a single instance
 */
export function ShapWaterfallPlot({
  data,
  title = 'SHAP Waterfall Plot',
  height = 400,
  maxFeatures = 15,
}: ShapWaterfallPlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Waterfall contribution colours are semantic (increasing/decreasing/total)
  // sourced from per-palette tokens so the meaning reads on every palette.
  const colors = useMemo(() => ({
    grid: readSemanticToken('border'),
    positive: readSemanticToken('success'),
    negative: readSemanticToken('error'),
    base: readSemanticToken('textMuted'),
  }), [themeKey]);

  const trace = useMemo(() => {
    if (!data.features.length || !data.shapValues.length) return null;

    // Sort by absolute SHAP value and take top features
    const sortedIndices = data.shapValues
      .map((val, idx) => ({ val, idx }))
      .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
      .slice(0, maxFeatures)
      .map(item => item.idx);

    const features = ['Base Value', ...sortedIndices.map(i => data.features[i]), 'Prediction'];
    const values = [data.baseValue, ...sortedIndices.map(i => data.shapValues[i]), 0];
    const measures = ['absolute', ...sortedIndices.map(() => 'relative'), 'total'];

    const text = [
      data.baseValue.toFixed(3),
      ...sortedIndices.map(i =>
        `${data.shapValues[i] >= 0 ? '+' : ''}${data.shapValues[i].toFixed(3)}`
      ),
      data.prediction.toFixed(3),
    ];

    return {
      type: 'waterfall',
      orientation: 'h',
      y: features,
      x: values,
      measure: measures,
      text: text,
      textposition: 'outside',
      connector: {
        line: { color: colors.grid, width: 1, dash: 'dot' },
      },
      increasing: { marker: { color: colors.positive } },
      decreasing: { marker: { color: colors.negative } },
      totals: { marker: { color: colors.base } },
      hovertemplate: '<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>',
    } as Plotly.Data;
  }, [data, colors, maxFeatures]);

  if (!data.features.length || !trace) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No waterfall data available
      </div>
    );
  }

  return (
    <div className="w-full">
      <Plot
        key={themeKey}
        data={[trace]}
        layout={deepMergeLayout(themedLayout, {
          title: {
            text: title,
            font: { size: 14, family: 'Inter, sans-serif' },
          },
          font: { size: 11, family: 'Inter, sans-serif' },
          xaxis: {
            title: 'Model Output',
          },
          yaxis: {
            automargin: true,
          },
          margin: { l: 150, r: 80, t: 50, b: 60 },
          height,
          showlegend: false,
        })}
        config={{
          displayModeBar: true,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />
    </div>
  );
}

// ============================================================================
// SHAP Force Plot
// ============================================================================

export interface ShapForcePlotProps {
  data: ShapForceData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  maxFeatures?: number;
}

/**
 * SHAP Force Plot
 * Visualizes how features push prediction higher or lower from base value
 */
export function ShapForcePlot({
  data,
  title = 'SHAP Force Plot',
  height = 200,
  maxFeatures = 10,
}: ShapForcePlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Force-plot arrow colours are semantic: positive pushes the output higher
  // (error/red), negative pushes it lower (primary/blue series). Sourced from
  // per-palette tokens so the meaning reads on every palette.
  const colors = useMemo(() => ({
    text: readSemanticToken('text'),
    positive: readSemanticToken('error'),
    negative: getPlotlyThemeTokens().colorway[0],
    baseText: readSemanticToken('textMuted'),
  }), [themeKey]);

  const { shapes, annotations, xRange } = useMemo(() => {
    if (!data.features.length) return { shapes: [], annotations: [], xRange: [0, 1] };

    // Sort and filter features
    const sortedIndices = data.shapValues
      .map((val, idx) => ({ val, idx }))
      .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
      .slice(0, maxFeatures);

    const positive = sortedIndices.filter(item => item.val > 0)
      .sort((a, b) => b.val - a.val);
    const negative = sortedIndices.filter(item => item.val < 0)
      .sort((a, b) => a.val - b.val);

    // Plotly shape/annotation config objects carry plot-type-specific keys
    // (e.g. SVG `path` shapes, font `weight`) that the local Plotly typings
    // do not model, so they are typed as scalar-keyed records.
    const shapes: Record<string, unknown>[] = [];
    const annotations: Record<string, unknown>[] = [];

    // Build positive contributions
    let posSum = 0;
    positive.forEach((item, i) => {
      const start = data.baseValue + posSum;
      posSum += item.val;
      const end = data.baseValue + posSum;
      const yPos = 0.55 + (i * 0.06);

      if (Math.abs(item.val) > 0.001) {
        shapes.push({
          type: 'path',
          path: `M ${start} ${yPos - 0.12} L ${end - 0.01} ${yPos - 0.12} L ${end} ${yPos} L ${end - 0.01} ${yPos + 0.12} L ${start} ${yPos + 0.12} Z`,
          fillcolor: colors.positive,
          line: { width: 0 },
          opacity: 0.8,
        });

        if (end - start > 0.5) {
          annotations.push({
            x: (start + end) / 2,
            y: yPos,
            text: data.features[item.idx].slice(0, 8),
            showarrow: false,
            font: { color: '#ffffff', size: 9 },
          });
        }
      }
    });

    // Build negative contributions
    let negSum = 0;
    negative.forEach((item, i) => {
      const start = data.baseValue + negSum;
      negSum += item.val;
      const end = data.baseValue + negSum;
      const yPos = 0.45 - (i * 0.06);

      if (Math.abs(item.val) > 0.001) {
        shapes.push({
          type: 'path',
          path: `M ${end} ${yPos - 0.12} L ${start + 0.01} ${yPos - 0.12} L ${start} ${yPos} L ${start + 0.01} ${yPos + 0.12} L ${end} ${yPos + 0.12} Z`,
          fillcolor: colors.negative,
          line: { width: 0 },
          opacity: 0.8,
        });

        if (start - end > 0.5) {
          annotations.push({
            x: (start + end) / 2,
            y: yPos,
            text: data.features[item.idx].slice(0, 8),
            showarrow: false,
            font: { color: '#ffffff', size: 9 },
          });
        }
      }
    });

    // Base value annotation
    annotations.push({
      x: data.baseValue,
      y: 1.05,
      text: `Base = ${data.baseValue.toFixed(3)}`,
      showarrow: false,
      font: { color: colors.baseText, size: 10 },
    });

    // Prediction annotation
    annotations.push({
      x: data.prediction,
      y: 1.05,
      text: `f(x) = ${data.prediction.toFixed(3)}`,
      showarrow: false,
      font: { color: colors.text, size: 11, weight: 700 },
    });

    const xMin = Math.min(data.baseValue, data.prediction) - 1;
    const xMax = Math.max(data.baseValue, data.prediction) + 1;

    return { shapes, annotations, xRange: [xMin, xMax] };
  }, [data, colors, maxFeatures]);

  if (!data.features.length) {
    return (
      <div className="flex items-center justify-center h-40 text-[var(--text-muted)]">
        No force plot data available
      </div>
    );
  }

  return (
    <div className="w-full space-y-2">
      {title && (
        <div className="px-2 text-sm font-medium" style={{ color: colors.text }}>
          {title}
        </div>
      )}

      <div className="flex items-center justify-between text-xs text-[var(--text-muted)] px-2">
        <span className="flex items-center gap-1">
          <span className="w-3 h-3 rounded" style={{ backgroundColor: colors.negative }}></span>
          Lower output
        </span>
        <span className="flex items-center gap-1">
          Higher output
          <span className="w-3 h-3 rounded" style={{ backgroundColor: colors.positive }}></span>
        </span>
      </div>

      <Plot
        key={themeKey}
        data={[{
          type: 'scatter',
          x: [data.baseValue, data.prediction],
          y: [0.5, 0.5],
          mode: 'markers',
          marker: { color: colors.text, size: 8 },
          showlegend: false,
        }]}
        layout={deepMergeLayout(themedLayout, {
          xaxis: {
            showgrid: false,
            zeroline: false,
            range: xRange,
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
        } as unknown as Partial<Plotly.Layout>)}
        config={{
          displayModeBar: false,
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />
    </div>
  );
}

// ============================================================================
// SHAP Dependence Plot
// ============================================================================

export interface ShapDependencePlotProps {
  data: ShapDependenceData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

/**
 * SHAP Dependence Plot
 * Shows relationship between feature value and SHAP value,
 * optionally colored by interaction feature
 */
export function ShapDependencePlot({
  data,
  title,
  height = 400,
}: ShapDependencePlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Marker default uses the palette's primary series; the interaction colour
  // scale is semantic diverging, sourced from per-palette tokens.
  const colors = useMemo(() => ({
    default: getPlotlyThemeTokens().colorway[0],
    interactionLow: getPlotlyThemeTokens().colorway[0],
    interactionMid: readSemanticToken('textMuted'),
    interactionHigh: readSemanticToken('error'),
  }), [themeKey]);

  const trace = useMemo(() => {
    if (!data.featureValues.length || !data.shapValues.length) return null;

    const hasInteraction = data.interactionValues !== undefined && data.interactionValues.length > 0;

    const markerConfig: Partial<Plotly.PlotMarker> = hasInteraction ? {
      color: data.interactionValues,
      colorscale: [[0, colors.interactionLow], [0.5, colors.interactionMid], [1, colors.interactionHigh]],
      colorbar: {
        title: data.interactionFeature || 'Interaction',
        thickness: 15,
        len: 0.7,
      },
      size: 6,
      opacity: 0.7,
    } : {
      color: colors.default,
      size: 6,
      opacity: 0.6,
    };

    return {
      x: data.featureValues,
      y: data.shapValues,
      type: 'scatter' as const,
      mode: 'markers' as const,
      marker: markerConfig,
      hovertemplate: `<b>${data.feature}</b><br>` +
        `Value: %{x:.3f}<br>` +
        `SHAP: %{y:.4f}` +
        (hasInteraction ? `<br>${data.interactionFeature}: %{marker.color:.3f}` : '') +
        `<extra></extra>`,
    };
  }, [data, colors]);

  if (!data.featureValues.length || !trace) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No dependence data available
      </div>
    );
  }

  const displayTitle = title || `SHAP Dependence: ${data.feature}`;
  const hasInteraction = data.interactionValues !== undefined;

  return (
    <div className="w-full">
      <Plot
        key={themeKey}
        data={[trace]}
        layout={deepMergeLayout(themedLayout, {
          title: {
            text: displayTitle,
            font: { size: 14, family: 'Inter, sans-serif' },
          },
          font: { size: 11, family: 'Inter, sans-serif' },
          xaxis: {
            title: { text: data.feature },
          },
          yaxis: {
            title: { text: `SHAP value for ${data.feature}` },
            zeroline: true,
          },
          margin: { l: 60, r: hasInteraction ? 100 : 20, t: 50, b: 60 },
          height,
          showlegend: false,
          hovermode: 'closest',
        })}
        config={{
          displayModeBar: true,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />
    </div>
  );
}

// ============================================================================
// SHAP Bar Plot (Mean Absolute SHAP)
// ============================================================================

export interface ShapBarData {
  features: string[];
  meanAbsShap: number[];
}

export interface ShapBarPlotProps {
  data: ShapBarData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  maxFeatures?: number;
}

/**
 * SHAP Bar Plot
 * Shows mean absolute SHAP values (feature importance)
 */
export function ShapBarPlot({
  data,
  title = 'Feature Importance (|SHAP|)',
  height = 350,
  maxFeatures = 15,
}: ShapBarPlotProps) {
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Bars use the palette's primary series colour.
  const colors = useMemo(() => ({
    bars: getPlotlyThemeTokens().colorway[0],
  }), [themeKey]);

  const trace = useMemo(() => {
    if (!data.features.length || !data.meanAbsShap.length) return null;

    // Sort and take top features
    const sorted = data.features
      .map((feat, idx) => ({ feat, val: data.meanAbsShap[idx] }))
      .sort((a, b) => b.val - a.val)
      .slice(0, maxFeatures);

    return {
      y: sorted.map(item => item.feat).reverse(),
      x: sorted.map(item => item.val).reverse(),
      type: 'bar',
      orientation: 'h',
      marker: { color: colors.bars },
      text: sorted.map(item => item.val.toFixed(4)).reverse(),
      textposition: 'outside',
      hovertemplate: '<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>',
    } as Plotly.Data;
  }, [data, colors, maxFeatures]);

  if (!data.features.length || !trace) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No SHAP bar data available
      </div>
    );
  }

  return (
    <Plot
      key={themeKey}
      data={[trace]}
      layout={deepMergeLayout(themedLayout, {
        title: {
          text: title,
          font: { size: 14, family: 'Inter, sans-serif' },
        },
        font: { size: 11, family: 'Inter, sans-serif' },
        xaxis: {
          title: 'Mean |SHAP Value|',
        },
        yaxis: {
          automargin: true,
        },
        margin: { l: 150, r: 60, t: 50, b: 60 },
        height,
        showlegend: false,
      })}
      config={{
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        responsive: true,
      } as Partial<Plotly.Config>}
      style={{ width: '100%', height }}
    />
  );
}
