/**
 * Accumulated Local Effects (ALE) Plot Component
 * Shows unbiased feature effects by accumulating local differences
 * Better than PDP for correlated features
 */

import { useMemo } from 'react';

import { SafePlot } from '../charts/SafePlot';
import {
  CHART_TEXT_SIZE,
  MODEBAR_TITLE_MARGIN_TOP,
  titleBelowModebar,
} from '../charts/plotTheme';
import {
  getPlotlySeriesColors,
  getPlotlySemanticColors,
  getPlotlyThemeTokens,
} from '../charts/plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';

/**
 * Apply an alpha to a token colour for translucent ALE fills. Handles `#rgb`,
 * `#rrggbb`, and `rgb(...)`; otherwise returns the opaque input unchanged.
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

/**
 * Data structure for ALE plot
 */
export interface ALEData {
  feature: string;
  bins: number[];
  aleValues: number[];
  binCounts?: number[];
  confidenceInterval?: {
    lower: number[];
    upper: number[];
  };
}

export interface ALEPlotProps {
  data: ALEData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  showRug?: boolean;
  showConfidenceInterval?: boolean;
  showHistogram?: boolean;
  /** Y-axis title: what the effect is a change in (for example the outcome's name). */
  yAxisTitle?: string;
}

/**
 * Accumulated Local Effects (ALE) Plot
 *
 * ALE plots show the main effect of a feature by accumulating local
 * differences in predictions. Unlike PDP, ALE is unbiased for correlated features.
 *
 * @example
 * ```tsx
 * <ALEPlot
 *   data={{
 *     feature: 'temperature',
 *     bins: [0, 10, 20, 30, 40],
 *     aleValues: [0, 0.5, 1.2, 0.8, -0.3],
 *     binCounts: [10, 25, 30, 20, 15]
 *   }}
 *   showHistogram={true}
 * />
 * ```
 */
export function ALEPlot({
  data,
  title,
  height = 400,
  showRug = false,
  showConfidenceInterval = true,
  showHistogram = true,
  yAxisTitle = 'Accumulated Local Effect',
}: ALEPlotProps) {
  // Subscribe to the palette so data-mark colours recompute on switch; chrome
  // (bg/font/axis) comes from SafePlot's themed layout merge.
  const palette = useOrbitalTheme((s) => s.theme);
  const colors = useMemo(() => {
    const series = getPlotlySeriesColors();
    const tokens = getPlotlyThemeTokens();
    const aleLine = series[2]; // bluish-green primary series
    return {
      grid: tokens.grid,
      markerHalo: tokens.grid,
      aleLine,
      aleFill: withAlpha(aleLine, 0.15),
      histogram: tokens.textMuted,
      rug: tokens.textMuted,
    };
    // Re-key on palette so live tokens are re-read after a theme switch.
    // `palette` is the intentional trigger (the getComputedStyle reads inside
    // getPlotly* helpers are invisible to the deps linter).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [palette]);

  const traces = useMemo(() => {
    if (!data.bins.length || !data.aleValues.length) return [];

    const plotTraces: Plotly.Data[] = [];

    // Add histogram of bin counts (if available and enabled)
    if (showHistogram && data.binCounts && data.binCounts.length > 0) {
      const maxCount = Math.max(...data.binCounts);

      plotTraces.push({
        x: data.bins,
        y: data.binCounts.map(c => (c / maxCount) * Math.max(...data.aleValues) * 0.3),
        type: 'bar',
        name: 'Data Distribution',
        marker: { color: colors.histogram },
        opacity: 0.3,
        yaxis: 'y2',
        showlegend: false,
        hovertemplate: `<b>Bin Count</b><br>` +
          `Bin: %{x:.3f}<br>` +
          `Count: ${data.binCounts ? '%{text}' : 'N/A'}<extra></extra>`,
        text: data.binCounts.map(String),
      } as Plotly.Data);
    }

    // Add confidence interval
    if (showConfidenceInterval && data.confidenceInterval) {
      const { lower, upper } = data.confidenceInterval;

      plotTraces.push({
        x: [...data.bins, ...data.bins.slice().reverse()],
        y: [...upper, ...lower.slice().reverse()],
        fill: 'toself',
        fillcolor: colors.aleFill,
        line: { color: 'transparent' },
        type: 'scatter',
        mode: 'lines',
        name: 'Confidence Interval',
        showlegend: false,
        hovertemplate: '',
      });
    }

    // Main ALE line
    plotTraces.push({
      x: data.bins,
      y: data.aleValues,
      type: 'scatter',
      mode: 'lines+markers',
      name: data.feature,
      line: {
        color: colors.aleLine,
        width: 2.5,
      },
      marker: {
        color: colors.aleLine,
        size: 6,
        line: {
          color: colors.markerHalo,
          width: 1,
        },
      },
      hovertemplate: `<b>${data.feature}</b><br>` +
        `Value: %{x:.3f}<br>` +
        `ALE: %{y:.4f}<extra></extra>`,
    });

    // Add zero reference line
    plotTraces.push({
      x: [Math.min(...data.bins), Math.max(...data.bins)],
      y: [0, 0],
      type: 'scatter',
      mode: 'lines',
      line: {
        color: colors.grid,
        width: 1,
        dash: 'dash',
      },
      showlegend: false,
      hovertemplate: '',
    });

    // Add rug plot (if enabled)
    if (showRug && data.binCounts) {
      const minALE = Math.min(...data.aleValues);
      const rugY = minALE - (Math.max(...data.aleValues) - minALE) * 0.05;

      plotTraces.push({
        x: data.bins,
        y: Array(data.bins.length).fill(rugY),
        type: 'scatter',
        mode: 'markers',
        marker: {
          color: colors.rug,
          size: 3,
          symbol: 'line-ns-open',
        },
        showlegend: false,
        hovertemplate: '',
      });
    }

    return plotTraces;
  }, [data, colors, showRug, showConfidenceInterval, showHistogram]);

  if (!data.bins.length || !data.aleValues.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No ALE data available
      </div>
    );
  }

  const displayTitle = title || `Accumulated Local Effects: ${data.feature}`;

  return (
    <div className="w-full space-y-2">
      <div className="flex items-center justify-between px-2 text-xs text-[var(--text-muted)]">
        <span>{data.bins.length} bins</span>
        {data.binCounts && (
          <span>
            Total observations: {data.binCounts.reduce((a, b) => a + b, 0)}
          </span>
        )}
      </div>

      <SafePlot
        key={palette}
        data={traces}
        layout={{
          title: titleBelowModebar(displayTitle, { size: 14, family: 'Inter, sans-serif' }),
          font: { size: CHART_TEXT_SIZE, family: 'Inter, sans-serif' },
          xaxis: {
            title: data.feature,
            zeroline: false,
          },
          yaxis: {
            title: yAxisTitle,
            zeroline: true,
          },
          ...(showHistogram && data.binCounts
            ? {
                yaxis2: {
                  overlaying: 'y',
                  side: 'right',
                  showgrid: false,
                  showticklabels: false,
                },
              }
            : {}),
          margin: { l: 60, r: showHistogram && data.binCounts ? 40 : 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
          height,
          showlegend: false,
          hovermode: 'closest',
        } as Partial<Plotly.Layout>}
        config={{
          displayModeBar: true,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />

      <div className="px-2 text-xs text-[var(--text-muted)] space-y-1">
        <p>
          <strong>ALE interpretation:</strong> Shows the average change in prediction
          when changing {data.feature}, accounting for feature correlations.
        </p>
        <p>
          Values are centered at zero. Positive values indicate an increase in prediction,
          negative values indicate a decrease.
        </p>
      </div>
    </div>
  );
}

/**
 * Categorical ALE Plot for categorical features
 */
export interface CategoricalALEData {
  feature: string;
  categories: string[];
  aleValues: number[];
  counts?: number[];
  confidenceInterval?: {
    lower: number[];
    upper: number[];
  };
}

export interface CategoricalALEPlotProps {
  data: CategoricalALEData;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  showConfidenceInterval?: boolean;
}

/**
 * ALE Plot for Categorical Features
 */
export function CategoricalALEPlot({
  data,
  title,
  height = 350,
  showConfidenceInterval = true,
}: CategoricalALEPlotProps) {
  // Subscribe to the palette so sign-coloured bars recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const colors = useMemo(() => {
    const semantic = getPlotlySemanticColors();
    const tokens = getPlotlyThemeTokens();
    return {
      grid: tokens.grid,
      markerHalo: tokens.grid,
      positive: semantic.positive,
      negative: semantic.negative,
      neutral: semantic.neutral,
    };
    // `palette` is the intentional trigger for re-reading live tokens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [palette]);

  const traces = useMemo(() => {
    if (!data.categories.length || !data.aleValues.length) return [];

    const plotTraces: Plotly.Data[] = [];

    // Error bars for confidence interval
    const errorY = showConfidenceInterval && data.confidenceInterval ? {
      type: 'data' as const,
      symmetric: false,
      array: data.aleValues.map((v, i) => (data.confidenceInterval!.upper[i] || v) - v),
      arrayminus: data.aleValues.map((v, i) => v - (data.confidenceInterval!.lower[i] || v)),
      color: colors.neutral,
    } : undefined;

    // Bar colors based on positive/negative
    const barColors = data.aleValues.map(v =>
      Math.abs(v) < 0.001 ? colors.neutral :
        v > 0 ? colors.positive : colors.negative
    );

    plotTraces.push({
      x: data.categories,
      y: data.aleValues,
      type: 'bar',
      name: data.feature,
      marker: {
        color: barColors,
        line: {
          color: colors.markerHalo,
          width: 1,
        },
      },
      error_y: errorY,
      text: data.aleValues.map(v => v.toFixed(3)),
      textposition: 'outside',
      hovertemplate: `<b>%{x}</b><br>` +
        `ALE: %{y:.4f}<br>` +
        (data.counts ? `Count: ${data.counts[data.categories.indexOf('%{x}')]}` : '') +
        `<extra></extra>`,
    } as Plotly.Data);

    // Zero reference line
    plotTraces.push({
      x: data.categories,
      y: Array(data.categories.length).fill(0),
      type: 'scatter',
      mode: 'lines',
      line: {
        color: colors.grid,
        width: 1,
        dash: 'dash',
      },
      showlegend: false,
      hovertemplate: '',
    });

    return plotTraces;
  }, [data, colors, showConfidenceInterval]);

  if (!data.categories.length || !data.aleValues.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No categorical ALE data available
      </div>
    );
  }

  const displayTitle = title || `ALE: ${data.feature} (Categorical)`;

  return (
    <div className="w-full space-y-2">
      <SafePlot
        key={palette}
        data={traces}
        layout={{
          title: titleBelowModebar(displayTitle, { size: 14, family: 'Inter, sans-serif' }),
          font: { size: CHART_TEXT_SIZE, family: 'Inter, sans-serif' },
          xaxis: {
            title: data.feature,
            tickangle: data.categories.length > 5 ? -45 : 0,
          },
          yaxis: {
            title: 'Accumulated Local Effect',
            zeroline: true,
          },
          margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: data.categories.length > 5 ? 100 : 60 },
          height,
          showlegend: false,
          hovermode: 'closest',
        }}
        config={{
          displayModeBar: true,
          modeBarButtonsToRemove: ['lasso2d', 'select2d'],
          responsive: true,
        } as Partial<Plotly.Config>}
        style={{ width: '100%', height }}
      />

      <div className="px-2 text-xs text-[var(--text-muted)]">
        <p>
          <strong>Categorical ALE:</strong> Shows the effect of each category relative to the
          average prediction. Positive values increase prediction, negative values decrease it.
        </p>
      </div>
    </div>
  );
}

/**
 * ALE Comparison Plot for multiple features
 */
export interface ALEComparisonPlotProps {
  data: ALEData[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  normalize?: boolean;
}

export function ALEComparisonPlot({
  data,
  title = 'ALE Feature Comparison',
  height = 500,
  normalize = true,
}: ALEComparisonPlotProps) {
  // Subscribe to the palette so per-feature line colours recompute on switch.
  const palette = useOrbitalTheme((s) => s.theme);
  const colors = useMemo(
    () => ({
      lineColors: getPlotlySeriesColors(),
    }),
    // `palette` is the intentional trigger for re-reading live tokens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [palette],
  );

  const traces = useMemo(() => {
    if (!data.length) return [];

    const plotTraces: Plotly.Data[] = [];

    data.forEach((aleData, idx) => {
      const lineColor = colors.lineColors[idx % colors.lineColors.length];

      // Normalize if requested
      const values = normalize ? (() => {
        const max = Math.max(...aleData.aleValues.map(Math.abs));
        return max > 0 ? aleData.aleValues.map(v => v / max) : aleData.aleValues;
      })() : aleData.aleValues;

      plotTraces.push({
        x: aleData.bins,
        y: values,
        type: 'scatter',
        mode: 'lines',
        name: aleData.feature,
        line: {
          color: lineColor,
          width: 2,
        },
        hovertemplate: `<b>${aleData.feature}</b><br>` +
          `Value: %{x:.3f}<br>` +
          `ALE: %{y:.4f}<extra></extra>`,
      });
    });

    return plotTraces;
  }, [data, colors, normalize]);

  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No ALE data available
      </div>
    );
  }

  return (
    <SafePlot
      key={palette}
      data={traces}
      layout={{
        title: titleBelowModebar(title, { size: 14, family: 'Inter, sans-serif' }),
        font: { size: CHART_TEXT_SIZE, family: 'Inter, sans-serif' },
        xaxis: {
          title: 'Feature Value (normalized)',
          zeroline: false,
        },
        yaxis: {
          title: normalize ? 'Normalized ALE' : 'ALE',
          zeroline: true,
        },
        margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
        height,
        showlegend: true,
        legend: {
          x: 1.02,
          y: 1,
          xanchor: 'left',
        },
        hovermode: 'closest',
      } as Partial<Plotly.Layout>}
      config={{
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        responsive: true,
      } as Partial<Plotly.Config>}
      style={{ width: '100%', height }}
    />
  );
}
