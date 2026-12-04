/**
 * Partial Dependence Plot (PDP) Component
 * Shows the marginal effect of features on model predictions
 * Supports confidence intervals and multiple features overlay
 *
 * Palette chrome (paper/plot background, font, axis grid/zero/line colours) comes
 * from the central bridge through SafePlot. Per-feature line / marker / CI-fill
 * colours are drawn from the active palette's `--series-*` colourway (read live,
 * keyed on the palette) so the curves follow the active theme on every palette.
 *
 * The optional `theme` prop is retained for API compatibility but no longer drives
 * colours — the active Orbital palette does, via SafePlot.
 */

import { SafePlot } from '../charts/SafePlot';
import {
  CHART_TEXT_SIZE,
  MODEBAR_TITLE_MARGIN_TOP,
  titleBelowModebar,
} from '../charts/plotTheme';
import { useMemo } from 'react';

import { getPlotlyThemeTokens } from '../charts/plotlyTheme';
import { useOrbitalTheme } from '../../preview-orbital/theme/useOrbitalTheme';
import { rugLayout, rugTrace } from './rug';

/**
 * Data structure for a single feature's PDP
 */
export interface PDPData {
  feature: string;
  values: number[];
  pdpValues: number[];
  confidenceInterval?: {
    lower: number[];
    upper: number[];
  };
}

export interface PDPPlotProps {
  data: PDPData[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  showLegend?: boolean;
  showConfidenceInterval?: boolean;
  xAxisTitle?: string;
  yAxisTitle?: string;
  /** Observed values of the single plotted feature, drawn as a rug under the curve. */
  observedValues?: number[];
}

/** Convert a `#rrggbb` hex to an `rgba()` string with the given alpha. Returns the
 *  input unchanged when it is not a 6-digit hex (defensive — palette tokens are hex). */
function hexToRgba(hex: string, alpha: number): string {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return hex;
  const int = parseInt(m[1], 16);
  const r = (int >> 16) & 255;
  const g = (int >> 8) & 255;
  const b = int & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Partial Dependence Plot Component
 *
 * @example
 * ```tsx
 * <PDPPlot
 *   data={[
 *     {
 *       feature: 'temperature',
 *       values: [0, 10, 20, 30],
 *       pdpValues: [100, 150, 200, 180],
 *       confidenceInterval: {
 *         lower: [90, 140, 190, 170],
 *         upper: [110, 160, 210, 190]
 *       }
 *     }
 *   ]}
 *   showConfidenceInterval={true}
 * />
 * ```
 */
export function PDPPlot({
  data,
  title = 'Partial Dependence Plot',
  height = 400,
  showLegend = true,
  showConfidenceInterval = true,
  xAxisTitle = 'Feature Value',
  yAxisTitle = 'Partial Dependence',
  observedValues,
}: PDPPlotProps) {
  const palette = useOrbitalTheme((s) => s.theme);

  // Series colourway from the active palette. `getPlotlyThemeTokens()` reads live CSS
  // tokens off the document root, so `palette` is the intended recompute trigger even
  // though the linter can't see the dependency statically.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const lineColors = useMemo(() => getPlotlyThemeTokens().colorway, [palette]);

  const traces = useMemo(() => {
    if (!data.length) return [];

    const plotTraces: Plotly.Data[] = [];

    data.forEach((pdpData, idx) => {
      const lineColor = lineColors[idx % lineColors.length];
      const fillColor = hexToRgba(lineColor, 0.15);

      // Add confidence interval as filled area
      if (showConfidenceInterval && pdpData.confidenceInterval) {
        const { lower, upper } = pdpData.confidenceInterval;

        // Confidence interval fill
        plotTraces.push({
          x: [...pdpData.values, ...pdpData.values.slice().reverse()],
          y: [...upper, ...lower.slice().reverse()],
          fill: 'toself',
          fillcolor: fillColor,
          line: { color: 'transparent' },
          type: 'scatter',
          mode: 'lines',
          name: `${pdpData.feature} CI`,
          showlegend: false,
          hovertemplate: '',
        });
      }

      // Main PDP line
      plotTraces.push({
        x: pdpData.values,
        y: pdpData.pdpValues,
        type: 'scatter',
        mode: 'lines+markers',
        name: pdpData.feature,
        line: {
          color: lineColor,
          width: 2.5,
        },
        marker: {
          color: lineColor,
          size: 6,
        },
        hovertemplate: `<b>${pdpData.feature}</b><br>` +
          `Value: %{x:.3f}<br>` +
          `PDP: %{y:.4f}<extra></extra>`,
      });
    });

    // A rug belongs to one feature's own x-axis.
    if (data.length === 1 && data[0]) {
      const rug = rugTrace(data[0].feature, observedValues, getPlotlyThemeTokens().textMuted);
      if (rug) plotTraces.push(rug);
    }

    return plotTraces;
  }, [data, lineColors, showConfidenceInterval, observedValues]);

  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No PDP data available
      </div>
    );
  }

  // Determine if we're showing a single feature or multiple
  const singleFeature = data.length === 1;
  const displayTitle = singleFeature && data[0]
    ? `${title}: ${data[0].feature}`
    : title;
  const rug = rugLayout(traces.some((t) => (t as { yaxis?: string }).yaxis === 'y2'));

  return (
    <div className="w-full">
      <SafePlot
        data={traces}
        layout={{
          title: titleBelowModebar(displayTitle, { size: 14, family: 'Inter, sans-serif' }),
          font: { size: CHART_TEXT_SIZE, family: 'Inter, sans-serif' },
          xaxis: {
            title: singleFeature && data[0] ? data[0].feature : xAxisTitle,
            zeroline: false,
          },
          yaxis: {
            title: yAxisTitle,
            zeroline: true,
            ...(rug.yaxisDomain ? { domain: rug.yaxisDomain } : {}),
          },
          ...(rug.yaxis2 ? { yaxis2: rug.yaxis2 } : {}),
          margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
          height,
          showlegend: showLegend && data.length > 1,
          legend: {
            x: 1.02,
            y: 1,
            xanchor: 'left',
          },
          hovermode: 'closest',
        }}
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

/**
 * Simplified PDP plot for a single feature (common use case)
 */
export interface SimplePDPPlotProps {
  feature: string;
  values: number[];
  pdpValues: number[];
  confidenceInterval?: {
    lower: number[];
    upper: number[];
  };
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  /** Y-axis title: what the curve's values are (for example the outcome's name). */
  yAxisTitle?: string;
  /** Observed values of the feature, drawn as a rug under the curve. */
  observedValues?: number[];
}

export function SimplePDPPlot({
  feature,
  values,
  pdpValues,
  confidenceInterval,
  title,
  theme = 'dark',
  height = 350,
  yAxisTitle,
  observedValues,
}: SimplePDPPlotProps) {
  return (
    <PDPPlot
      data={[{ feature, values, pdpValues, confidenceInterval }]}
      title={title}
      theme={theme}
      height={height}
      showLegend={false}
      yAxisTitle={yAxisTitle}
      observedValues={observedValues}
    />
  );
}

/**
 * PDP comparison plot for multiple features with normalized scales
 */
export interface PDPComparisonPlotProps {
  data: PDPData[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  normalize?: boolean;
}

export function PDPComparisonPlot({
  data,
  title = 'Feature Importance Comparison (PDP)',
  theme = 'dark',
  height = 400,
  normalize = true,
}: PDPComparisonPlotProps) {
  const normalizedData = useMemo(() => {
    if (!normalize) return data;

    return data.map(pdp => {
      const min = Math.min(...pdp.pdpValues);
      const max = Math.max(...pdp.pdpValues);
      const range = max - min || 1;

      return {
        ...pdp,
        pdpValues: pdp.pdpValues.map(v => (v - min) / range),
        confidenceInterval: pdp.confidenceInterval ? {
          lower: pdp.confidenceInterval.lower.map(v => (v - min) / range),
          upper: pdp.confidenceInterval.upper.map(v => (v - min) / range),
        } : undefined,
      };
    });
  }, [data, normalize]);

  return (
    <PDPPlot
      data={normalizedData}
      title={title}
      theme={theme}
      height={height}
      showLegend={true}
      showConfidenceInterval={false}
      yAxisTitle={normalize ? 'Normalized Partial Dependence' : 'Partial Dependence'}
    />
  );
}
