/**
 * Individual Conditional Expectation (ICE) Plot Component
 * Shows how predictions change for individual instances as a feature varies
 * Provides insight into heterogeneous effects and interactions
 */

import { SafePlot as Plot } from '../charts/SafePlot';
import {
  CHART_TEXT_SIZE,
  MODEBAR_TITLE_MARGIN_TOP,
  titleBelowModebar,
} from '../charts/plotTheme';
import { useMemo, useState } from 'react';
import {
  usePlotlyThemeLayout,
  deepMergeLayout,
  getPlotlyThemeTokens,
} from '../charts/plotlyTheme';
import { rugLayout, rugTrace } from './rug';

/** Read a semantic CSS token off the document root, with a dark-theme fallback. */
function readThemeColor(name: string, fallback: string): string {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return fallback;
  }
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value.length > 0 ? value : fallback;
}

/**
 * Data structure for a single ICE curve (one instance)
 */
export interface ICECurve {
  instanceId: string | number;
  values: number[];
  predictions: number[];
  isHighlighted?: boolean;
}

/**
 * PDP line data (average of all ICE curves)
 */
export interface PDPLine {
  values: number[];
  predictions: number[];
}

export interface ICEPlotProps {
  feature: string;
  iceLines: ICECurve[];
  pdpLine?: PDPLine;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
  showPDP?: boolean;
  maxLines?: number;
  highlightedInstances?: (string | number)[];
  onInstanceClick?: (instanceId: string | number) => void;
  opacity?: number;
  /** Y-axis title: what the curves' values are (for example the outcome's name). */
  yAxisTitle?: string;
  /** Observed values of the feature, drawn as a rug under the curves. */
  observedValues?: number[];
}

/**
 * Individual Conditional Expectation (ICE) Plot
 *
 * @example
 * ```tsx
 * <ICEPlot
 *   feature="temperature"
 *   iceLines={[
 *     { instanceId: 1, values: [0, 10, 20], predictions: [100, 120, 130] },
 *     { instanceId: 2, values: [0, 10, 20], predictions: [90, 110, 140] }
 *   ]}
 *   pdpLine={{ values: [0, 10, 20], predictions: [95, 115, 135] }}
 *   showPDP={true}
 * />
 * ```
 */
export function ICEPlot({
  feature,
  iceLines,
  pdpLine,
  title,
  height = 450,
  showPDP = true,
  maxLines = 100,
  highlightedInstances = [],
  onInstanceClick: _onInstanceClick,
  opacity = 0.3,
  yAxisTitle = 'Prediction',
  observedValues,
}: ICEPlotProps) {
  const [_hoveredInstance, _setHoveredInstance] = useState<string | number | null>(null);
  const { layout: themedLayout, themeKey } = usePlotlyThemeLayout();

  // Data-mark colours from the active theme. Roles are semantic to the chart's
  // visual hierarchy: muted background ICE curves, a warning-toned highlight, and
  // a success/accent average (PDP) line. Recompute on palette switch.
  const colors = useMemo(() => {
    const t = getPlotlyThemeTokens();
    return {
      iceLine: t.textMuted,
      iceHighlight: readThemeColor('--warning', '#f59e0b'),
      pdpLine: readThemeColor('--success', t.accent),
    };
    // themeKey is the intended trigger: the tokens are read off the live DOM, so
    // the palette key (not a referenced value) is what must re-run this memo.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);

  const traces = useMemo(() => {
    if (!iceLines.length) return [];

    const plotTraces: Plotly.Data[] = [];

    // Sample ICE lines if there are too many
    const sampledLines = iceLines.length > maxLines
      ? iceLines.filter((_, idx) => idx % Math.ceil(iceLines.length / maxLines) === 0)
      : iceLines;

    // Separate highlighted and regular lines
    const regularLines = sampledLines.filter(
      line => !highlightedInstances.includes(line.instanceId) && !line.isHighlighted
    );
    const highlighted = sampledLines.filter(
      line => highlightedInstances.includes(line.instanceId) || line.isHighlighted
    );

    // Add regular ICE lines
    regularLines.forEach(line => {
      const isHovered = _hoveredInstance === line.instanceId;

      plotTraces.push({
        x: line.values,
        y: line.predictions,
        type: 'scatter',
        mode: 'lines',
        name: `Instance ${line.instanceId}`,
        line: {
          color: colors.iceLine,
          width: isHovered ? 2 : 1,
        },
        opacity: isHovered ? 0.9 : opacity,
        showlegend: false,
        hovertemplate: `<b>Instance ${line.instanceId}</b><br>` +
          `${feature}: %{x:.3f}<br>` +
          `Prediction: %{y:.4f}<extra></extra>`,
      } as Plotly.Data);
    });

    // Add highlighted ICE lines (on top)
    highlighted.forEach(line => {
      plotTraces.push({
        x: line.values,
        y: line.predictions,
        type: 'scatter',
        mode: 'lines+markers',
        name: `Instance ${line.instanceId}`,
        line: {
          color: colors.iceHighlight,
          width: 2.5,
        },
        marker: {
          color: colors.iceHighlight,
          size: 6,
        },
        opacity: 0.95,
        showlegend: true,
        hovertemplate: `<b>Instance ${line.instanceId}</b><br>` +
          `${feature}: %{x:.3f}<br>` +
          `Prediction: %{y:.4f}<extra></extra>`,
      } as Plotly.Data);
    });

    // Add PDP line (average effect)
    if (showPDP && pdpLine) {
      plotTraces.push({
        x: pdpLine.values,
        y: pdpLine.predictions,
        type: 'scatter',
        mode: 'lines',
        name: 'PDP (Average)',
        line: {
          color: colors.pdpLine,
          width: 3,
          dash: 'dash',
        },
        opacity: 1,
        showlegend: true,
        hovertemplate: `<b>Average Effect</b><br>` +
          `${feature}: %{x:.3f}<br>` +
          `Prediction: %{y:.4f}<extra></extra>`,
      } as Plotly.Data);
    }

    const rug = rugTrace(feature, observedValues, colors.iceLine);
    if (rug) plotTraces.push(rug);

    return plotTraces;
  }, [
    observedValues,
    iceLines,
    pdpLine,
    feature,
    colors,
    showPDP,
    maxLines,
    highlightedInstances,
    _hoveredInstance,
    opacity,
  ]);

  // Calculate variance to show heterogeneity. Computed before the early return so
  // the hook order is stable across renders (rules-of-hooks).
  const variance = useMemo(() => {
    if (!iceLines.length || !iceLines[0]) return 0;

    const allPredictions = iceLines.flatMap(line => line.predictions);
    const mean = allPredictions.reduce((a, b) => a + b, 0) / allPredictions.length;
    const sumSquares = allPredictions.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0);
    return Math.sqrt(sumSquares / allPredictions.length);
  }, [iceLines]);

  if (!iceLines.length) {
    return (
      <div className="flex items-center justify-center h-64 text-[var(--text-muted)]">
        No ICE data available
      </div>
    );
  }

  const displayTitle = title || `Individual Conditional Expectation: ${feature}`;
  const rug = rugLayout(traces.some((t) => (t as { yaxis?: string }).yaxis === 'y2'));

  return (
    <div className="w-full space-y-2">
      <div className="flex items-center justify-between px-2 text-xs text-[var(--text-muted)]">
        <div className="flex items-center gap-4">
          <span>
            {iceLines.length > maxLines ? `${maxLines} of ${iceLines.length}` : iceLines.length} instances
          </span>
          <span>
            Std Dev: {variance.toFixed(4)}
          </span>
        </div>
        <div className="flex items-center gap-3">
          {showPDP && (
            <span className="flex items-center gap-1">
              <span className="w-8 h-0.5 border-t-2 border-dashed" style={{ borderColor: colors.pdpLine }}></span>
              <span>Average (PDP)</span>
            </span>
          )}
          {highlightedInstances.length > 0 && (
            <span className="flex items-center gap-1">
              <span className="w-3 h-3 rounded-full" style={{ backgroundColor: colors.iceHighlight }}></span>
              <span>Highlighted</span>
            </span>
          )}
        </div>
      </div>

      {/* eslint-disable-next-line @typescript-eslint/ban-ts-comment */}
      {/* @ts-ignore - onHover and onClick props exist in plotly but not in types */}
      <Plot
        key={themeKey}
        data={traces}
        layout={deepMergeLayout(themedLayout, {
          title: titleBelowModebar(displayTitle, { size: 14, family: 'Inter, sans-serif' }),
          font: { size: CHART_TEXT_SIZE, family: 'Inter, sans-serif' },
          xaxis: {
            title: feature,
            zeroline: false,
          },
          yaxis: {
            title: yAxisTitle,
            zeroline: false,
            ...(rug.yaxisDomain ? { domain: rug.yaxisDomain } : {}),
          },
          ...(rug.yaxis2 ? { yaxis2: rug.yaxis2 } : {}),
          margin: { l: 60, r: 20, t: MODEBAR_TITLE_MARGIN_TOP, b: 60 },
          height,
          showlegend: highlightedInstances.length > 0 || showPDP,
          legend: {
            x: 1.02,
            y: 1,
            xanchor: 'left',
          },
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

/**
 * Centered ICE Plot - shows ICE curves centered at a reference point
 * Useful for highlighting changes relative to a baseline
 */
export interface CenteredICEPlotProps {
  feature: string;
  iceLines: ICECurve[];
  centerIndex?: number;
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

export function CenteredICEPlot({
  feature,
  iceLines,
  centerIndex = 0,
  title,
  theme = 'dark',
  height = 450,
}: CenteredICEPlotProps) {
  const centeredLines = useMemo(() => {
    return iceLines.map(line => {
      const centerValue = line.predictions[centerIndex] || line.predictions[0];
      return {
        ...line,
        predictions: line.predictions.map(p => p - centerValue),
      };
    });
  }, [iceLines, centerIndex]);

  const displayTitle = title || `Centered ICE Plot: ${feature}`;

  return (
    <ICEPlot
      feature={feature}
      iceLines={centeredLines}
      showPDP={false}
      title={displayTitle}
      theme={theme}
      height={height}
    />
  );
}

/**
 * Derivative ICE Plot - shows rate of change for each instance
 * Useful for identifying interaction effects
 */
export interface DerivativeICEPlotProps {
  feature: string;
  iceLines: ICECurve[];
  title?: string;
  theme?: 'dark' | 'light';
  height?: number;
}

export function DerivativeICEPlot({
  feature,
  iceLines,
  title,
  theme = 'dark',
  height = 450,
}: DerivativeICEPlotProps) {
  const derivativeLines = useMemo(() => {
    return iceLines.map(line => {
      const derivatives: number[] = [];
      for (let i = 1; i < line.predictions.length; i++) {
        const dy = line.predictions[i] - line.predictions[i - 1];
        const dx = line.values[i] - line.values[i - 1];
        derivatives.push(dx !== 0 ? dy / dx : 0);
      }

      return {
        ...line,
        values: line.values.slice(1),
        predictions: derivatives,
      };
    });
  }, [iceLines]);

  const displayTitle = title || `ICE Derivatives: ${feature}`;

  return (
    <ICEPlot
      feature={feature}
      iceLines={derivativeLines}
      showPDP={false}
      title={displayTitle}
      theme={theme}
      height={height}
    />
  );
}
