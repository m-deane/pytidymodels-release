/**
 * CoefficientForestPlot — the correct chart type for model inference (roadmap
 * Phase 3, CD-9). Renders each coefficient as a point with a confidence-interval
 * whisker, replacing the plain horizontal |coef| bar that ignored the
 * `std_error` / CI already present in the data.
 *
 * A zero reference line marks significance: intervals that cross zero are not
 * significant at the chosen level. Uses the shared `plotTheme` + SafePlot.
 */
import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { ChartEmptyState } from './ChartEmptyState';
import { ChartFigure } from './ChartFigure';
import { seriesSummary } from './chartSummary';
import {
  plotTheme,
  plotConfig,
  getPlotThemeColors,
  statusColor,
  MODEBAR_MARGIN_TOP,
  MODEBAR_TITLE_MARGIN_TOP,
  titleBelowModebar,
} from './plotTheme';
import { useReducedMotion } from './useReducedMotion';
import type { CoefficientRow } from '../../types/modelResults';

export interface CoefficientForestPlotProps {
  coefficients: CoefficientRow[];
  isDark: boolean;
  height?: number | string;
  title?: string;
  /** Hide the intercept row (usually dominates the scale). Default true. */
  hideIntercept?: boolean;
  /**
   * 'importance' for tree feature importances: no sign, effect size or CI, so
   * the axis, hover and trace read "Importance" and the no-CI note is dropped.
   * Default 'coefficient'.
   */
  kind?: 'coefficient' | 'importance';
}

const isIntercept = (v: string) =>
  /^(intercept|\(intercept\)|const|_cons)$/i.test(v.trim());

export function CoefficientForestPlot({
  coefficients,
  isDark,
  height = 420,
  title = 'Coefficients (point + 95% CI)',
  hideIntercept = true,
  kind = 'coefficient',
}: CoefficientForestPlotProps) {
  const isImportance = kind === 'importance';
  const reducedMotion = useReducedMotion();
  const c = getPlotThemeColors(isDark);

  const rows = useMemo(() => {
    const filtered = coefficients.filter(
      (r) =>
        r.variable != null &&
        typeof r.coefficient === 'number' &&
        Number.isFinite(r.coefficient) &&
        (!hideIntercept || !isIntercept(r.variable))
    );
    // Sort by coefficient magnitude (largest at the top of the forest).
    return [...filtered].sort(
      (a, b) => Math.abs(a.coefficient) - Math.abs(b.coefficient)
    );
  }, [coefficients, hideIntercept]);

  const { traces, hasCI } = useMemo(() => {
    if (rows.length === 0) return { traces: [] as Plotly.Data[], hasCI: false };

    const y = rows.map((r) => r.variable);
    const x = rows.map((r) => r.coefficient);

    // CI from conf_low/conf_high, else derive a 95% band from std_error.
    const lower = rows.map((r) =>
      r.conf_low != null
        ? r.coefficient - r.conf_low
        : r.std_error != null
          ? 1.96 * r.std_error
          : 0
    );
    const upper = rows.map((r) =>
      r.conf_high != null
        ? r.conf_high - r.coefficient
        : r.std_error != null
          ? 1.96 * r.std_error
          : 0
    );
    const anyCI = rows.some(
      (r) => r.conf_low != null || r.conf_high != null || r.std_error != null
    );

    // Colour points by significance (p < 0.05 ⇒ pass, else muted).
    const markerColors = rows.map((r) =>
      r.p_value != null
        ? r.p_value < 0.05
          ? statusColor('pass', isDark)
          : c.textMuted
        : statusColor('pass', isDark)
    );

    const trace: Plotly.Data = {
      x,
      y,
      type: 'scatter',
      mode: 'markers',
      orientation: 'h',
      marker: { color: markerColors, size: 9, symbol: 'circle' },
      error_x: anyCI
        ? {
            type: 'data',
            symmetric: false,
            array: upper,
            arrayminus: lower,
            color: c.textMuted,
            thickness: 1.5,
            width: 4,
          }
        : undefined,
      hovertemplate: isImportance
        ? '<b>%{y}</b><br>importance %{x:.4f}<extra></extra>'
        : '<b>%{y}</b><br>coef %{x:.4f}<extra></extra>',
      name: isImportance ? 'Importance' : 'Coefficient',
    };

    return { traces: [trace], hasCI: anyCI };
  }, [rows, isDark, c.textMuted, isImportance]);

  if (traces.length === 0) {
    return (
      <ChartEmptyState
        message="No coefficients to plot"
        reason="This model exposes no coefficient table (e.g. a tree or boosting model)."
        height={height}
      />
    );
  }

  const layout: Partial<Plotly.Layout> = {
    ...plotTheme(isDark, {
      legend: 'none',
      reducedMotion,
      // An untitled plot (a report tile with its own header) only clears the modebar.
      margin: { t: title ? MODEBAR_TITLE_MARGIN_TOP : MODEBAR_MARGIN_TOP, b: 44, l: 140, r: 24 },
    }),
    ...(title ? { title: titleBelowModebar(title) } : {}),
    xaxis: {
      ...plotTheme(isDark).xaxis,
      title: { text: isImportance ? 'Importance' : 'Coefficient' },
      zeroline: true,
      zerolinecolor: c.zeroline,
      zerolinewidth: 1.5,
    },
    yaxis: {
      ...plotTheme(isDark).yaxis,
      automargin: true,
    },
    shapes: [
      {
        type: 'line',
        xref: 'x',
        yref: 'paper',
        x0: 0,
        x1: 0,
        y0: 0,
        y1: 1,
        line: { color: c.splitLine, width: 1, dash: 'dash' },
        layer: 'below',
      },
    ],
  };

  return (
    <ChartFigure
      label={title}
      summary={seriesSummary(
        rows.map((r) => r.variable),
        rows.map((r) => r.coefficient)
      )}
    >
      <SafePlot
        data={traces}
        layout={layout}
        config={plotConfig()}
        style={{ width: '100%', height: typeof height === 'number' ? `${height}px` : height }}
      />
      {!hasCI && !isImportance && (
        <p className="mt-1 text-xs text-[var(--text-faint)]">
          No standard errors / CI in the data — showing point estimates only.
        </p>
      )}
    </ChartFigure>
  );
}

export default CoefficientForestPlot;
