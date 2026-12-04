/**
 * CalibrationChart — interval reliability diagram (UI redesign residual R1).
 *
 * Plots EMPIRICAL interval coverage (y) against NOMINAL coverage = 1 - alpha (x)
 * for each model across the conformal alpha sweep. A perfectly-calibrated model
 * sits on the y = x diagonal; points above it over-cover (intervals too wide),
 * points below under-cover (intervals too narrow).
 *
 * HONESTY HOLD: every point is a real yardstick `interval_coverage` value the
 * backend computed on the run's real intervals + real truth (the `calibration`
 * block from /api/results/{job}/calibration). Nothing is interpolated. When no
 * calibration data exists (the run never produced prediction intervals, or no
 * truth could be aligned) this renders an explicit empty state instead of
 * inventing a curve — the parent gates rendering on `available`.
 *
 * Uses the shared plotTheme + SERIES_PALETTE colourway + SafePlot + ChartFigure,
 * matching every other chart in the redesigned dashboard.
 */
import { useMemo } from 'react';
import { SafePlot } from './SafePlot';
import { ChartEmptyState } from './ChartEmptyState';
import { ChartFigure } from './ChartFigure';
import { plotTheme, plotConfig, getPlotThemeColors, seriesColor } from './plotTheme';
import { useReducedMotion } from './useReducedMotion';

/** One backend calibration record (real yardstick metrics for a model+alpha). */
export interface CalibrationRecord {
  model_id: string;
  wflow_id?: string | null;
  alpha: number;
  nominal_coverage: number;
  coverage: number | null;
  interval_width?: number | null;
  winkler_score?: number | null;
  n: number;
}

export interface CalibrationChartProps {
  /** Calibration records from /api/results/{job}/calibration. */
  records: CalibrationRecord[];
  isDark: boolean;
  height?: number | string;
  title?: string;
}

function modelLabel(r: CalibrationRecord): string {
  return r.model_id || r.wflow_id || 'model';
}

export function CalibrationChart({
  records,
  isDark,
  height = 420,
  title,
}: CalibrationChartProps) {
  const reducedMotion = useReducedMotion();
  const c = getPlotThemeColors(isDark);
  const chartTitle = title ?? 'Interval calibration (empirical vs nominal coverage)';

  const { traces, modelCount, pointCount } = useMemo(() => {
    // Group records by model so each model is one connected reliability curve.
    const byModel = new Map<string, CalibrationRecord[]>();
    for (const r of records) {
      if (r.coverage == null || !Number.isFinite(r.coverage)) continue;
      if (!Number.isFinite(r.nominal_coverage)) continue;
      const label = modelLabel(r);
      if (!byModel.has(label)) byModel.set(label, []);
      byModel.get(label)!.push(r);
    }

    const data: Plotly.Data[] = [];
    let points = 0;
    let i = 0;
    for (const [label, recs] of byModel) {
      // Sort along the x-axis (nominal coverage ascending) for a clean curve.
      const sorted = [...recs].sort((a, b) => a.nominal_coverage - b.nominal_coverage);
      const x = sorted.map((r) => r.nominal_coverage);
      const y = sorted.map((r) => r.coverage as number);
      const customdata = sorted.map((r) => [
        r.alpha,
        r.interval_width ?? NaN,
        r.winkler_score ?? NaN,
        r.n,
      ]);
      points += sorted.length;
      data.push({
        type: 'scatter',
        mode: sorted.length > 1 ? 'lines+markers' : 'markers',
        name: label,
        x,
        y,
        customdata,
        marker: { color: seriesColor(i, isDark), size: 9 },
        line: { color: seriesColor(i, isDark), width: 2 },
        hovertemplate:
          `<b>${label}</b><br>` +
          'Nominal %{x:.0%} (α=%{customdata[0]:.2f})<br>' +
          'Empirical %{y:.1%}<br>' +
          'Width %{customdata[1]:.3f} · Winkler %{customdata[2]:.3f}<br>' +
          'n=%{customdata[3]}<extra></extra>',
      } as Plotly.Data);
      i += 1;
    }

    return { traces: data, modelCount: byModel.size, pointCount: points };
  }, [records, isDark]);

  if (traces.length === 0 || pointCount === 0) {
    return (
      <ChartEmptyState
        message="No interval calibration available"
        reason="This run did not compute prediction intervals (or no ground truth could be aligned to them), so there is no empirical coverage to plot. Re-run with conformal prediction intervals enabled to populate this reliability diagram."
        height={height}
      />
    );
  }

  // Diagonal y = x reference (perfect calibration) spanning the data range.
  const allNominal = records
    .map((r) => r.nominal_coverage)
    .filter((v) => Number.isFinite(v));
  const lo = Math.max(0, Math.min(...allNominal) - 0.05);
  const hi = Math.min(1, Math.max(...allNominal) + 0.05);
  const diagonal: Plotly.Data = {
    type: 'scatter',
    mode: 'lines',
    name: 'Perfect calibration',
    x: [lo, hi],
    y: [lo, hi],
    line: { color: c.textMuted, width: 1.5, dash: 'dash' },
    hoverinfo: 'skip',
    showlegend: true,
  } as Plotly.Data;

  const summary =
    `Interval reliability across ${modelCount} ` +
    `${modelCount === 1 ? 'model' : 'models'} (${pointCount} alpha points). ` +
    'Points on the dashed diagonal are perfectly calibrated; above it over-covers, below under-covers.';

  const axis = plotTheme(isDark).xaxis as Partial<Plotly.LayoutAxis>;
  // `tickformat` is valid Plotly but absent from this project's LayoutAxis
  // typings, so the percentage format is spread in via a loosely-typed record.
  const pct: Record<string, unknown> = { tickformat: '.0%' };
  const layout: Partial<Plotly.Layout> = {
    ...plotTheme(isDark, {
      legend: 'bottom-horizontal',
      reducedMotion,
      margin: { t: 40, b: 96, l: 64, r: 24 },
    }),
    title: { text: chartTitle },
    xaxis: {
      ...axis,
      ...pct,
      title: { text: 'Nominal coverage (1 − α)' },
      range: [lo, hi],
    },
    yaxis: {
      ...axis,
      ...pct,
      title: { text: 'Empirical coverage' },
      zeroline: true,
      zerolinecolor: c.zeroline,
    },
  };

  return (
    <ChartFigure label={chartTitle} summary={summary}>
      <SafePlot
        data={[diagonal, ...traces]}
        layout={layout}
        config={plotConfig()}
        style={{ width: '100%', height: typeof height === 'number' ? `${height}px` : height }}
      />
    </ChartFigure>
  );
}

export default CalibrationChart;
