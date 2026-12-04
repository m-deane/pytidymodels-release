/**
 * Plotly figures for the Backtest tab's four plots, built from the
 * `/backtest/visualize/{id}/{plot_type}` payloads (shapes in
 * `react-dashboard/backend/api/routes/backtest.py`):
 *
 * - accuracy_over_time: one row per forecast date, `{date, rmse, mae, ...}`.
 * - horizon_comparison: long rows `{horizon, metric, value, wflow_id}`, or the
 *   older wide `{horizon, rmse, n_folds}`.
 * - vintage_drift: `{vintage, metric_value, drift_pct, drift_score}`, where
 *   `metric_value` is the fold RMSE and `drift_pct` its change from the first
 *   vintage.
 * - revision_impact: one row per column, `{feature, revision_magnitude,
 *   max_revision, revision_std, n_observations}`.
 *
 * Each builder returns the traces, the plot-specific layout and, when the
 * payload has nothing to draw, a message to show instead of an empty chart.
 */
import { metricTitle } from '../../utils/metricLabels';

export type BacktestPlotType =
  | 'accuracy_over_time'
  | 'horizon_comparison'
  | 'vintage_drift'
  | 'revision_impact';

type PayloadRow = Record<string, unknown>;

export interface BacktestFigure {
  traces: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  /** A line shown above the chart, e.g. when the picked metric was missing. */
  note: string | null;
  /** Shown instead of the chart when there is nothing to plot. */
  emptyMessage: string | null;
}

export interface BacktestFigureOptions {
  /** The metric picked in the tab's Configuration panel (rmse, mae, ...). */
  metric: string;
  colors: readonly string[];
}

/** The metric's display name (the shared one in utils/metricLabels). */
export function metricLabel(metric: string): string {
  return metricTitle(metric);
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

/** `"2020-12-01 00:00:00"` -> `"2020-12-01"`; other values pass through. */
function dateOnly(v: unknown): string {
  const text = String(v ?? '');
  return /^\d{4}-\d{2}-\d{2}[ T]00:00:00/.test(text) ? text.slice(0, 10) : text;
}

/**
 * The metric to plot: the picked one when the payload has it, else RMSE, else
 * the first available. The note says when the picked metric was missing.
 */
function chooseMetric(
  available: string[],
  picked: string,
): { metric: string | null; note: string | null } {
  if (available.length === 0) return { metric: null, note: null };
  if (available.includes(picked)) return { metric: picked, note: null };
  const fallback = available.includes('rmse') ? 'rmse' : available[0];
  return {
    metric: fallback,
    note: `${metricLabel(picked)} is not in this backtest's results; showing ${metricLabel(fallback)}.`,
  };
}

/** Numeric horizon of a label such as "10M ahead", "M+3" or "h=2" (NaN when none). */
export function horizonOrder(label: string): number {
  const match = /-?\d+(?:\.\d+)?/.exec(label);
  return match ? Number(match[0]) : Number.NaN;
}

function sortHorizons(labels: Iterable<string>): string[] {
  return Array.from(new Set(labels)).sort((a, b) => {
    const na = horizonOrder(a);
    const nb = horizonOrder(b);
    if (Number.isNaN(na) && Number.isNaN(nb)) return a.localeCompare(b);
    if (Number.isNaN(na)) return 1;
    if (Number.isNaN(nb)) return -1;
    return na - nb || a.localeCompare(b);
  });
}

function empty(message: string): BacktestFigure {
  return { traces: [], layout: {}, note: null, emptyMessage: message };
}

function accuracyOverTime(rows: PayloadRow[], opts: BacktestFigureOptions): BacktestFigure {
  const dated = rows
    .filter((r) => r.date != null)
    .slice()
    .sort((a, b) => String(a.date).localeCompare(String(b.date)));
  const available = Array.from(
    new Set(dated.flatMap((r) => Object.keys(r).filter((k) => k !== 'date' && isFiniteNumber(r[k])))),
  );
  const { metric, note } = chooseMetric(available, opts.metric);
  if (!metric) return empty('No fold metrics were recorded for this backtest.');
  const points = dated.filter((r) => isFiniteNumber(r[metric]));
  return {
    traces: [
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: metricLabel(metric),
        x: points.map((r) => dateOnly(r.date)),
        y: points.map((r) => r[metric] as number),
        line: { color: opts.colors[0] },
        hovertemplate: `%{x}<br>${metricLabel(metric)}: %{y:.4f}<extra></extra>`,
      },
    ],
    layout: {
      xaxis: { title: { text: 'Forecast date (vintage)' }, type: 'date', automargin: true },
      yaxis: { title: { text: metricLabel(metric) }, automargin: true },
      showlegend: false,
    },
    note,
    emptyMessage: null,
  };
}

interface HorizonEntry {
  horizon: string;
  metric: string;
  wflowId: string | null;
  value: number;
}

function horizonEntries(rows: PayloadRow[]): HorizonEntry[] {
  const out: HorizonEntry[] = [];
  for (const r of rows) {
    if (r.horizon == null) continue;
    const horizon = String(r.horizon);
    if (typeof r.metric === 'string') {
      // Long format: one row per (horizon, metric, workflow).
      if (isFiniteNumber(r.value)) {
        out.push({
          horizon,
          metric: r.metric,
          wflowId: r.wflow_id != null ? String(r.wflow_id) : null,
          value: r.value,
        });
      }
      continue;
    }
    // Wide format: metric columns next to the horizon (n_folds is a count).
    for (const [key, value] of Object.entries(r)) {
      if (key === 'horizon' || key === 'n_folds' || !isFiniteNumber(value)) continue;
      out.push({ horizon, metric: key, wflowId: null, value });
    }
  }
  return out;
}

function horizonComparison(rows: PayloadRow[], opts: BacktestFigureOptions): BacktestFigure {
  const entries = horizonEntries(rows);
  const { metric, note } = chooseMetric(Array.from(new Set(entries.map((e) => e.metric))), opts.metric);
  if (!metric) return empty('No per-horizon metrics were recorded for this backtest.');
  const chosen = entries.filter((e) => e.metric === metric);
  const order = sortHorizons(chosen.map((e) => e.horizon));
  const workflows = Array.from(new Set(chosen.map((e) => e.wflowId ?? '')));
  const traces: Plotly.Data[] = workflows.map((wf, idx) => {
    const byHorizon = new Map(
      chosen.filter((e) => (e.wflowId ?? '') === wf).map((e) => [e.horizon, e.value]),
    );
    const xs = order.filter((h) => byHorizon.has(h));
    return {
      type: 'scatter',
      mode: 'lines+markers',
      name: wf || metricLabel(metric),
      x: xs,
      y: xs.map((h) => byHorizon.get(h) as number),
      line: { color: opts.colors[idx % opts.colors.length] },
      hovertemplate: `%{x}<br>${metricLabel(metric)}: %{y:.4f}<extra>${wf || ''}</extra>`,
    };
  });
  return {
    traces,
    layout: {
      xaxis: {
        title: { text: 'Forecast horizon' },
        type: 'category',
        categoryorder: 'array',
        categoryarray: order,
        automargin: true,
      },
      // One workflow needs no legend (its name is in the hover); a legend
      // under the angled horizon labels would crowd the axis title on a phone.
      yaxis: { title: { text: metricLabel(metric) }, automargin: true },
      showlegend: workflows.length > 1,
      legend: { orientation: 'h', yanchor: 'top', y: -0.35 },
    },
    note,
    emptyMessage: null,
  };
}

function vintageDrift(rows: PayloadRow[], opts: BacktestFigureOptions): BacktestFigure {
  const points = rows
    .filter((r) => r.vintage != null && isFiniteNumber(r.metric_value))
    .slice()
    .sort((a, b) => String(a.vintage).localeCompare(String(b.vintage)));
  if (points.length === 0) return empty('No vintage drift was recorded for this backtest.');
  const x = points.map((r) => dateOnly(r.vintage));
  return {
    traces: [
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Fold RMSE',
        x,
        y: points.map((r) => r.metric_value as number),
        line: { color: opts.colors[0] },
        hovertemplate: '%{x}<br>RMSE: %{y:.4f}<extra></extra>',
      },
      {
        type: 'bar',
        name: 'Change from first vintage (%)',
        x,
        y: points.map((r) => (isFiniteNumber(r.drift_pct) ? r.drift_pct : 0)),
        yaxis: 'y2',
        opacity: 0.45,
        marker: { color: opts.colors[1 % opts.colors.length] },
        hovertemplate: '%{x}<br>Change: %{y:.1f}%<extra></extra>',
      },
    ],
    layout: {
      xaxis: { title: { text: 'Forecast date (vintage)' }, type: 'date', automargin: true },
      yaxis: { title: { text: 'RMSE' }, automargin: true },
      yaxis2: {
        title: { text: 'Change (%)' },
        overlaying: 'y',
        side: 'right',
        showgrid: false,
        zeroline: true,
        // Keep 0% (the first vintage) on the axis so each bar starts from it,
        // with round tick values rather than ticks synced to the RMSE grid.
        rangemode: 'tozero',
        tickmode: 'auto',
        automargin: true,
      },
      showlegend: true,
      legend: { orientation: 'h', y: -0.3 },
    },
    note: null,
    emptyMessage: null,
  };
}

function revisionImpact(rows: PayloadRow[], opts: BacktestFigureOptions): BacktestFigure {
  const features = rows
    .filter((r) => r.feature != null && isFiniteNumber(r.revision_magnitude))
    .slice()
    // Largest at the top of a horizontal bar chart (Plotly draws y bottom-up).
    .sort((a, b) => (a.revision_magnitude as number) - (b.revision_magnitude as number));
  if (features.length === 0) {
    return empty('No revision history was found in the vintage data.');
  }
  const allZero = features.every(
    (r) => r.revision_magnitude === 0 && (!isFiniteNumber(r.max_revision) || r.max_revision === 0),
  );
  if (allZero) {
    return empty(
      'No column was revised: each date has a single published value in the vintage data, so there is no revision to measure.',
    );
  }
  const names = features.map((r) => String(r.feature));
  return {
    traces: [
      {
        type: 'bar',
        orientation: 'h',
        name: 'Mean |revision|',
        y: names,
        x: features.map((r) => r.revision_magnitude as number),
        marker: { color: opts.colors[0] },
        hovertemplate: '%{y}<br>Mean |revision|: %{x:.4f}<extra></extra>',
      },
      {
        type: 'bar',
        orientation: 'h',
        name: 'Largest |revision|',
        y: names,
        x: features.map((r) => (isFiniteNumber(r.max_revision) ? r.max_revision : 0)),
        marker: { color: opts.colors[1 % opts.colors.length] },
        hovertemplate: '%{y}<br>Largest |revision|: %{x:.4f}<extra></extra>',
      },
    ],
    layout: {
      barmode: 'group',
      // Two short lines: the title is centred on the plot area, which the
      // feature labels leave narrow on a phone, so one long line ran past the
      // right edge of a 390px screen.
      xaxis: { title: { text: 'Revision size<br>(final − first release)' }, automargin: true },
      yaxis: { type: 'category', automargin: true },
      showlegend: true,
      // Below the two-line axis title, not on it.
      legend: { orientation: 'h', y: -0.42, yanchor: 'top' },
    },
    note: null,
    emptyMessage: null,
  };
}

export function buildBacktestFigure(
  plotType: BacktestPlotType,
  rows: PayloadRow[],
  opts: BacktestFigureOptions,
): BacktestFigure {
  switch (plotType) {
    case 'accuracy_over_time':
      return accuracyOverTime(rows, opts);
    case 'horizon_comparison':
      return horizonComparison(rows, opts);
    case 'vintage_drift':
      return vintageDrift(rows, opts);
    case 'revision_impact':
      return revisionImpact(rows, opts);
  }
}
