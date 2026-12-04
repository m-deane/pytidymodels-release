/**
 * Text and figure for the Backtest tab's drift summary, built from
 * `GET /backtest/drift-analysis/{id}` (`react-dashboard/backend/api/routes/backtest.py`):
 *
 * - `degradation`: the library's recent-window check. A workflow's mean RMSE
 *   over its last `window` vintages against its mean over the earlier ones;
 *   flagged when it is more than `threshold_pct` percent worse.
 * - `vintage_drift`: each workflow's fold RMSE per vintage.
 * - `revision_impact`: how far published values were revised.
 *
 * Nothing is computed here beyond formatting what the response holds.
 */

import type { DriftAnalysis, DriftDegradation, VintageDriftPoint } from '../../types';

export type DriftTone = 'ok' | 'warn' | 'neutral';

export interface DriftVerdict {
  tone: DriftTone;
  headline: string;
  detail: string;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function fmt(value: number): string {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-3)) return value.toExponential(2);
  return value.toFixed(abs >= 100 ? 1 : 3);
}

/** `"2020-12-01 00:00:00"` -> `"2020-12-01"`; other values pass through. */
function dateOnly(v: string): string {
  return /^\d{4}-\d{2}-\d{2}[ T]00:00:00/.test(v) ? v.slice(0, 10) : v;
}

export function scoredVintagePoints(drift: DriftAnalysis): VintageDriftPoint[] {
  return (drift.vintage_drift ?? []).filter((p) => p.vintage != null && isFiniteNumber(p.metric_value));
}

/** Vintages with a fold RMSE, counted for the workflow that has the most. */
export function vintageCount(drift: DriftAnalysis): number {
  const counts = new Map<string, number>();
  for (const p of scoredVintagePoints(drift)) {
    counts.set(p.wflow_id, (counts.get(p.wflow_id) ?? 0) + 1);
  }
  return Math.max(0, ...counts.values());
}

function thresholdLabel(d: DriftDegradation): string {
  return `more than ${d.threshold_pct}% worse`;
}

/** The one-glance answer: did the recent vintages get worse than the earlier ones? */
export function driftVerdict(drift: DriftAnalysis): DriftVerdict {
  const d = drift.degradation;
  const n = vintageCount(drift);
  if (!d) {
    return {
      tone: 'neutral',
      headline: 'Recent-window check not available',
      detail: 'The backend could not compare the recent vintages with the earlier ones for this backtest.',
    };
  }
  if (d.n_workflows_compared === 0 || !isFiniteNumber(d.degradation_pct)) {
    return {
      tone: 'neutral',
      headline: 'Too few vintages for the recent-window check',
      detail:
        `The check compares the mean RMSE of the last ${d.window} vintages with the earlier ones, ` +
        `so it needs at least ${d.window + 1} vintages and this backtest has ${n}. ` +
        'Raise N Vintages or shorten the Horizon, then run the backtest again.',
    };
  }
  const pct = d.degradation_pct;
  const size = `${Math.abs(pct).toFixed(1)}%`;
  const direction = pct > 0 ? 'worse' : pct < 0 ? 'better' : 'the same';
  const averages =
    isFiniteNumber(d.recent_avg) && isFiniteNumber(d.historical_avg)
      ? ` (recent ${fmt(d.recent_avg)}, earlier ${fmt(d.historical_avg)})`
      : '';
  const change =
    pct === 0
      ? `RMSE over the last ${d.window} vintages is the same as over the earlier ones${averages}.`
      : `RMSE over the last ${d.window} vintages is ${size} ${direction} than over the earlier ones${averages}.`;
  const flagged = d.has_degradation
    ? ` Flagged: ${d.affected_workflows.join(', ')} is ${thresholdLabel(d)}.`
    : ` Not flagged: the flag is raised when a workflow is ${thresholdLabel(d)}.`;
  return {
    tone: d.has_degradation ? 'warn' : 'ok',
    headline: d.has_degradation ? 'Recent vintages are less accurate' : 'No degradation flagged',
    detail: `${change}${flagged} Trend across all vintages: ${d.trend}.`,
  };
}

/** Revision sizes of the vintage table, or null when the response has none. */
export function revisionLine(drift: DriftAnalysis): string | null {
  const r = drift.revision_impact;
  if (!r || !isFiniteNumber(r.avg_revision_magnitude) || !isFiniteNumber(r.max_revision_magnitude)) {
    return null;
  }
  const pct = isFiniteNumber(r.avg_revision_pct) ? ` (${r.avg_revision_pct.toFixed(1)}% on average)` : '';
  return (
    `Data revisions: mean absolute revision ${fmt(r.avg_revision_magnitude)}${pct}, ` +
    `largest ${fmt(r.max_revision_magnitude)}, over ${r.n_observations} revised values.`
  );
}

export interface DriftFigure {
  traces: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
}

/**
 * Fold RMSE per vintage, one line per workflow. With one workflow that the
 * recent-window check compared, its two averages are drawn as level lines
 * over the vintages each one covers, so the chart shows what the verdict says.
 */
export function buildDriftFigure(drift: DriftAnalysis, colors: readonly string[]): DriftFigure | null {
  const points = scoredVintagePoints(drift);
  if (points.length === 0) return null;
  const workflows = Array.from(new Set(points.map((p) => p.wflow_id)));
  const traces: Plotly.Data[] = [];
  const series = new Map<string, VintageDriftPoint[]>();
  workflows.forEach((wf, idx) => {
    const rows = points
      .filter((p) => p.wflow_id === wf)
      .slice()
      .sort((a, b) => a.vintage.localeCompare(b.vintage));
    series.set(wf, rows);
    traces.push({
      type: 'scatter',
      mode: 'lines+markers',
      name: workflows.length > 1 ? wf : 'Fold RMSE',
      x: rows.map((p) => dateOnly(p.vintage)),
      y: rows.map((p) => p.metric_value as number),
      line: { color: colors[idx % colors.length] },
      hovertemplate: `%{x}<br>RMSE: %{y:.4f}<extra>${workflows.length > 1 ? wf : ''}</extra>`,
    });
  });

  const d = drift.degradation;
  const detail = workflows.length === 1 ? d?.details.find((x) => x.wflow_id === workflows[0]) : undefined;
  const rows = series.get(workflows[0]) ?? [];
  if (d && detail && rows.length > d.window) {
    const earlier = rows.slice(0, rows.length - d.window);
    const recent = rows.slice(rows.length - d.window);
    const level = (name: string, span: VintageDriftPoint[], value: number | null, color: string): void => {
      if (!isFiniteNumber(value) || span.length === 0) return;
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name,
        x: [dateOnly(span[0].vintage), dateOnly(span[span.length - 1].vintage)],
        y: [value, value],
        line: { color, dash: 'dash', width: 2 },
        hovertemplate: `${name}: %{y:.4f}<extra></extra>`,
      });
    };
    level('Earlier average', earlier, detail.historical_avg, colors[1 % colors.length]);
    level(`Last ${d.window} average`, recent, detail.recent_avg, colors[2 % colors.length]);
  }

  return {
    traces,
    layout: {
      xaxis: { title: { text: 'Forecast date (vintage)' }, type: 'date', automargin: true },
      yaxis: { title: { text: 'RMSE' }, automargin: true, rangemode: 'tozero' },
      showlegend: traces.length > 1,
      // Below the axis title, not on it: on a phone the plot area is short and
      // the three entries stack.
      legend: { orientation: 'h', yanchor: 'top', y: -0.5 },
    },
  };
}
