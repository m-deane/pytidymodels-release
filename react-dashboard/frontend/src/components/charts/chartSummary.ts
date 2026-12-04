/**
 * chartSummary — small helpers that build the `.sr-only` prose summary consumed
 * by `<ChartFigure summary>` (roadmap Phase 4 #3, doc 04 §1.8).
 *
 * The summaries are generated from the same data a chart already has, so a
 * non-sighted analyst gets the key facts (series, point counts, value ranges)
 * a sighted user reads off the figure.
 */
import type { OutputRow } from '../../types/modelResults';
import { outputDay } from '../../utils/outputDates';

const fmt = (v: number): string => {
  if (!isFinite(v)) return 'n/a';
  const abs = Math.abs(v);
  if (abs !== 0 && (abs < 0.01 || abs >= 1e6)) return v.toExponential(2);
  return Number(v.toFixed(abs >= 100 ? 1 : 3)).toString();
};

/** Numeric range across finite values, or null when none. */
function range(values: number[]): { min: number; max: number } | null {
  const finite = values.filter((v) => typeof v === 'number' && isFinite(v));
  if (finite.length === 0) return null;
  return { min: Math.min(...finite), max: Math.max(...finite) };
}

/**
 * Summary for a forecast-vs-actuals / residuals chart built from output rows.
 */
export function forecastSummary(
  outputs: OutputRow[],
  opts: { models?: string[]; showResiduals?: boolean } = {}
): string {
  if (!outputs || outputs.length === 0) return 'No data available.';
  const models =
    opts.models && opts.models.length > 0
      ? opts.models
      : [...new Set(outputs.map((o) => o.model_id))];
  const points = outputs.length;
  const dated = outputs.filter((o) => o.date != null);
  let datePart = '';
  if (dated.length > 0) {
    const days = dated
      .map((o) => outputDay(o.date))
      .filter((d): d is string => d !== null)
      .sort();
    if (days.length > 0) {
      const start = days[0];
      const end = days[days.length - 1];
      datePart = ` from ${start} to ${end}`;
    }
  }
  const actualRange = range(outputs.map((o) => o.actuals as number));
  const seriesLabel = opts.showResiduals ? 'residual series' : 'fitted series';
  const valueRange = opts.showResiduals
    ? range(outputs.map((o) => o.residuals as number))
    : actualRange;
  const rangePart = valueRange
    ? `, values ${fmt(valueRange.min)} to ${fmt(valueRange.max)}`
    : '';
  // "series" is its own plural.
  return `${opts.showResiduals ? 'Residuals' : 'Forecast vs actual'} for ${models.length} ${seriesLabel} over ${points} points${datePart}${rangePart}.`;
}

/**
 * Generic series summary: "<n> series, <count> points, values <min> to <max>".
 */
export function seriesSummary(
  seriesNames: string[],
  values: number[],
  opts: { unitLabel?: string } = {}
): string {
  const r = range(values);
  const unit = opts.unitLabel ? ` ${opts.unitLabel}` : '';
  const rangePart = r ? `, values ${fmt(r.min)} to ${fmt(r.max)}${unit}` : '';
  const count = values.length;
  return `${seriesNames.length} series across ${count} points${rangePart}.`;
}

/**
 * Summary for a single distribution (histogram / box / violin / density).
 */
export function distributionSummary(label: string, values: number[]): string {
  const finite = values.filter((v) => typeof v === 'number' && isFinite(v));
  if (finite.length === 0) return `${label}: no data.`;
  const sorted = [...finite].sort((a, b) => a - b);
  const n = sorted.length;
  const mean = finite.reduce((s, v) => s + v, 0) / n;
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  return `${label}: ${n} values, range ${fmt(sorted[0])} to ${fmt(
    sorted[n - 1]
  )}, mean ${fmt(mean)}, median ${fmt(median)}.`;
}

export const __testables = { fmt, range };
