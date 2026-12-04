/**
 * Backtest tab: column choices and the Summary Metrics rows.
 *
 * The tab runs a vintage backtest, which needs an as-of column (when each
 * value was published) beside the observation date. A dataset without one
 * cannot be backtested here, so the run is held back with a sentence that
 * says why instead of being sent and failing.
 */

import type { BacktestListRow, BacktestMetrics } from '../../types';
import { metricLabel } from './backtestPlots';

export const NO_AS_OF_COLUMN_MESSAGE =
  'This dataset has no as-of column. Vintage backtesting needs one row per observation date and release date.';

interface ColumnChoice {
  name: string;
  dtype?: string;
}

/**
 * The vintage column the tab starts on: the Data tab's as-of column. Empty
 * when none is set; the observation date is never offered in its place.
 */
export function initialVintageColumn(asOfColumn: string | null | undefined): string {
  return asOfColumn?.trim() || '';
}

/** Why Run is held back, as a sentence for the user; null when it can run. */
export function backtestBlocker(input: {
  vintageCol: string;
  dateCol: string;
  /** True when the dataset's columns are listed, so the user can pick one. */
  canChooseColumn: boolean;
}): string | null {
  const vintage = input.vintageCol.trim();
  const date = input.dateCol.trim();
  if (!vintage) {
    return input.canChooseColumn
      ? `${NO_AS_OF_COLUMN_MESSAGE} If the dataset has a release-date column, choose it as the vintage column.`
      : `${NO_AS_OF_COLUMN_MESSAGE} Set the as-of column on the Data tab, then run the backtest.`;
  }
  if (!date) return 'Choose the observation date column, then run the backtest.';
  if (vintage === date) {
    return `The vintage column and the observation date column are both "${date}". ${NO_AS_OF_COLUMN_MESSAGE} Choose a different vintage column.`;
  }
  return null;
}

/** Column options for a select, date-like columns first. */
export function columnOptions(columns: readonly ColumnChoice[]): Array<{ value: string; label: string }> {
  const dateLike = (c: ColumnChoice) =>
    (c.dtype ?? '').startsWith('datetime') || /date|time/i.test(c.name);
  return [...columns.filter(dateLike), ...columns.filter((c) => !dateLike(c))].map((c) => ({
    value: c.name,
    label: c.name,
  }));
}

/** Spread of a metric across folds relative to its level. */
export type CvTone = 'stable' | 'moderate' | 'unstable';

/** At or below 0.15 the folds agree; above 0.30 they do not. */
export function cvTone(cv: number | null | undefined): CvTone | null {
  if (typeof cv !== 'number' || !Number.isFinite(cv)) return null;
  if (cv > 0.3) return 'unstable';
  if (cv > 0.15) return 'moderate';
  return 'stable';
}

export interface SummaryMetricRow {
  metric: string;
  /** Display name: "RMSE", "R²". */
  label: string;
  average: number | null;
  /** Standard deviation of the fold values, in the metric's own units. */
  std: number | null;
  /** std / |mean| as the server computed it; null where it is not defined. */
  cv: number | null;
  tone: CvTone | null;
}

const finiteOrNull = (v: unknown): number | null =>
  typeof v === 'number' && Number.isFinite(v) ? v : null;

/** One row per metric of the backtest's Summary Metrics table. */
export function summaryMetricRows(metrics: BacktestMetrics): SummaryMetricRow[] {
  return Object.entries(metrics.average_metrics ?? {}).map(([metric, average]) => {
    const cv = finiteOrNull(metrics.metric_cv?.[metric]);
    return {
      metric,
      label: metricLabel(metric),
      average: finiteOrNull(average),
      std: finiteOrNull(metrics.metric_stability?.[metric]),
      cv,
      tone: cvTone(cv),
    };
  });
}

/**
 * The models a backtest can be run on: the run's workflows in run order, each
 * once. Per-group fits of a nested run (ids holding "__") are left out: a
 * vintage backtest runs on one series.
 */
export function backtestModelOptions(
  stats: ReadonlyArray<{ wflow_id?: string | null }> | null | undefined,
): Array<{ value: string; label: string }> {
  const seen = new Set<string>();
  for (const row of stats ?? []) {
    const id = row.wflow_id;
    if (typeof id === 'string' && id.length > 0 && !id.includes('__')) seen.add(id);
  }
  return Array.from(seen, (id) => ({ value: id, label: id }));
}

/**
 * The backtest a returning user is shown: the most recently created one that
 * finished. Split previews and running or failed backtests are passed over.
 */
export function lastFinishedBacktest(
  rows: readonly BacktestListRow[] | null | undefined,
): BacktestListRow | null {
  const finished = (rows ?? []).filter(
    (row) => row.status === 'completed' && (row.type ?? 'backtest_run') === 'backtest_run',
  );
  if (finished.length === 0) return null;
  return finished.reduce((latest, row) =>
    String(row.created_at) > String(latest.created_at) ? row : latest,
  );
}

/** A card heading that names the workflow it is about: "Drift Summary: wf". */
export function headingForModel(title: string, wflowId: string | null | undefined): string {
  const name = wflowId?.trim();
  return name ? `${title}: ${name}` : title;
}

/** "2026-12-03 14:05" from a stored UTC timestamp; the text as stored when it is not one. */
export function storedBacktestTime(timestamp: string | null | undefined): string {
  const text = (timestamp ?? '').trim();
  const match = /^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/.exec(text);
  return match ? `${match[1]} ${match[2]} UTC` : text;
}
