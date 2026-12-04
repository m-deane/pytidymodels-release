/**
 * The one default ranking rule of the dashboard.
 *
 * A model's rank score is the equal-weight mean of its normalised ranks on
 * RMSE, MAE and MAPE (all lower is better), read from the test rows. When no
 * model has a holdout value for any of the three, the rule reads the
 * cross-validation means instead, then the training values, and the basis
 * says which rows were used.
 *
 * - On each metric, models are ranked among the models that have a value for
 *   it (1 = best); equal values share the average of their ranks. The rank is
 *   scaled to 0 (best) .. 1 (worst): (rank - 1) / (n - 1), and 0 when only one
 *   model has the metric.
 * - A model is never ranked on a metric it lacks: its score is the mean over
 *   the metrics it has. A model with none of the three has no score, gets
 *   rank 0 and is listed last.
 * - Equal scores are ordered by the number of metrics scored (more first),
 *   then the lower RMSE on the same rows, then the model id, then the group,
 *   so the order never depends on input order.
 *
 * Residual diagnostics (Durbin-Watson, coefficient p-values) never take part:
 * they describe the residuals, not the accuracy. The podium, Summary
 * Statistics, the leaderboard's default and the What-If / Optimise default
 * model all come from `rankModelsComposite`.
 */

import type { ModelStats, RankedModel } from '../types/modelResults';
import { AVAILABLE_METRICS, type MetricName } from './metricCalculations';

export type RankingSplit = 'test' | 'cv' | 'train';

/** The metrics the default rank averages, each with weight 1. */
export const COMPOSITE_RANK_METRICS: readonly MetricName[] = ['rmse', 'mae', 'mape'];

/** Prefix of the `rank_metric` a composite-ranked row carries (`composite_test`, ...). */
const COMPOSITE_KEY_PREFIX = 'composite_';

export interface RankingBasis {
  /** Metrics averaged, in display order. */
  metrics: readonly MetricName[];
  /** Rows the metric values are read from. */
  split: RankingSplit;
  /** What a ranked row carries in `rank_metric`, for example `composite_test`. */
  key: string;
  /** The ModelStats fields averaged, for example `test_rmse`, `test_mae`, `test_mape`. */
  columns: string[];
  /** The rank score is lower-is-better (0 = best on every metric). */
  lowerIsBetter: true;
  /** "Rank score (test rows)". */
  label: string;
  /** "Rank: mean of RMSE, MAE, MAPE ranks, equal weights, test rows". */
  caption: string;
  /**
   * Sentences for the reader when the basis is not the one they would expect:
   * the rows fell back to CV or train, or some model lacks one of the
   * metrics. Null when every scored model has all three on test rows.
   */
  note: string | null;
}

const SPLIT_ROWS: Record<RankingSplit, string> = {
  test: 'test rows',
  cv: 'cross-validation means',
  train: 'training rows',
};

function metricShortLabel(metric: MetricName): string {
  return AVAILABLE_METRICS[metric]?.name ?? metric.toUpperCase();
}

function listMetrics(metrics: readonly MetricName[]): string {
  return metrics.map(metricShortLabel).join(', ');
}

function isReal(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isHoldout(provenance: unknown): boolean {
  return provenance === 'holdout' || provenance === 'recomputed_holdout';
}

/** The value of `metric` a model is ranked on under `split`, or null when it has none. */
function metricValue(stats: ModelStats, metric: MetricName, split: RankingSplit): number | null {
  const record = stats as unknown as Record<string, unknown>;
  const value = record[`${split}_${metric}`];
  if (!isReal(value)) return null;
  // A test value counts only when it was scored on held-out rows.
  if (split === 'test' && !isHoldout(record[`test_${metric}_provenance`])) return null;
  return value;
}

function modelLabel(stats: ModelStats): string {
  return stats.group ? `${stats.model_id} (${stats.group})` : stats.model_id;
}

function basisFor(split: RankingSplit, metrics: readonly MetricName[], note: string | null): RankingBasis {
  const rows = SPLIT_ROWS[split];
  return {
    metrics,
    split,
    key: `${COMPOSITE_KEY_PREFIX}${split}`,
    columns: metrics.map((m) => `${split}_${m}`),
    lowerIsBetter: true,
    label: `Rank score (${rows})`,
    caption: `Rank: mean of ${listMetrics(metrics)} ranks, equal weights, ${rows}`,
    note,
  };
}

/**
 * Decide which rows the models are ranked on: the first of test, CV, train
 * on which at least one model has at least one of the three metrics. The
 * note names any model that is scored on fewer than all three.
 */
export function resolveRankingBasis(modelStats: ModelStats[]): RankingBasis {
  const split: RankingSplit =
    (['test', 'cv', 'train'] as const).find((s) =>
      modelStats.some((m) =>
        COMPOSITE_RANK_METRICS.some((metric) => metricValue(m, metric, s) !== null),
      ),
    ) ?? 'test';
  // A metric no model has on these rows takes no part (and is not named in the caption).
  const present = COMPOSITE_RANK_METRICS.filter((metric) =>
    modelStats.some((m) => metricValue(m, metric, split) !== null),
  );
  const metrics = present.length > 0 ? present : COMPOSITE_RANK_METRICS;

  const notes: string[] = [];
  if (split === 'cv') {
    notes.push('No model has a holdout score for these metrics, so the rank uses the cross-validation means.');
  } else if (split === 'train') {
    notes.push(
      'No model has a holdout or cross-validation score for these metrics, so the rank uses the training scores, which favour models that overfit.',
    );
  }
  const absent = COMPOSITE_RANK_METRICS.filter((metric) => !metrics.includes(metric));
  if (present.length > 0 && absent.length > 0) {
    notes.push(`No model has ${listMetrics(absent)} on these rows, so it takes no part.`);
  }

  const partial: string[] = [];
  for (const stats of modelStats) {
    const missing = metrics.filter((metric) => metricValue(stats, metric, split) === null);
    if (missing.length === 0 || missing.length === metrics.length) continue;
    const used = metrics.filter((metric) => !missing.includes(metric));
    partial.push(`${modelLabel(stats)} has no ${listMetrics(missing)}, so its score averages ${listMetrics(used)} only`);
  }
  if (partial.length > 0) {
    notes.push(`${partial.join('; ')}.`);
  }

  return basisFor(split, metrics, notes.length > 0 ? notes.join(' ') : null);
}

/** Rebuild the basis a ranked row carries (`rank_metric`), for labelling. */
export function rankingBasisFromKey(
  key: string | undefined | null,
  metricsUsed?: readonly string[],
): RankingBasis | null {
  if (!key || !key.startsWith(COMPOSITE_KEY_PREFIX)) return null;
  const split = key.slice(COMPOSITE_KEY_PREFIX.length);
  if (split !== 'test' && split !== 'cv' && split !== 'train') return null;
  // The metrics the rows were scored on, when known; otherwise all three.
  const used = metricsUsed
    ? COMPOSITE_RANK_METRICS.filter((m) => metricsUsed.includes(`${split}_${m}`))
    : [];
  return basisFor(split, used.length > 0 ? used : COMPOSITE_RANK_METRICS, null);
}

/** Normalised rank (0 best .. 1 worst) of each value; equal values share the average rank. */
function normalisedRanks(values: number[]): number[] {
  const n = values.length;
  if (n === 1) return [0];
  const order = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const out = new Array<number>(n);
  let start = 0;
  while (start < n) {
    let end = start;
    while (end + 1 < n && order[end + 1].v === order[start].v) end += 1;
    // 1-based ranks start+1 .. end+1 share their mean.
    const rank = (start + end) / 2 + 1;
    for (let k = start; k <= end; k += 1) out[order[k].i] = (rank - 1) / (n - 1);
    start = end + 1;
  }
  return out;
}

/** Scores of one set of rows ranked together. */
function scoreRows(rows: ModelStats[], basis: RankingBasis): RankedModel[] {
  const sums = new Array<number>(rows.length).fill(0);
  const used: MetricName[][] = rows.map(() => []);
  for (const metric of basis.metrics) {
    const holders: number[] = [];
    const values: number[] = [];
    rows.forEach((stats, i) => {
      const value = metricValue(stats, metric, basis.split);
      if (value !== null) {
        holders.push(i);
        values.push(value);
      }
    });
    if (holders.length === 0) continue;
    const ranks = normalisedRanks(values);
    holders.forEach((rowIndex, k) => {
      sums[rowIndex] += ranks[k];
      used[rowIndex].push(metric);
    });
  }
  return rows.map((stats, i) => ({
    ...stats,
    rank_score: used[i].length > 0 ? sums[i] / used[i].length : Number.NaN,
    rank_metric: basis.key,
    rank_metrics_used: used[i].map((metric) => `${basis.split}_${metric}`),
    rank: 0,
  }));
}

function compareRanked(basis: RankingBasis) {
  return (a: RankedModel, b: RankedModel): number => {
    if (a.rank_score !== b.rank_score) return a.rank_score - b.rank_score;
    const usedA = a.rank_metrics_used?.length ?? 0;
    const usedB = b.rank_metrics_used?.length ?? 0;
    if (usedA !== usedB) return usedB - usedA;
    const rmseA = metricValue(a, 'rmse', basis.split);
    const rmseB = metricValue(b, 'rmse', basis.split);
    if (rmseA !== rmseB) {
      if (rmseA === null) return 1;
      if (rmseB === null) return -1;
      return rmseA - rmseB;
    }
    const byId = a.model_id.localeCompare(b.model_id);
    if (byId !== 0) return byId;
    return (a.group ?? '').localeCompare(b.group ?? '');
  };
}

function rankSet(rows: ModelStats[], basis: RankingBasis): RankedModel[] {
  const scored = scoreRows(rows, basis);
  const ranked = scored.filter((m) => Number.isFinite(m.rank_score)).sort(compareRanked(basis));
  const unranked = scored
    .filter((m) => !Number.isFinite(m.rank_score))
    .sort((a, b) => a.model_id.localeCompare(b.model_id) || (a.group ?? '').localeCompare(b.group ?? ''));
  ranked.forEach((m, i) => {
    m.rank = i + 1;
  });
  return [...ranked, ...unranked];
}

export interface CompositeRankOptions {
  /**
   * Rank each group's rows among themselves (the leaderboard: series on
   * different scales are not compared). Rows are then listed group by group,
   * best first in each. Off by default: Model Comparison ranks every row in
   * view together.
   */
  withinGroups?: boolean;
}

/**
 * Rank models on the composite basis. `rank_score` is the model's mean
 * normalised rank (NaN when it has none of the metrics, rank 0, listed last);
 * `rank_metrics_used` names the fields it was averaged over.
 */
export function rankModelsComposite(
  modelStats: ModelStats[],
  options: CompositeRankOptions = {},
): { ranked: RankedModel[]; basis: RankingBasis } {
  const basis = resolveRankingBasis(modelStats);
  if (!options.withinGroups) return { ranked: rankSet(modelStats, basis), basis };

  const groupOf = (m: ModelStats) => m.group ?? '';
  const groups = Array.from(new Set(modelStats.map(groupOf))).sort((a, b) => a.localeCompare(b));
  if (groups.length <= 1) return { ranked: rankSet(modelStats, basis), basis };
  const ranked: RankedModel[] = [];
  const unranked: RankedModel[] = [];
  for (const g of groups) {
    for (const m of rankSet(modelStats.filter((s) => groupOf(s) === g), basis)) {
      (m.rank > 0 ? ranked : unranked).push(m);
    }
  }
  return { ranked: [...ranked, ...unranked], basis };
}

/** The sentence shown above the podium: what the ranks count and how. */
export function describeRankingBasis(basis: RankingBasis): string {
  const metrics = listMetrics(basis.metrics);
  const lead =
    `${basis.caption} (lower is better). On each of ${metrics}, models are ranked among those that have it ` +
    '(equal values share the average rank) and the rank is scaled from 0 (best) to 1 (worst); ' +
    'a model is never ranked on a metric it lacks, and its score averages the metrics it has. ' +
    'Equal scores go to the model scored on more metrics, then the lower RMSE, then the model name.';
  return basis.note ? `${lead} ${basis.note}` : lead;
}
