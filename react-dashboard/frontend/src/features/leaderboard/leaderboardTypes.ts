/**
 * Interactive Model Leaderboard — shared types.
 *
 * SCAFFOLD (roadmap XL · Product): a typed, sortable/filterable table over real
 * model results with drill-down. These types are deliberately derived from the
 * existing `ModelStats` shape (see `types/modelResults.ts`) so the leaderboard
 * consumes the SAME real, backend-sourced aggregation that the rest of the
 * dashboard uses (loaded via `useResultsStore` from `/results/{job_id}`).
 *
 * No data is fabricated here — when no results are loaded the leaderboard
 * renders an empty state rather than inventing rows.
 */

import type { LeaderboardRowDTO, ModelStats } from '../../types/modelResults';
import { rankModelsComposite } from '../../utils/modelRanking';

/** Metric keys the leaderboard can sort/rank on (subset of ModelStats). */
export type LeaderboardMetricKey =
  | 'rank_composite'
  | 'test_rmse'
  | 'test_mae'
  | 'test_mape'
  | 'test_smape'
  | 'test_rsq'
  | 'cv_rmse'
  | 'cv_rsq'
  | 'aic'
  | 'bic';

export interface LeaderboardMetricDescriptor {
  key: LeaderboardMetricKey;
  label: string;
  /** 'asc' = lower is better (errors); 'desc' = higher is better (R²). */
  betterDirection: 'asc' | 'desc';
}

/**
 * The canonical metrics offered in the leaderboard, with the direction that
 * indicates "better" so the rank column can be computed correctly.
 */
export const LEADERBOARD_METRICS: LeaderboardMetricDescriptor[] = [
  // The default: the dashboard's shared rank (mean of RMSE, MAE, MAPE ranks).
  { key: 'rank_composite', label: 'Rank score', betterDirection: 'asc' },
  { key: 'test_rmse', label: 'Test RMSE', betterDirection: 'asc' },
  { key: 'test_mae', label: 'Test MAE', betterDirection: 'asc' },
  { key: 'test_mape', label: 'Test MAPE', betterDirection: 'asc' },
  { key: 'test_smape', label: 'Test SMAPE', betterDirection: 'asc' },
  { key: 'test_rsq', label: 'Test R²', betterDirection: 'desc' },
  { key: 'cv_rmse', label: 'CV RMSE', betterDirection: 'asc' },
  { key: 'cv_rsq', label: 'CV R²', betterDirection: 'desc' },
  { key: 'aic', label: 'AIC', betterDirection: 'asc' },
  { key: 'bic', label: 'BIC', betterDirection: 'asc' },
];

/**
 * The metric the leaderboard opens on: the rank score Model Comparison ranks
 * on (`rankModelsComposite`). The select can switch to a single metric.
 */
export const DEFAULT_LEADERBOARD_METRIC: LeaderboardMetricKey = 'rank_composite';

/** The metric the server leaderboard is asked for (its per-fold CV trend). */
export function serverLeaderboardMetric(metric: LeaderboardMetricKey): string {
  return metric === 'rank_composite' ? 'test_rmse' : metric;
}

/** A single leaderboard row: a model (optionally per-group) plus its rank. */
export interface LeaderboardRow {
  /**
   * 1-based rank on the active primary metric (only over rows with a real
   * value). When the rows span several groups, the rank counts within the
   * row's own group: series on different scales are not ranked together.
   */
  rank: number | null;
  model_id: string;
  model: string;
  wflow_id: string;
  group?: string;
  engine?: string;
  /** Value of the active primary metric for this row (or null when unavailable). */
  primaryValue: number | null;
  // Carried metrics for column display (all optional, may be undefined).
  test_rmse?: number | null;
  test_mae?: number | null;
  test_mape?: number | null;
  test_smape?: number | null;
  test_rsq?: number | null;
  cv_rmse?: number;
  cv_rsq?: number;
  aic?: number;
  bic?: number;
  n_obs_train?: number;
  n_obs_test?: number;
  // I9: genuine per-fold CV trajectory for an inline sparkline column. Populated
  // ONLY from the backend `GET /api/results/{job_id}/leaderboard` endpoint, which
  // returns real per-fold values (or null). It is `null` here until those server
  // trajectories are merged in via `mergeServerTrajectories`. A trajectory is
  // NEVER fabricated — when no real fold series exists the value stays null and
  // `cvTrajectoryStatus` stays 'pending'.
  cvTrajectory: number[] | null;
  /** 'per_fold' once a real server trajectory is attached; 'pending' otherwise. */
  cvTrajectoryStatus: 'per_fold' | 'pending';
  /** Base metric the trajectory represents (e.g. 'rmse'); null when pending. */
  cvTrajectoryMetric?: string | null;
  // E4 (2026-07-04): opt-in leaderboard scoring. Both are populated ONLY from
  // the server scoring endpoints (`applyScoring`); they stay undefined when the
  // control is off or the job predates the endpoints — never fabricated.
  /** Derringer-Suich desirability (0-1) from POST /results/{job}/desirability. */
  desirability?: number;
  /** NSGA-II Pareto rank (0 = non-dominated front) from GET …/pareto. */
  paretoRank?: number | null;
}

/**
 * Stable identity key for matching a client-built row to a server leaderboard
 * row: a model is identified by (model_id, group). Mirrors the backend, which
 * enumerates unique (model_id, group) identities.
 */
function rowIdentityKey(model_id: string, group: string | null | undefined): string {
  return `${model_id}::${group ?? ''}`;
}

/**
 * Overlay GENUINE per-fold CV trajectories from the backend leaderboard endpoint
 * onto client-built rows. Ranking, filtering and metric display remain entirely
 * client-side (and unit-tested via `buildLeaderboardRows`); the server's sole
 * unique contribution is the real per-fold series that the client cannot
 * reconstruct from summarized stats.
 *
 * HONESTY HOLD (I9): a row only gains a trajectory when the matching server row
 * reports `cvTrajectoryStatus === 'per_fold'` with a non-empty array. Anything
 * else (missing match, 'pending', null/empty array) leaves the row's trajectory
 * `null` and status 'pending'. No value is ever fabricated, averaged, or
 * interpolated on the client.
 */
export function mergeServerTrajectories(
  rows: LeaderboardRow[],
  serverRows: LeaderboardRowDTO[] | null | undefined
): LeaderboardRow[] {
  if (!serverRows || serverRows.length === 0) return rows;

  const byKey = new Map<string, LeaderboardRowDTO>();
  for (const sr of serverRows) {
    byKey.set(rowIdentityKey(sr.model_id, sr.group), sr);
  }

  return rows.map((r) => {
    const sr = byKey.get(rowIdentityKey(r.model_id, r.group));
    const hasRealTrajectory =
      sr != null &&
      sr.cvTrajectoryStatus === 'per_fold' &&
      Array.isArray(sr.cvTrajectory) &&
      sr.cvTrajectory.length > 0 &&
      sr.cvTrajectory.every((v) => typeof v === 'number' && Number.isFinite(v));

    // Merge engine from server row when the client row is missing it.
    // The backend /leaderboard endpoint now supplies the engine field from the
    // engine stat row so restored runs (where client modelStats.engine may be
    // undefined) can still display the Engine column.
    const mergedEngine = r.engine ?? (sr?.engine ?? undefined);

    if (!hasRealTrajectory) {
      // Still update engine even when trajectory is pending.
      return mergedEngine !== r.engine ? { ...r, engine: mergedEngine } : r;
    }
    return {
      ...r,
      engine: mergedEngine,
      cvTrajectory: sr!.cvTrajectory as number[],
      cvTrajectoryStatus: 'per_fold' as const,
      cvTrajectoryMetric: sr!.cvTrajectoryMetric ?? null,
    };
  });
}

/**
 * BR2: canonical ordered list of DataTable column keys the leaderboard renders.
 *
 * DataTable keys every header / filter / body cell by `String(column.key)`, so
 * the key set must be unique — two columns sharing a key (e.g. the old 'Model'
 * column and the action column both using 'model_id') produced React
 * duplicate-key warnings for every row. The component builds its `Column[]`
 * from these keys; `getLeaderboardColumnKeys` is the single source of truth so
 * a unit test can assert uniqueness without rendering React.
 *
 * `hasGroups` mirrors the component: the 'group' column only appears for
 * panel / nested results that actually carry a group. `hasDesirability` adds
 * the opt-in Derringer-Suich column (E4) right after the primary-metric column.
 *
 * The engine is shown under the model name, not in a column of its own. With
 * `opts.primaryMetric` the plain metric column that repeats the primary column
 * (RMSE when ranking on Test RMSE, ...) is left out, and `opts.hasCvTrend:
 * false` leaves out the CV trend column when no row has a per-fold series.
 */
export interface LeaderboardColumnOptions {
  primaryMetric?: LeaderboardMetricKey;
  hasCvTrend?: boolean;
}

const PLAIN_METRIC_COLUMNS = ['test_rmse', 'test_mae', 'test_rsq', 'cv_rmse'] as const;

export function getLeaderboardColumnKeys(
  hasGroups: boolean,
  hasDesirability = false,
  opts: LeaderboardColumnOptions = {},
): string[] {
  const { primaryMetric, hasCvTrend = true } = opts;
  return [
    'rank',
    'model_id', // the 'Model' column (engine underneath)
    ...(hasGroups ? ['group'] : []),
    'primaryValue',
    ...(hasDesirability ? ['desirability'] : []),
    ...PLAIN_METRIC_COLUMNS.filter((key) => key !== primaryMetric),
    ...(hasCvTrend ? ['cvTrajectory'] : []),
    'actions', // BR2: distinct from 'model_id' (was the bug)
  ];
}

/**
 * E4 (2026-07-04): overlay server-computed leaderboard scoring onto the
 * client-built rows. `applyScoring` attaches the Derringer-Suich desirability
 * and the NSGA-II Pareto rank by matching each row's (model_id | wflow_id, group)
 * identity to the corresponding server row. When `paretoFilter` is on it keeps
 * only the non-dominated front (pareto_rank === 0) whenever at least one row
 * matched a server row, even if none of the matched rows is on the front (a
 * group filter can leave only dominated rows, and showing them under "Pareto
 * front" would be wrong). It falls back to the unfiltered rows only when no row
 * matched at all, so an identity-key mismatch never blanks the table. Nothing
 * is fabricated: a row with no server match keeps its scores undefined.
 */
export interface ScoringRowLike {
  model_id?: string;
  wflow_id?: string;
  group?: string | null;
  /**
   * Split the scored metrics came from ('test' normally; 'train' when the job
   * has no test rows). Carried through so the UI can warn — an unlabelled
   * train-split score reads as a genuine test score.
   */
  split?: string;
}
export interface DesirabilityRowLike extends ScoringRowLike {
  desirability: number;
}
export interface ParetoRowLike extends ScoringRowLike {
  pareto_rank: number;
}
export interface ScoringOverlay {
  desirabilityRows?: DesirabilityRowLike[] | null;
  paretoRows?: ParetoRowLike[] | null;
  /** When true, filter down to the Pareto-optimal front. */
  paretoFilter?: boolean;
}

function scoringKeys(r: ScoringRowLike): string[] {
  const g = r.group ?? '';
  const keys: string[] = [];
  if (r.model_id) keys.push(`${r.model_id}::${g}`);
  if (r.wflow_id) keys.push(`${r.wflow_id}::${g}`);
  return keys;
}

export function applyScoring(
  rows: LeaderboardRow[],
  overlay: ScoringOverlay,
): LeaderboardRow[] {
  const { desirabilityRows, paretoRows, paretoFilter } = overlay;
  const hasDes = !!desirabilityRows && desirabilityRows.length > 0;
  const hasPareto = !!paretoRows && paretoRows.length > 0;
  if (!hasDes && !hasPareto) return rows;

  const desByKey = new Map<string, number>();
  for (const d of desirabilityRows ?? []) {
    for (const k of scoringKeys(d)) {
      if (!desByKey.has(k)) desByKey.set(k, d.desirability);
    }
  }
  const rankByKey = new Map<string, number>();
  for (const p of paretoRows ?? []) {
    for (const k of scoringKeys(p)) {
      if (!rankByKey.has(k)) rankByKey.set(k, p.pareto_rank);
    }
  }

  let out = rows.map((r) => {
    const candidates = scoringKeys(r);
    let desirability: number | undefined;
    let paretoRank: number | null | undefined;
    for (const k of candidates) {
      if (desirability === undefined && desByKey.has(k)) desirability = desByKey.get(k);
      if ((paretoRank === undefined || paretoRank === null) && rankByKey.has(k)) {
        paretoRank = rankByKey.get(k);
      }
    }
    return { ...r, desirability, paretoRank };
  });

  if (paretoFilter && hasPareto) {
    const anyMatched = out.some((r) => r.paretoRank != null);
    if (anyMatched) out = out.filter((r) => r.paretoRank === 0);
  }
  return out;
}

/**
 * Key of one (model, group) stats row. A host tab passes the keys its own
 * filters leave in view so the embedded leaderboard lists the same rows.
 */
export function leaderboardScopeKey(row: { model_id: string; group?: string | null }): string {
  return `${row.model_id}::${row.group ?? ''}`;
}

export interface LeaderboardFilters {
  /** Substring match against model_id / model type / engine. */
  search: string;
  /** Restrict to a single group (panel/nested results); '' = all groups. */
  group: string;
}

/**
 * The rows the leaderboard ranks: the group filter and the search box applied
 * to the model statistics. The rank caption reads the same rows, so it names
 * the basis the visible ranks were computed on.
 */
export function filterLeaderboardStats(
  modelStats: ModelStats[],
  filters: LeaderboardFilters
): ModelStats[] {
  const search = filters.search.trim().toLowerCase();
  return modelStats.filter((s) => {
    if (filters.group && (s.group ?? '') !== filters.group) return false;
    if (!search) return true;
    return (
      s.model_id.toLowerCase().includes(search) ||
      (s.model ?? '').toLowerCase().includes(search) ||
      (s.engine ?? '').toLowerCase().includes(search) ||
      (s.wflow_id ?? '').toLowerCase().includes(search)
    );
  });
}

/**
 * Build leaderboard rows from the dashboard's real, already-aggregated model
 * statistics. With `rank_composite` (the default) the rows are ranked by the
 * shared rule (`rankModelsComposite`, each group among itself) and
 * `primaryValue` is the rank score. With a single metric, ranking is computed
 * only over rows that carry a real (finite) value for it. Either way a row
 * with no value gets rank=null and is listed after the ranked rows.
 *
 * Pure function (no React / no I/O) so it is directly unit-testable.
 */
export function buildLeaderboardRows(
  modelStats: ModelStats[],
  primaryMetric: LeaderboardMetricKey,
  filters: LeaderboardFilters
): LeaderboardRow[] {
  const descriptor =
    LEADERBOARD_METRICS.find((m) => m.key === primaryMetric) ??
    LEADERBOARD_METRICS[0];

  const filtered = filterLeaderboardStats(modelStats, filters);

  const isReal = (v: number | undefined): v is number =>
    typeof v === 'number' && Number.isFinite(v);

  const toRow = (s: ModelStats, rank: number | null, primaryValue: number | null): LeaderboardRow => ({
    rank,
    model_id: s.model_id,
    model: s.model,
    wflow_id: s.wflow_id,
    group: s.group,
    engine: s.engine,
    primaryValue,
    test_rmse: s.test_rmse,
    test_mae: s.test_mae,
    test_mape: s.test_mape,
    test_smape: s.test_smape,
    test_rsq: s.test_rsq,
    cv_rmse: s.cv_rmse,
    cv_rsq: s.cv_rsq,
    aic: s.aic,
    bic: s.bic,
    n_obs_train: s.n_obs_train,
    n_obs_test: s.n_obs_test,
    // Per-fold trajectory starts unavailable; `mergeServerTrajectories` overlays
    // genuine server-sourced series. Never fabricated client-side.
    cvTrajectory: null,
    cvTrajectoryStatus: 'pending' as const,
    cvTrajectoryMetric: null,
  });

  // The default: the shared rank, each group's rows ranked among themselves.
  if (primaryMetric === 'rank_composite') {
    return rankModelsComposite(filtered, { withinGroups: true }).ranked.map((m) =>
      toRow(m, m.rank > 0 ? m.rank : null, Number.isFinite(m.rank_score) ? m.rank_score : null),
    );
  }

  const metricKey = primaryMetric;
  const singleValue = (s: ModelStats): number | null => {
    const value = s[metricKey] as number | undefined;
    if (!isReal(value)) return null;
    if (metricKey.startsWith('test_')) {
      const provenance = s[`${metricKey}_provenance` as keyof ModelStats];
      if (provenance !== 'holdout' && provenance !== 'recomputed_holdout') return null;
    }
    return value;
  };
  const rows: LeaderboardRow[] = filtered.map((s) => toRow(s, null, singleValue(s)));

  // Rank only rows with a real primary value; rows without it sort to the end.
  const ranked = rows.filter((r) => r.primaryValue !== null);
  const unranked = rows.filter((r) => r.primaryValue === null);

  ranked.sort((a, b) => {
    const av = a.primaryValue as number;
    const bv = b.primaryValue as number;
    return descriptor.betterDirection === 'asc' ? av - bv : bv - av;
  });

  // Rows of several series (nested / grouped runs) rank within their own
  // group: an RMSE of one series says nothing about another series' models.
  // The rows are listed group by group, best first in each.
  const groupOf = (r: LeaderboardRow) => r.group ?? '';
  const groups = Array.from(new Set(ranked.map(groupOf))).sort((a, b) => a.localeCompare(b));
  if (groups.length > 1) {
    const out: LeaderboardRow[] = [];
    for (const g of groups) {
      ranked
        .filter((r) => groupOf(r) === g)
        .forEach((r, i) => {
          r.rank = i + 1;
          out.push(r);
        });
    }
    return [...out, ...unranked];
  }

  ranked.forEach((r, i) => {
    r.rank = i + 1;
  });

  return [...ranked, ...unranked];
}

/** Goal per scoring metric name (rmse / mae / r_squared). */
export type ScoringMetricGoals = Record<string, 'minimize' | 'maximize'>;

/** Desirability ramp for one metric (same shape as the API's DesirabilityTarget). */
export interface ObservedTarget {
  goal: 'minimize' | 'maximize';
  low: number;
  high: number;
}

const SCORING_STAT_KEY: Record<string, keyof ModelStats> = {
  rmse: 'test_rmse',
  mae: 'test_mae',
  r_squared: 'test_rsq',
};

/**
 * Desirability targets with bounds at the observed min and max of each
 * metric over `stats`. A single distinct value is widened by a hair so the
 * server ramp never divides by zero (the lone value then scores about 1).
 */
export function observedDesirabilityTargets(
  stats: ModelStats[],
  metrics: ScoringMetricGoals,
): Record<string, ObservedTarget> {
  const targets: Record<string, ObservedTarget> = {};
  for (const [metric, goal] of Object.entries(metrics)) {
    const key = SCORING_STAT_KEY[metric];
    if (!key) continue;
    const vals = stats
      .map((s) => s[key] as number | undefined)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (vals.length === 0) continue;
    const low = Math.min(...vals);
    let high = Math.max(...vals);
    if (low === high) high = low + (Math.abs(low) || 1) * 1e-6;
    targets[metric] = { goal, low, high };
  }
  return targets;
}

/**
 * Per-group desirability targets, each group's bounds at its own observed min
 * and max, when `stats` span two or more groups; `null` otherwise. Sent as
 * `group_targets` so every series is scored against itself, not against the
 * scale of another series.
 */
export function groupDesirabilityTargets(
  stats: ModelStats[],
  metrics: ScoringMetricGoals,
): Record<string, Record<string, ObservedTarget>> | null {
  const byGroup = new Map<string, ModelStats[]>();
  for (const s of stats) {
    if (!s.group) continue;
    const list = byGroup.get(s.group) ?? [];
    list.push(s);
    byGroup.set(s.group, list);
  }
  if (byGroup.size < 2) return null;
  const out: Record<string, Record<string, ObservedTarget>> = {};
  for (const [group, rows] of byGroup) {
    const targets = observedDesirabilityTargets(rows, metrics);
    if (Object.keys(targets).length > 0) out[group] = targets;
  }
  return Object.keys(out).length > 0 ? out : null;
}
