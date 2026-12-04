/**
 * Pure exploration statistics used by Data Exploration and its unit tests.
 */
import type { ParsedCSV } from '../../utils/csvParser';
import type { OutputRow } from '../../types/modelResults';
import { cellNumber } from '../../utils/cellValues';

// Compute correlation matrix from filtered data
// Compute ranks for Spearman correlation
function rankArray(arr: number[]): number[] {
  const sorted = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array(arr.length);
  let i = 0;
  while (i < sorted.length) {
    let j = i;
    while (j < sorted.length && sorted[j].v === sorted[i].v) j++;
    const avgRank = (i + j + 1) / 2; // 1-based average rank for ties
    for (let k = i; k < j; k++) ranks[sorted[k].i] = avgRank;
    i = j;
  }
  return ranks;
}

// Pearson correlation between two arrays of same length
function pearsonCorr(a: number[], b: number[]): number {
  const n = a.length;
  if (n < 3) return 0;
  const meanA = a.reduce((s, v) => s + v, 0) / n;
  const meanB = b.reduce((s, v) => s + v, 0) / n;
  let num = 0, d1 = 0, d2 = 0;
  for (let k = 0; k < n; k++) {
    const da = a[k] - meanA, db = b[k] - meanB;
    num += da * db; d1 += da * da; d2 += db * db;
  }
  return d1 > 0 && d2 > 0 ? num / Math.sqrt(d1 * d2) : 0;
}

/** Pairs of equal neighbours in a sorted run: sum of t(t-1)/2 over tie groups. */
function tiedPairs(sorted: ArrayLike<number>, same: (i: number, j: number) => boolean): number {
  let pairs = 0;
  let start = 0;
  for (let i = 1; i <= sorted.length; i++) {
    if (i === sorted.length || !same(i - 1, i)) {
      const size = i - start;
      pairs += (size * (size - 1)) / 2;
      start = i;
    }
  }
  return pairs;
}

/**
 * Kendall rank correlation over the pairs that are tied in neither variable:
 * (concordant - discordant) / (concordant + discordant).
 *
 * Counted in O(n log n) (Knight's method): sort by a then b, count the
 * inversions of b with a merge sort (the discordant pairs), and take the tied
 * pairs off the total. Exported for its tests.
 */
export function kendallCorr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  if (n < 3) return 0;
  const order = Array.from({ length: n }, (_, i) => i).sort((p, q) => a[p] - a[q] || b[p] - b[q]);
  const sortedA = new Float64Array(n);
  let values = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    sortedA[i] = a[order[i]];
    values[i] = b[order[i]];
  }
  const tiedA = tiedPairs(sortedA, (i, j) => sortedA[i] === sortedA[j]);
  const tiedBoth = tiedPairs(sortedA, (i, j) => sortedA[i] === sortedA[j] && values[i] === values[j]);

  // Bottom-up merge sort of b; each element moved ahead of `mid - i` larger
  // ones is that many discordant pairs.
  let discordant = 0;
  let buffer = new Float64Array(n);
  for (let width = 1; width < n; width *= 2) {
    for (let lo = 0; lo < n; lo += 2 * width) {
      const mid = Math.min(lo + width, n);
      const hi = Math.min(lo + 2 * width, n);
      let i = lo;
      let j = mid;
      let k = lo;
      while (i < mid && j < hi) {
        if (values[j] < values[i]) {
          discordant += mid - i;
          buffer[k++] = values[j++];
        } else {
          buffer[k++] = values[i++];
        }
      }
      while (i < mid) buffer[k++] = values[i++];
      while (j < hi) buffer[k++] = values[j++];
    }
    [values, buffer] = [buffer, values];
  }
  const sortedB = values;
  const tiedB = tiedPairs(sortedB, (i, j) => sortedB[i] === sortedB[j]);

  const total = (n * (n - 1)) / 2 - tiedA - tiedB + tiedBoth;
  return total > 0 ? (total - 2 * discordant) / total : 0;
}

export type CorrelationAggregation = 'pooled' | 'mean_per_group';

/** Scope value of the correlation card: every row in one matrix. */
export const CORR_SCOPE_POOLED = 'pooled';
/** Scope value of the correlation card: per-group matrices averaged cell by cell. */
export const CORR_SCOPE_MEAN = 'mean_per_group';
const CORR_SCOPE_GROUP_PREFIX = 'group:';

/** Scope value for one group of the panel. */
export function correlationGroupScope(group: string): string {
  return `${CORR_SCOPE_GROUP_PREFIX}${group}`;
}

/** The distinct values of the group column in the rows on screen, sorted. */
export function groupsInRows(rows: Record<string, unknown>[], groupColumn: string | null | undefined): string[] {
  if (!groupColumn) return [];
  const seen = new Set<string>();
  for (const row of rows) {
    const value = row[groupColumn];
    if (value !== null && value !== undefined && value !== '') seen.add(String(value));
  }
  return [...seen].sort();
}

export type CorrelationScope =
  | { kind: 'group'; group: string }
  | { kind: 'pooled' }
  | { kind: 'mean_per_group' };

/**
 * What the correlation card shows. A panel (two or more groups in the rows)
 * starts on its first group, never on the pooled stack; the user's choice
 * holds while its group is still in the rows. Without groups everything is
 * one pooled matrix.
 */
export function resolveCorrelationScope(choice: string | null, groups: string[]): CorrelationScope {
  if (groups.length < 2) return { kind: 'pooled' };
  if (choice === CORR_SCOPE_POOLED) return { kind: 'pooled' };
  if (choice === CORR_SCOPE_MEAN) return { kind: 'mean_per_group' };
  if (choice !== null && choice.startsWith(CORR_SCOPE_GROUP_PREFIX)) {
    const group = choice.slice(CORR_SCOPE_GROUP_PREFIX.length);
    if (groups.includes(group)) return { kind: 'group', group };
  }
  return { kind: 'group', group: groups[0] };
}

/** The select value that stands for a resolved scope. */
export function correlationScopeValue(scope: CorrelationScope): string {
  if (scope.kind === 'group') return correlationGroupScope(scope.group);
  return scope.kind === 'pooled' ? CORR_SCOPE_POOLED : CORR_SCOPE_MEAN;
}

/** The rows a scope reads: one group's rows, or all of them. */
export function correlationScopeRows(
  rows: Record<string, unknown>[],
  groupColumn: string | null | undefined,
  scope: CorrelationScope,
): Record<string, unknown>[] {
  if (scope.kind !== 'group' || !groupColumn) return rows;
  return rows.filter((row) => String(row[groupColumn] ?? '') === scope.group);
}

/** One line saying which rows the matrix on screen was computed from. */
export function correlationScopeCaption(
  scope: CorrelationScope,
  groupColumn: string | null | undefined,
  nGroups: number,
): string | null {
  if (!groupColumn || nGroups < 2) return null;
  if (scope.kind === 'group') return `Showing ${groupColumn} = ${scope.group} (1 of ${nGroups} groups).`;
  if (scope.kind === 'mean_per_group') {
    return `Showing the mean of the ${nGroups} per-group correlations (each ${groupColumn} computed on its own, then averaged).`;
  }
  return `Showing all ${nGroups} groups pooled in one matrix.`;
}

/**
 * Warning for a pooled matrix on a panel, or null. Pooling mixes the
 * differences between groups into every pair, so a relationship that holds
 * inside each group can read as no correlation at all.
 */
export function pooledCorrelationWarning(
  scope: CorrelationScope,
  groupColumn: string | null | undefined,
  nGroups: number,
): string | null {
  if (!groupColumn || nGroups < 2 || scope.kind !== 'pooled') return null;
  return (
    `Pooled correlations mix all ${nGroups} groups: differences in level between groups can hide a relationship ` +
    `that holds inside each one (or create one that does not). Choose one ${groupColumn}, or the mean across groups, ` +
    'to read within-group correlations.'
  );
}

// Single-pass pooled correlation used as the baseline and as the per-group kernel.
function computePooledCorrelations(
  data: Record<string, unknown>[],
  numericColNames: string[],
  method: 'pearson' | 'spearman' | 'kendall',
): { var1: string; var2: string; correlation: number }[] {
  const count = numericColNames.length;
  // Each column is read once; a missing cell is NaN and never counts as 0.
  const columns = numericColNames.map((name) => {
    const values = new Float64Array(data.length);
    for (let r = 0; r < data.length; r++) values[r] = cellNumber(data[r][name]);
    return values;
  });

  // Every measure here is symmetric, so each pair is computed once.
  const matrix: number[][] = Array.from({ length: count }, () => new Array<number>(count).fill(1));
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const arr1: number[] = [];
      const arr2: number[] = [];
      for (let r = 0; r < data.length; r++) {
        const v1 = columns[i][r];
        const v2 = columns[j][r];
        if (!isNaN(v1) && !isNaN(v2)) {
          arr1.push(v1);
          arr2.push(v2);
        }
      }

      let corr = NaN;
      if (arr1.length >= 3) {
        if (method === 'spearman') {
          corr = pearsonCorr(rankArray(arr1), rankArray(arr2));
        } else if (method === 'kendall') {
          corr = kendallCorr(arr1, arr2);
        } else {
          corr = pearsonCorr(arr1, arr2);
        }
      }
      matrix[i][j] = corr;
      matrix[j][i] = corr;
    }
  }

  const correlations: { var1: string; var2: string; correlation: number }[] = [];
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < count; j++) {
      correlations.push({ var1: numericColNames[i], var2: numericColNames[j], correlation: matrix[i][j] });
    }
  }
  return correlations;
}

export function computeCorrelationMatrix(
  parsedData: ParsedCSV,
  filteredData?: Record<string, unknown>[],
  method: 'pearson' | 'spearman' | 'kendall' = 'pearson',
  aggregation: CorrelationAggregation = 'pooled',
  groupCol?: string | null,
): { var1: string; var2: string; correlation: number }[] {
  const data = filteredData || parsedData.data;
  const numericColNames = parsedData.columnInfo
    .filter(c => ['int64', 'float64'].includes(c.dtype))
    .map(c => c.name);

  if (aggregation !== 'mean_per_group' || !groupCol) {
    // Keep legacy NaN-as-0 contract for pooled path so the heatmap stays populated.
    return computePooledCorrelations(data, numericColNames, method).map(r => ({
      ...r,
      correlation: Number.isFinite(r.correlation) ? r.correlation : 0,
    }));
  }

  // Mean-of-per-group: group rows by groupCol, compute per-group correlation matrix,
  // then average element-wise (ignoring groups that can't produce a finite number for
  // that pair — this handles groups with too few rows or zero variance in a column).
  const byGroup = new Map<string, Record<string, unknown>[]>();
  for (const row of data) {
    const key = String(row[groupCol] ?? '__missing__');
    const bucket = byGroup.get(key);
    if (bucket) bucket.push(row);
    else byGroup.set(key, [row]);
  }

  const sums = new Map<string, { sum: number; count: number }>();
  byGroup.forEach(rows => {
    const groupCorrs = computePooledCorrelations(rows, numericColNames, method);
    for (const { var1, var2, correlation } of groupCorrs) {
      if (!Number.isFinite(correlation)) continue;
      const key = `${var1}||${var2}`;
      const agg = sums.get(key);
      if (agg) {
        agg.sum += correlation;
        agg.count += 1;
      } else {
        sums.set(key, { sum: correlation, count: 1 });
      }
    }
  });

  const out: { var1: string; var2: string; correlation: number }[] = [];
  for (let i = 0; i < numericColNames.length; i++) {
    for (let j = 0; j < numericColNames.length; j++) {
      const col1 = numericColNames[i];
      const col2 = numericColNames[j];
      if (i === j) {
        out.push({ var1: col1, var2: col2, correlation: 1 });
        continue;
      }
      const agg = sums.get(`${col1}||${col2}`);
      out.push({
        var1: col1,
        var2: col2,
        correlation: agg && agg.count > 0 ? agg.sum / agg.count : 0,
      });
    }
  }
  return out;
}

// ============================================
// GAP-04 / UX-4: Grouped / nested results exploration
//
// When the dashboard is showing persisted grouped/nested model results but the
// raw uploaded CSV is not available (e.g. after restoring a run from history),
// we still have the per-observation fit outputs on disk (actuals / fitted /
// residuals / split / date / group). This view computes REAL per-group summary
// statistics from those outputs — no fabricated values. Groups with no real
// ground truth (e.g. forecast-only splits with null actuals) report NaN-derived
// fields as "-" rather than coercing them to zero.
// ============================================

export interface GroupExplorationRow {
  group: string;
  n_obs: number;
  n_train: number;
  n_test: number;
  /** Number of observations carrying a real (non-NaN) actual value. */
  n_actuals: number;
  mean_actual: number | null;
  std_actual: number | null;
  min_actual: number | null;
  max_actual: number | null;
  /** RMSE recomputed from residuals where both actual and fitted are real. */
  rmse: number | null;
  /** MAE recomputed from residuals where both actual and fitted are real. */
  mae: number | null;
  date_start: string | null;
  date_end: string | null;
}

export const isRealNum = (v: unknown): v is number =>
  typeof v === 'number' && Number.isFinite(v);

export function toDateString(v: unknown): string | null {
  if (v == null) return null;
  if (v instanceof Date) return v.toISOString().slice(0, 10);
  const s = String(v);
  return s.length >= 10 ? s.slice(0, 10) : s;
}

/**
 * Compute real per-group summary statistics from extract_outputs() rows.
 * Pure function (no React state) so it can be unit-tested directly.
 */
export function computeGroupExploration(
  outputs: OutputRow[]
): GroupExplorationRow[] {
  const byGroup = new Map<string, OutputRow[]>();
  for (const row of outputs) {
    const g = row.group != null ? String(row.group) : '(ungrouped)';
    const bucket = byGroup.get(g);
    if (bucket) bucket.push(row);
    else byGroup.set(g, [row]);
  }

  const rows: GroupExplorationRow[] = [];
  for (const [group, groupRows] of byGroup) {
    const actuals = groupRows
      .map((r) => r.actuals)
      .filter(isRealNum) as number[];

    // RMSE / MAE from residuals where both actual and fitted are real.
    const errPairs = groupRows.filter(
      (r) => isRealNum(r.actuals) && isRealNum(r.fitted)
    );
    const sqErr = errPairs.map((r) => (r.actuals - (r.fitted as number)) ** 2);
    const absErr = errPairs.map((r) => Math.abs(r.actuals - (r.fitted as number)));

    const mean =
      actuals.length > 0
        ? actuals.reduce((a, b) => a + b, 0) / actuals.length
        : null;
    const std =
      actuals.length > 1 && mean != null
        ? Math.sqrt(
            actuals.reduce((a, b) => a + (b - mean) ** 2, 0) /
              (actuals.length - 1)
          )
        : null;

    // Date range (only over rows that carry a usable date).
    const dates = groupRows
      .map((r) => toDateString(r.date))
      .filter((d): d is string => d != null)
      .sort();

    rows.push({
      group,
      n_obs: groupRows.length,
      n_train: groupRows.filter((r) => r.split === 'train').length,
      n_test: groupRows.filter((r) => r.split === 'test').length,
      n_actuals: actuals.length,
      mean_actual: mean,
      std_actual: std,
      min_actual: actuals.length > 0 ? Math.min(...actuals) : null,
      max_actual: actuals.length > 0 ? Math.max(...actuals) : null,
      rmse:
        sqErr.length > 0
          ? Math.sqrt(sqErr.reduce((a, b) => a + b, 0) / sqErr.length)
          : null,
      mae:
        absErr.length > 0
          ? absErr.reduce((a, b) => a + b, 0) / absErr.length
          : null,
      date_start: dates.length > 0 ? dates[0] : null,
      date_end: dates.length > 0 ? dates[dates.length - 1] : null,
    });
  }

  // Stable, deterministic ordering by group label.
  return rows.sort((a, b) => a.group.localeCompare(b.group));
}
