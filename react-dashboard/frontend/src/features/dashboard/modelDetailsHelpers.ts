/**
 * Pure helpers for the Model Details tab: picking the CV-fold series of the
 * selected model, choosing which coefficient rows to show, and formatting the
 * coefficient cells (screen + PDF report).
 */
import type { CoefficientRow, LeaderboardRowDTO } from '../../types/modelResults';
import { formatMetric } from '../../utils/numberFormat';
import { outputDay } from '../../utils/outputDates';

/** Group labels that all mean "the one ungrouped / pooled series". */
export function isUngroupedLabel(group: string | null | undefined): boolean {
  if (group === null || group === undefined) return true;
  const text = String(group).trim().toLowerCase();
  return text === '' || text === 'global' || text === '-';
}

function hasPerFoldSeries(row: LeaderboardRowDTO): boolean {
  return (
    row.cvTrajectoryStatus === 'per_fold' &&
    Array.isArray(row.cvTrajectory) &&
    row.cvTrajectory.length > 0
  );
}

export interface CvFoldPick {
  /** The leaderboard row whose per-fold series belongs to the selection, or null. */
  row: LeaderboardRowDTO | null;
  /**
   * For an ungrouped/pooled selection with no series of its own: the groups of
   * the same model that do have a per-fold series (e.g. a global fit reports
   * CV per country). Empty otherwise.
   */
  groupsWithFolds: string[];
  /**
   * True when a real group has no series of its own and `row` is the same
   * model's ungrouped (pooled) series: one model was fitted on every group, so
   * its folds describe all groups together.
   */
  pooled: boolean;
  /** True when any model of the run has a per-fold series (the run used CV). */
  runHasFolds: boolean;
}

/**
 * Find the leaderboard row carrying the per-fold CV series of the selected
 * model. Matches on `model_id`, or on `wflow_id` (runs saved with
 * "<wflow> | <type>" CV ids). Undefined / "global" / "-" are one ungrouped key.
 * Among the candidates, a row with a real per-fold series wins.
 *
 * A real group with no series of its own falls back to the same model's
 * ungrouped series (`pooled: true`): a standard fit on panel data, or a global
 * fit whose folds were scored on all groups, has one fold series for every
 * group. Per-group series always win over the pooled one.
 */
export function pickCvFoldRow(
  rows: LeaderboardRowDTO[],
  sel: { modelId: string; wflowId?: string | null; group?: string | null },
): CvFoldPick {
  const sameModel = (r: LeaderboardRowDTO) =>
    r.model_id === sel.modelId || (!!sel.wflowId && r.wflow_id === sel.wflowId);
  const wantUngrouped = isUngroupedLabel(sel.group);
  const sameGroup = (r: LeaderboardRowDTO) =>
    wantUngrouped ? isUngroupedLabel(r.group) : r.group === sel.group;

  // Exact model_id first, then wflow_id matches; per-fold rows before pending.
  const firstWithSeries = (candidates: LeaderboardRowDTO[]): LeaderboardRowDTO | null => {
    const ranked = [...candidates].sort((a, b) => {
      const fa = hasPerFoldSeries(a) ? 0 : 1;
      const fb = hasPerFoldSeries(b) ? 0 : 1;
      if (fa !== fb) return fa - fb;
      const ia = a.model_id === sel.modelId ? 0 : 1;
      const ib = b.model_id === sel.modelId ? 0 : 1;
      return ia - ib;
    });
    return ranked.find(hasPerFoldSeries) ?? null;
  };
  const runHasFolds = rows.some(hasPerFoldSeries);
  let withSeries = firstWithSeries(rows.filter((r) => sameModel(r) && sameGroup(r)));

  let pooled = false;
  if (!withSeries && !wantUngrouped) {
    const pooledRow = firstWithSeries(
      rows.filter((r) => sameModel(r) && isUngroupedLabel(r.group)),
    );
    if (pooledRow) {
      withSeries = pooledRow;
      pooled = true;
    }
  }

  let groupsWithFolds: string[] = [];
  if (!withSeries && wantUngrouped) {
    groupsWithFolds = [
      ...new Set(
        rows
          .filter((r) => sameModel(r) && !isUngroupedLabel(r.group) && hasPerFoldSeries(r))
          .map((r) => String(r.group)),
      ),
    ].sort();
  }
  return { row: withSeries, groupsWithFolds, pooled, runHasFolds };
}

export interface CoefficientSelection {
  rows: CoefficientRow[];
  /** Badge text describing where the rows come from (null when obvious). */
  groupLabel: string | null;
}

export const POOLED_COEFFICIENTS_LABEL = 'pooled · all groups';

/**
 * Coefficient rows for the selected model/group.
 *  - per-group rows when the group has its own (nested fits);
 *  - otherwise the model's pooled rows (group missing / "global" / "-"),
 *    labelled "pooled · all groups" in a grouped run (a global fit stores one
 *    coefficient set for every group) and unlabelled in a single-series run;
 *  - otherwise, with no group selected, the first group's rows.
 */
export function selectModelCoefficients(
  coefs: CoefficientRow[],
  modelId: string,
  group: string | undefined,
  isGroupedRun: boolean,
): CoefficientSelection {
  if (!modelId) return { rows: [], groupLabel: null };
  const forModel = coefs.filter((c) => c.model_id === modelId);
  if (group && !isUngroupedLabel(group)) {
    const own = forModel.filter((c) => c.group === group);
    if (own.length > 0) return { rows: own, groupLabel: group };
  }
  const pooled = forModel.filter((c) => isUngroupedLabel(c.group));
  if (pooled.length > 0) {
    return { rows: pooled, groupLabel: isGroupedRun ? POOLED_COEFFICIENTS_LABEL : null };
  }
  if (!group || isUngroupedLabel(group)) {
    const firstGroup = forModel.find((c) => c.group)?.group ?? null;
    if (firstGroup) {
      return { rows: forModel.filter((c) => c.group === firstGroup), groupLabel: firstGroup };
    }
  }
  return { rows: [], groupLabel: null };
}

/**
 * How a model of a grouped run was fitted:
 *  - `global`: one model for every group, with the group as a predictor;
 *  - `pooled`: one model for every group (a standard fit on panel data);
 *  - `nested`: one model per group;
 *  - `single`: the run has no groups.
 * A model whose run kept no output rows has no kind (undefined).
 */
export type FitKind = 'single' | 'global' | 'pooled' | 'nested';

export const GLOBAL_FIT_LABEL = 'global · all groups';

/** Model Information wording for each grouped fit kind. */
export const FIT_KIND_TEXT: Partial<Record<FitKind, string>> = {
  global: 'global · one model for all groups',
  pooled: 'pooled · one model for all groups',
  nested: 'nested · one model per group',
};

interface FitKindRow {
  model_id: string;
  group?: string | null;
  split?: string;
  fit_mode?: unknown;
}

/**
 * Fit kind of every model, read from its output rows. A global fit stamps its
 * rows `fit_mode: 'global'`; a nested fit has training rows per group; a
 * standard fit on panel data has one ungrouped training series.
 */
export function modelFitKinds(
  outputs: readonly FitKindRow[],
  isGroupedRun: boolean,
): Map<string, FitKind> {
  const seen = new Map<string, { global: boolean; groupedTrain: boolean }>();
  for (const row of outputs) {
    if (!row.model_id) continue;
    let entry = seen.get(row.model_id);
    if (!entry) {
      entry = { global: false, groupedTrain: false };
      seen.set(row.model_id, entry);
    }
    if (row.fit_mode === 'global') entry.global = true;
    if (row.split === 'train' && !isUngroupedLabel(row.group)) entry.groupedTrain = true;
  }
  const kinds = new Map<string, FitKind>();
  for (const [modelId, entry] of seen) {
    if (!isGroupedRun) kinds.set(modelId, 'single');
    else if (entry.global) kinds.set(modelId, 'global');
    else kinds.set(modelId, entry.groupedTrain ? 'nested' : 'pooled');
  }
  return kinds;
}

/** "all groups" label of the one-model-for-every-group entry of a fit kind. */
export function allGroupsLabel(kind: FitKind | undefined): string {
  return kind === 'global' ? GLOBAL_FIT_LABEL : POOLED_COEFFICIENTS_LABEL;
}

export interface RelationshipScope {
  /** The group the curve was requested for. */
  group?: string | null;
  /** The model is one fitted on every group. */
  pooled?: boolean;
  /** Rows the curve is computed on: the group's own, or every group's. */
  pooled_scope?: 'group' | 'all_groups' | null;
  /** The curve is an estimate, not computed from the fit on stored rows. */
  approximation?: boolean;
}

/**
 * One sentence naming the model and rows behind a PDP / ICE / ALE curve, or
 * null for a single-series model. `kind` names a pooled model as global when
 * it is one.
 */
export function relationshipScopeNote(scope: RelationshipScope, kind?: FitKind): string | null {
  const group = scope.group || null;
  if (scope.pooled) {
    const model = `the ${kind === 'global' ? 'global' : 'pooled'} model fitted on all groups`;
    const lead = group ? `${group} has no model of its own: this curve is ${model}` : `This curve is ${model}`;
    if (group && scope.pooled_scope === 'group') return `${lead}, evaluated on ${group}'s test rows.`;
    if (scope.pooled_scope === 'all_groups') return `${lead}, evaluated on the test rows of every group.`;
    return `${lead}.`;
  }
  if (group && !scope.approximation) return `${group}'s own model, evaluated on ${group}'s test rows.`;
  return null;
}

/** Model types whose "coefficients" are feature importances. */
export const FEATURE_IMPORTANCE_MODEL_TYPES: ReadonlySet<string> = new Set([
  'rand_forest',
  'decision_tree',
  'boost_tree',
  'bag_tree',
  'extra_trees',
  'causal_forest',
]);

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

/**
 * True when the rows are tree feature importances rather than regression
 * coefficients: a tree-family model with no standard error or p-value on any row.
 */
export function isFeatureImportanceSet(
  rows: CoefficientRow[],
  modelType: string | undefined | null,
): boolean {
  if (!modelType || !FEATURE_IMPORTANCE_MODEL_TYPES.has(modelType)) return false;
  if (rows.length === 0) return false;
  return !rows.some((r) => isFiniteNumber(r.std_error) || isFiniteNumber(r.p_value));
}

/** P-value cell text: '—' when missing, '<0.001' below the floor (including 0). */
export function formatPValueCell(p: number | null | undefined): string {
  if (!isFiniteNumber(p)) return '—';
  if (p < 0.001) return '<0.001';
  return formatMetric(p, { metric: 'p_value', precision: 4, grouping: false });
}

function fixed(value: unknown, decimals: number): string {
  if (!isFiniteNumber(value)) return '—';
  return formatMetric(value, { precision: decimals, grouping: false });
}

/** PDF report cells for one coefficient row; missing inference prints as '—'. */
export function coefficientReportCells(
  row: CoefficientRow,
  importance: boolean,
): { variable: string; value: string; stdError: string; pValue: string; vif: string } {
  return {
    variable: row.variable,
    value: fixed(row.coefficient, 4),
    stdError: importance ? '—' : fixed(row.std_error, 4),
    pValue: importance ? '—' : formatPValueCell(row.p_value),
    vif: importance ? '—' : fixed(row.vif, 2),
  };
}

/** The fields of a model-stats row that identify one selectable model entry. */
export interface ModelEntry {
  model_id: string;
  group?: string | null;
}

/**
 * Key of one entry of the "Selected Model" picker: `model_id`, or
 * `model_id::group` for a group's entry of a grouped run.
 */
export function modelSelectionKey(entry: ModelEntry): string {
  return entry.group ? `${entry.model_id}::${entry.group}` : entry.model_id;
}

/** The model id and group a "Selected Model" key names. */
export function parseModelSelectionKey(key: string | null | undefined): {
  modelId: string;
  group: string | undefined;
} {
  if (!key || typeof key !== 'string') return { modelId: '', group: undefined };
  const parts = key.split('::');
  return { modelId: parts[0] || '', group: parts[1] || undefined };
}

/**
 * Options of the "Selected Model" picker. In a grouped run the ungrouped entry
 * is the model fitted on every group, so its label says so.
 */
export function modelSelectionOptions(
  entries: readonly ModelEntry[],
  isGroupedRun: boolean,
  fitKinds: ReadonlyMap<string, FitKind>,
): Array<{ value: string; label: string }> {
  return entries.map((m) => ({
    value: modelSelectionKey(m),
    label: m.group
      ? `${m.model_id} (${m.group})`
      : isGroupedRun
        ? `${m.model_id} (${allGroupsLabel(fitKinds.get(m.model_id))})`
        : m.model_id,
  }));
}

/** Points of a normal Q-Q plot, in ascending order of residual. */
export interface NormalQQPoints {
  /** Standard normal quantile of each plotting position `(i + 0.5) / n`. */
  theoretical: number[];
  /** Residuals standardised by their own mean and standard deviation. */
  standardized: number[];
}

/**
 * Standard normal quantile of probability `p` (0 < p < 1), by the rational
 * approximation of Abramowitz and Stegun 26.2.23 (absolute error under 4.5e-4).
 */
export function normalQuantile(p: number): number {
  const t = p < 0.5 ? Math.sqrt(-2 * Math.log(p)) : Math.sqrt(-2 * Math.log(1 - p));
  const c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
  const d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
  const q = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t);
  return p < 0.5 ? -q : q;
}

/**
 * Normal Q-Q points of a set of residuals: each finite residual, standardised,
 * against the normal quantile of its plotting position. Normal residuals lie
 * on the line y = x. Non-finite residuals are left out; a constant sample
 * standardises to 0.
 */
export function normalQQPoints(residuals: ReadonlyArray<number | null | undefined>): NormalQQPoints {
  const sorted = residuals
    .filter((r): r is number => typeof r === 'number' && Number.isFinite(r))
    .sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return { theoretical: [], standardized: [] };
  const mean = sorted.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(sorted.reduce((sum, r) => sum + (r - mean) ** 2, 0) / n);
  return {
    theoretical: sorted.map((_, i) => normalQuantile((i + 0.5) / n)),
    standardized: sorted.map((r) => (std > 0 ? (r - mean) / std : 0)),
  };
}

/** Real choices of each run-level filter above Model Details' charts. */
export interface DetailsFilterOptions {
  workflows: string[];
  modelTypes: string[];
  modelIds: string[];
  groups: string[];
}

/**
 * The values each Model Details filter can narrow the model picker to, read
 * from the run's model rows. A group filter lists real panel groups only: the
 * label of an ungrouped fit ("global", "-") is not a group to filter by.
 */
export function detailsFilterOptions(
  modelStats: ReadonlyArray<{
    wflow_id?: string | null;
    model?: string | null;
    model_id?: string | null;
    group?: string | null;
  }>,
): DetailsFilterOptions {
  const unique = (values: Array<string | null | undefined>): string[] => [
    ...new Set(values.filter((v): v is string => typeof v === 'string' && v !== '')),
  ];
  return {
    workflows: unique(modelStats.map((m) => m.wflow_id)),
    modelTypes: unique(modelStats.map((m) => m.model)),
    modelIds: unique(modelStats.map((m) => m.model_id)),
    groups: unique(modelStats.map((m) => m.group)).filter((g) => !isUngroupedLabel(g)),
  };
}

/** Which Model Details filters are worth showing. */
export interface DetailsFilterVisibility {
  workflow: boolean;
  modelType: boolean;
  modelId: boolean;
  group: boolean;
  /** True when at least one filter is shown. */
  any: boolean;
}

/**
 * A filter is shown when it has at least two values to choose between, or
 * while it holds a value (so an active filter can always be seen and cleared).
 * A filter with one value, or none, cannot narrow anything.
 */
export function visibleDetailsFilters(
  options: DetailsFilterOptions,
  active: { workflow?: string; modelType?: string; modelId?: string; group?: string } = {},
): DetailsFilterVisibility {
  const show = (values: string[], current: string | undefined) => values.length >= 2 || !!current;
  const visibility = {
    workflow: show(options.workflows, active.workflow),
    modelType: show(options.modelTypes, active.modelType),
    modelId: show(options.modelIds, active.modelId),
    group: show(options.groups, active.group),
  };
  return { ...visibility, any: Object.values(visibility).some(Boolean) };
}

/** A fold's bar in the CV Folds chart. */
export interface CvFoldBar {
  /** Axis label: the fold's number or id, with its dates when known. */
  fold: string;
  value: number;
}

const CV_FOLD_METRIC_NAMES: Record<string, string> = {
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE',
  smape: 'SMAPE',
  mase: 'MASE',
  mda: 'MDA',
  rsq: 'R²',
  r_squared: 'R²',
};

/** Display name of a per-fold metric ("r_squared" is "R²", "rmse" is "RMSE"). */
export function cvFoldMetricName(metric: string): string {
  return CV_FOLD_METRIC_NAMES[metric.toLowerCase()] ?? metric.replace(/_/g, ' ').toUpperCase();
}

/**
 * Axis label of a fold: "Fold 2" for a stored "Fold02" (any other stored id is
 * kept as it is), then the dates of the rows it was scored on when the run
 * recorded them, on a second line. `position` is the fold's 1-based place,
 * used only when the run stored no id.
 */
export function cvFoldLabel(
  point: { fold?: string | null; start?: string | null; end?: string | null },
  position: number,
): string {
  const id = (point.fold ?? '').trim();
  const numbered = /^fold\s*0*(\d+)$/i.exec(id);
  const name = numbered ? `Fold ${numbered[1]}` : id || `Fold ${position}`;
  const start = point.start ? outputDay(point.start) : null;
  const end = point.end ? outputDay(point.end) : null;
  if (!start || !end) return name;
  return start === end ? `${name}<br>${start}` : `${name}<br>${start} to ${end}`;
}

/**
 * The per-fold series the CV Folds view can chart for a leaderboard row: one
 * entry per stored metric. A row from a server that sends only the single
 * `cvTrajectory` gives that one metric, with folds numbered in order.
 */
export function cvFoldSeriesByMetric(row: LeaderboardRowDTO | null): Record<string, CvFoldBar[]> {
  if (!row) return {};
  const series: Record<string, CvFoldBar[]> = {};
  for (const [metric, points] of Object.entries(row.cvFolds ?? {})) {
    const bars = (points ?? [])
      .filter((p) => typeof p.value === 'number' && Number.isFinite(p.value))
      .map((p, i) => ({ fold: cvFoldLabel(p, i + 1), value: p.value }));
    if (bars.length > 0) series[metric] = bars;
  }
  if (Object.keys(series).length === 0 && Array.isArray(row.cvTrajectory)) {
    series[row.cvTrajectoryMetric || 'rmse'] = row.cvTrajectory.map((value, i) => ({
      fold: `Fold ${i + 1}`,
      value,
    }));
  }
  return series;
}

/**
 * The metric the CV Folds view shows: the chosen one while the row has it,
 * else the run's own fold metric, else the first stored metric.
 */
export function activeCvFoldMetric(
  series: Record<string, CvFoldBar[]>,
  chosen: string | null,
  preferred?: string | null,
): string | null {
  if (chosen && series[chosen]) return chosen;
  if (preferred && series[preferred]) return preferred;
  return Object.keys(series)[0] ?? null;
}
