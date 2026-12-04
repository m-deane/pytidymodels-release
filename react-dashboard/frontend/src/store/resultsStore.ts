/**
 * Results Store
 * Manages workflow execution results and provides filtering/aggregation
 */

import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import type {
  OutputRow,
  CoefficientRow,
  StatRow,
  ModelStats,
  WorkflowResult,
  ModelFilters,
  MetricSlicerRange,
  RankedModel,
  DateHierarchy,
  AggregationLevel,
  BestNConfig,
} from '../types/modelResults';
import { logger } from '../utils/logger';
import { calculateMetric } from '../utils/metricCalculations';
import type { MetricName } from '../utils/metricCalculations';
import { API_BASE_URL, apiFetch } from '../api/client';
import { IncompleteOutputsError, loadAllOutputs } from '../api/jobOutputs';
import { toast } from '../components/ui/toastStore';
import { rankModelsComposite } from '../utils/modelRanking';

// Export RankingWeights for use in components
export type RankingWeights = {
  test_smape: number;
  test_rsq: number;
  durbin_watson: number;
  max_p_value: number;
};

// ============================================
// Helper Functions
// ============================================

/**
 * Add date hierarchy columns to outputs
 */
export function addDateHierarchy(date: Date): DateHierarchy {
  const month = date.getMonth() + 1;
  const seasonMap: Record<number, 'Winter' | 'Spring' | 'Summer' | 'Fall'> = {
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Spring', 4: 'Spring', 5: 'Spring',
    6: 'Summer', 7: 'Summer', 8: 'Summer',
    9: 'Fall', 10: 'Fall', 11: 'Fall',
  };

  const monthNames = [
    '', 'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December'
  ];

  // Get ISO week number
  const d = new Date(date);
  d.setHours(0, 0, 0, 0);
  d.setDate(d.getDate() + 4 - (d.getDay() || 7));
  const yearStart = new Date(d.getFullYear(), 0, 1);
  const week = Math.ceil((((d.getTime() - yearStart.getTime()) / 86400000) + 1) / 7);

  return {
    date,
    year: date.getFullYear(),
    quarter: Math.ceil(month / 3),
    month,
    week,
    season: seasonMap[month],
    monthName: monthNames[month],
  };
}

/**
 * BR1: whether a result is backed by a live backend job, i.e. its data can be
 * round-tripped by job_id for server-dependent features (SHAP, PDP, feature
 * interactions, What-If scenarios, HTML/PDF report export, prediction
 * intervals, dashboard-snapshot export).
 *
 * A result is server-backed only when it has a real `jobId` AND was not loaded
 * from a JSON export. Imported results carry the full outputs/stats/coefficients
 * (so every CLIENT-side view — tables, charts, leaderboard, comparison — works),
 * but the backend has no corresponding job, so any feature that POSTs the id
 * would 404. Consumers use this to disable those features with an explicit
 * message rather than producing silent 404 failures.
 */
export function serverBacked(
  result: Pick<WorkflowResult, 'jobId' | 'isImported' | 'id'> | null | undefined
): boolean {
  if (!result) return false;
  if (result.isImported) return false;
  // A real backend job id is required. Client-only ids ("import_<ts>") never
  // resolve server-side; require an explicit jobId.
  return typeof result.jobId === 'string' && result.jobId.length > 0;
}

/**
 * Derive model group name from model_id
 * e.g., "linear_reg_sklearn" → "linear", "boost_tree_xgboost" → "boost"
 */
export function deriveModelGroup(modelId: string): string {
  // Guard against null/undefined model_id (can occur during hydration when
  // nested or AutoML results omit the model field for aggregate rows)
  if (!modelId) return 'other';

  // Common model type prefixes in py-tidymodels
  const groupMap: Record<string, string> = {
    linear_reg: 'linear',
    poisson_reg: 'poisson',
    gen_additive_mod: 'gam',
    decision_tree: 'tree',
    rand_forest: 'tree',
    bag_tree: 'tree',
    boost_tree: 'boosted',
    svm_rbf: 'svm',
    svm_linear: 'svm',
    svm_poly: 'svm',
    nearest_neighbor: 'knn',
    mars: 'mars',
    mlp: 'neural',
    arima_reg: 'arima',
    sarimax_reg: 'arima',
    prophet_reg: 'prophet',
    neural_prophet_reg: 'neural_prophet',
    exp_smoothing: 'exponential',
    seasonal_reg: 'seasonal',
    varmax_reg: 'varmax',
    arima_boost: 'hybrid',
    prophet_boost: 'hybrid',
    hybrid_model: 'hybrid',
    panel_reg: 'panel',
    recursive_reg: 'recursive',
    window_reg: 'window',
    manual_reg: 'manual',
    rule_fit: 'rule_fit',
    pls: 'pls',
    null_model: 'baseline',
    naive_reg: 'baseline',
    poisson_bayes: 'bayesian',
    logistic_bayes: 'bayesian',
    tbats_reg: 'tbats',
    theta_reg: 'theta',
    croston_reg: 'croston',
  };

  // Try matching from longest prefix to shortest
  const sortedKeys = Object.keys(groupMap).sort((a, b) => b.length - a.length);
  for (const key of sortedKeys) {
    if (modelId.startsWith(key)) {
      return groupMap[key];
    }
  }

  // Fallback: use first part before underscore
  const parts = modelId.split('_');
  return parts[0] || 'other';
}

/**
 * Extract unique model groups from model stats
 */
export function extractModelGroups(modelStats: ModelStats[]): string[] {
  const groups = new Set<string>();
  for (const stats of modelStats) {
    groups.add(deriveModelGroup(stats.model_id));
  }
  return [...groups].sort();
}

/**
 * Build variable-to-model index from coefficients.
 * Returns a map of model_id -> list of variable names (excluding intercepts).
 */
export function buildVariablesByModel(
  coefficients: CoefficientRow[]
): Record<string, string[]> {
  const byModel: Record<string, Set<string>> = {};

  coefficients.forEach((coef) => {
    const variable = coef.variable?.trim();
    if (!variable) return;
    if (variable === 'Intercept' || variable === '(Intercept)') return;

    if (!byModel[coef.model_id]) {
      byModel[coef.model_id] = new Set();
    }
    byModel[coef.model_id].add(variable);
  });

  const result: Record<string, string[]> = {};
  Object.entries(byModel).forEach(([modelId, vars]) => {
    result[modelId] = [...vars].sort();
  });

  return result;
}

/**
 * Check if a model passes variable filters.
 */
export function modelPassesVariableFilter(
  modelId: string,
  variablesByModel: Record<string, string[]>,
  filters: Partial<ModelFilters>
): boolean {
  const modelVars = variablesByModel[modelId] || [];

  // Include variable filter
  const selectedVars = filters.selectedVariables;
  if (selectedVars && selectedVars.length > 0) {
    const mode = filters.variableFilterMode || 'ANY';
    switch (mode) {
      case 'ANY':
        if (!selectedVars.some((v) => modelVars.includes(v))) return false;
        break;
      case 'ALL':
        if (!selectedVars.every((v) => modelVars.includes(v))) return false;
        break;
      case 'EXACT':
        if (modelVars.length !== selectedVars.length) return false;
        if (!selectedVars.every((v) => modelVars.includes(v))) return false;
        break;
    }
  }

  // Exclude variable filter
  const excludeVars = filters.excludeVariables;
  if (excludeVars && excludeVars.length > 0) {
    if (excludeVars.some((v) => modelVars.includes(v))) return false;
  }

  // Include contains filter
  const includeContains = filters.includeContains?.trim();
  if (includeContains) {
    const patterns = includeContains.split(',').map((p) => p.trim().toLowerCase()).filter(Boolean);
    if (patterns.length > 0) {
      const hasMatch = patterns.some((pattern) =>
        modelVars.some((v) => v.toLowerCase().includes(pattern))
      );
      if (!hasMatch) return false;
    }
  }

  // Exclude contains filter
  const excludeContains = filters.excludeContains?.trim();
  if (excludeContains) {
    const patterns = excludeContains.split(',').map((p) => p.trim().toLowerCase()).filter(Boolean);
    if (patterns.length > 0) {
      const hasExcluded = patterns.some((pattern) =>
        modelVars.some((v) => v.toLowerCase().includes(pattern))
      );
      if (hasExcluded) return false;
    }
  }

  return true;
}

/**
 * Check if variable filters are active
 */
function hasVariableFilters(filters: Partial<ModelFilters>): boolean {
  return !!(
    (filters.selectedVariables && filters.selectedVariables.length > 0) ||
    (filters.excludeVariables && filters.excludeVariables.length > 0) ||
    filters.includeContains?.trim() ||
    filters.excludeContains?.trim()
  );
}

/**
 * Filter outputs by criteria
 */
export function filterOutputs(
  outputs: OutputRow[],
  filters: Partial<ModelFilters>
): OutputRow[] {
  return outputs.filter((row) => {
    if (filters.workflows?.length && !filters.workflows.includes(row.wflow_id)) return false;
    if (filters.groups?.length && row.group && !filters.groups.includes(row.group)) return false;
    if (filters.models?.length && !filters.models.includes(row.model)) return false;
    if (filters.modelGroups?.length && !filters.modelGroups.includes(deriveModelGroup(row.model_id))) return false;
    if (filters.splits?.length && !filters.splits.includes(row.split)) return false;

    if (filters.years?.length && row.date) {
      const year = new Date(row.date).getFullYear();
      if (!filters.years.includes(year)) return false;
    }

    if (filters.months?.length && row.date) {
      const month = new Date(row.date).getMonth() + 1;
      if (!filters.months.includes(month)) return false;
    }

    return true;
  });
}

/**
 * A server MDA stat as a fraction in [0, 1], the unit the stores hold.
 *
 * The server writes MDA in two units, and which one a row is in is fixed by
 * where the row comes from, never by how large the number is:
 *
 * - An engine's own train/test stats (`extract_outputs()`, computed by
 *   `py_parsnip/utils/metrics_utils.py`) are on the 0 to 100 scale. These rows
 *   have split `train` or `test` and name the engine's model type in `model`.
 * - Everything scored with `py_yardstick.mda` is a fraction: the executor's
 *   holdout rows (split `test`, no `model`), CV rows (split `cv`) and
 *   CV-summary rows (no split).
 *
 * So 0.8 on an engine row is 0.8% (0.008), and 0.8 on a yardstick row is 80%.
 */
export function serverMdaFraction(row: StatRow, value: number): number {
  const fromEngine =
    (row.split === 'train' || row.split === 'test') &&
    typeof row.model === 'string' &&
    row.model.length > 0;
  return fromEngine ? value / 100 : value;
}

/**
 * Aggregate model statistics from outputs, stats, and coefficients
 */
export function aggregateModelStats(
  outputs: OutputRow[],
  stats: StatRow[],
  coefficients: CoefficientRow[]
): ModelStats[] {
  // For grouped data, we need to aggregate by model_id + group combination
  // Create a composite key: model_id::group (or just model_id if no group)
  //
  // C4 (2026-07-04): a run with no panel/nested grouping emits its single series
  // under interchangeable "global" labels — the output rows use "-" while the
  // stats dataframe uses "global" (and CV-summary rows may carry null). Treating
  // those as distinct groups split ONE model into two leaderboard rows with
  // conflicting metrics (the visible "2 models" / "Test RMSE 7.00 vs 7.45"
  // artifact). Collapse every global alias to a single canonical (undefined)
  // group so a single-model run renders as exactly one row. Real panel groups
  // (country names, ids, …) are never touched.
  const GLOBAL_GROUP_ALIASES = new Set(['-', 'global']);
  const isGlobalGroup = (group?: string): boolean =>
    !group || GLOBAL_GROUP_ALIASES.has(group.trim().toLowerCase());
  const getCompositeKey = (modelId: string, group?: string): string => {
    return isGlobalGroup(group) ? modelId : `${modelId}::${group}`;
  };

  // Fix mismatched model_ids: CV stats may use wflow_id (e.g., "Basic Recipe_ARIMA")
  // instead of full model_id (e.g., "Basic Recipe_ARIMA | arima_reg").
  // Build a mapping from wflow_id → full model_id using outputs.
  const wflowToModelId = new Map<string, string>();
  for (const o of outputs) {
    if (o.wflow_id && o.model_id && o.model_id !== o.wflow_id) {
      wflowToModelId.set(o.wflow_id, o.model_id);
    }
  }

  // wflow_id -> the model_id its outputs carry (including the equal case). Runs
  // saved before the CV ids were aligned key their CV rows "<wflow> | <type>"
  // while a standard/global fit's outputs use the bare wflow_id; without this
  // remap each such CV row became a phantom selector entry with no outputs.
  const outputIdByWflow = new Map<string, string>();
  for (const o of outputs) {
    if (o.wflow_id && o.model_id && !outputIdByWflow.has(o.wflow_id)) {
      outputIdByWflow.set(o.wflow_id, o.model_id);
    }
  }

  // Remap stats with orphaned model_ids (matching a wflow_id but not a full model_id)
  const outputModelIds = new Set(outputs.map((o) => o.model_id));
  const remappedStats = stats.map((s) => {
    // Some result shapes (CV-summary / rank rows, or runs with no per-row outputs)
    // carry NO model_id at all — only wflow_id + group + model. Without an id these
    // rows are dropped from the composite-key build below, which collapses the whole
    // model list to empty. The group filter still offers the groups (built from
    // stats.group), so the user sees countries in the filter but ZERO models under
    // any of them. Fall back to wflow_id so each (workflow, group) still aggregates
    // into a model entry that carries its group.
    const wflowId = (s as { wflow_id?: string }).wflow_id;
    if (!s.model_id && wflowId) {
      return { ...s, model_id: wflowId };
    }
    if (s.model_id && !outputModelIds.has(s.model_id)) {
      const byWflow = wflowId ? outputIdByWflow.get(wflowId) : undefined;
      if (byWflow) return { ...s, model_id: byWflow };
      if (wflowToModelId.has(s.model_id)) {
        return { ...s, model_id: wflowToModelId.get(s.model_id)! };
      }
    }
    return s;
  });

  // Get unique composite keys from outputs and stats
  // Filter out rows with null/undefined model_id (can occur during hydration
  // for nested aggregate rows or AutoML summary rows where model is absent)
  const outputKeys = outputs.filter((o) => o.model_id).map((o) => getCompositeKey(o.model_id, o.group));
  const statsKeys = remappedStats
    .filter((s) => s.model_id)
    .map((s) => getCompositeKey(s.model_id, (s as { group?: string }).group));
  const compositeKeys = [...new Set([...outputKeys, ...statsKeys].filter(Boolean))];

  // If no keys found, return empty array
  if (compositeKeys.length === 0) {
    logger.warn('aggregateModelStats: No model IDs found in outputs or stats');
    return [];
  }

  return compositeKeys.map((compositeKey) => {
    // Parse the composite key back to model_id and group
    const [modelId, group] = compositeKey.includes('::')
      ? compositeKey.split('::')
      : [compositeKey, undefined];

    // Filter by both model_id and group
    const modelOutputs = outputs.filter((o) =>
      o.model_id === modelId && (group === undefined || o.group === group)
    );
    const statGroupOf = (s: StatRow): string | undefined | null => (s as { group?: string | null }).group;
    const modelStats = remappedStats.filter((s) => {
      if (s.model_id !== modelId) return false;
      if (group === undefined) return true;
      const statGroup = statGroupOf(s);
      // Include stats that match the group OR have no group (e.g. CV metrics are global)
      return statGroup === group || statGroup == null;
    });
    // A real group's own stats. Group-less rows are model-level (formula,
    // engine, hyperparameters, CV of a model fitted on all groups); their
    // train/test scores describe the pooled series, not this group.
    const ownStats =
      group === undefined ? modelStats : modelStats.filter((s) => statGroupOf(s) === group);
    const modelCoefs = coefficients.filter((c) =>
      c.model_id === modelId && (group === undefined || (c as { group?: string }).group === group)
    );

    const firstOutput = modelOutputs[0];
    const firstStat = modelStats[0];
    const trainOutputs = modelOutputs.filter((o) => o.split === 'train');
    const testOutputs = modelOutputs.filter((o) => o.split === 'test');

    // Calculate metrics from outputs (only if we have outputs).
    // UX-1: prediction-only rows carry NaN actuals (the backend emits null
    // ground truth for forecast / global-fit test splits). Drop those pairs
    // before computing metrics so a missing actual never contributes to the
    // recomputed RMSE/MAE/R². calculateMetric also skips NaN internally, but
    // filtering here also lets us detect the "no real actuals" case below and
    // prefer the authoritative backend stat instead of a degenerate value.
    const isReal = (v: number): boolean => typeof v === 'number' && !Number.isNaN(v);

    // A pair also needs a real fitted value: lag-based models leave their
    // first training rows unfitted (NaN from a live run, null from a stored
    // one), and `actual - null` is the whole actual.
    const trainPairs = trainOutputs.filter((o) => isReal(o.actuals) && isReal(o.fitted));
    const trainActuals = trainPairs.map((o) => o.actuals);
    const trainFitted = trainPairs.map((o) => o.fitted);
    const testPairs = testOutputs.filter((o) => isReal(o.actuals) && isReal(o.fitted));
    const testActuals = testPairs.map((o) => o.actuals);
    const testFitted = testPairs.map((o) => o.fitted);

    // Whether the splits contain any real ground truth. When false (e.g. a
    // forecast/global-fit test split that lacks actuals), we must NOT recompute
    // metrics from outputs — fall back to the backend-reported stat.
    const hasRealTrainActuals = trainActuals.length > 0;
    const hasRealTestActuals = testActuals.length > 0;

    // Every server stat enters the model row through getStatValue or
    // unsplitMean below, and both read it with inStoreUnit, so an MDA is a
    // fraction before any averaging across groups (see serverMdaFraction).
    const inStoreUnit = (row: StatRow, value: number): number =>
      row.metric === 'mda' ? serverMdaFraction(row, value) : value;

    // Get stats from stats dataframe
    // When multiple entries match (e.g., multiple groups with same split), aggregate by mean.
    // Prefer an authoritative per-split `value`; fall back to the CV-summary `mean`
    // (rank rows store the metric under `mean`, with value/split null) so these
    // results still display their metrics instead of showing 0.
    const getStatValue = (
      metric: string,
      split?: string,
      scope: 'any' | 'own' = 'any',
    ): number | undefined => {
      const matched = (scope === 'own' ? ownStats : modelStats).filter(
        (s) => s.metric === metric && (!split || s.split === split)
      );
      if (matched.length === 0) return undefined;
      const direct = matched
        .filter((s) => typeof s.value === 'number')
        .map((s) => inStoreUnit(s, s.value as number));
      const pool = direct.length > 0
        ? direct
        : matched
            .filter((s) => typeof s.mean === 'number')
            .map((s) => inStoreUnit(s, s.mean as number));
      if (pool.length === 0) return undefined;
      if (pool.length === 1) return pool[0];
      return pool.reduce((acc, v) => acc + v, 0) / pool.length;
    };

    // Get formula from stats
    const formulaStat = modelStats.find((s) => s.metric === 'formula');
    const formula = typeof formulaStat?.value === 'string' ? formulaStat.value : undefined;

    // Calculate coefficient stats. Engines without frequentist significance
    // stats (rand_forest, prophet_reg, hybrid_*, causal_forest, etc.) emit
    // p_value/vif as np.nan, which the backend sanitizes to JSON `null` on
    // disk (RFC 8259) — so `null !== undefined` alone lets those rows through
    // as if they were real numbers. Math.max/Math.min/`<` then coerce `null`
    // to `0`, fabricating "maximally significant" / "zero VIF" stats. Require
    // an actual finite number so null (and any stray NaN) is excluded.
    const isFiniteNumber = (v: unknown): v is number => typeof v === 'number' && !Number.isNaN(v);
    const pValues = modelCoefs.map((c) => c.p_value).filter(isFiniteNumber);
    const vifValues = modelCoefs.map((c) => c.vif).filter(isFiniteNumber);

    // Get model and wflow_id from outputs or stats
    const model = firstOutput?.model || (firstStat as { model?: string })?.model || '';
    const wflow_id = firstOutput?.wflow_id || (firstStat as { wflow_id?: string })?.wflow_id || '';

    // For grouped results without outputs, we rely entirely on stats
    const hasOutputs = modelOutputs.length > 0;

    // C4 (2026-07-04): the executor's evaluate pass now emits split='test' stat
    // rows (backend B2). Prefer those authoritative server metrics for the test
    // columns; fall back to the client-side recompute from real test actuals,
    // then to any non-split stat, so older jobs with no test rows still render.
    // Preferring the server test row also removes the train-vs-test metric
    // disagreement that let a single model surface as two rows with conflicting
    // numbers (the C4 duplicate-model artifact).
    const unsplitMean = (metric: string): number | undefined => {
      const matched = modelStats.filter(
        (s) => s.metric === metric && (s.split === undefined || s.split === null)
      );
      const pool = matched
        .map((s) => ({ row: s, raw: typeof s.value === 'number' ? s.value : s.mean }))
        .filter((e): e is { row: StatRow; raw: number } => typeof e.raw === 'number' && Number.isFinite(e.raw))
        .map((e) => inStoreUnit(e.row, e.raw));
      if (pool.length === 0) return undefined;
      if (pool.length === 1) return pool[0];
      return pool.reduce((acc, v) => acc + v, 0) / pool.length;
    };

    const preferServerTestMetric = (
      statKeys: string[],
      recomputeMetric: MetricName,
    ): { value: number | null; provenance: 'holdout' | 'recomputed_holdout' | 'cv_mean' | 'missing' } => {
      for (const k of statKeys) {
        // A group's holdout score is its own test stat, never the pooled one.
        const serverTest = getStatValue(k, 'test', 'own');
        if (typeof serverTest === 'number' && Number.isFinite(serverTest)) {
          return { value: serverTest, provenance: 'holdout' };
        }
      }
      if (hasOutputs && hasRealTestActuals) {
        const recomputed = calculateMetric(testActuals, testFitted, recomputeMetric);
        // A genuine 0 is a real score. Only non-finite results are missing.
        if (typeof recomputed === 'number' && Number.isFinite(recomputed)) {
          return { value: recomputed, provenance: 'recomputed_holdout' };
        }
      }
      for (const k of statKeys) {
        const cv = getStatValue(k, 'cv') ?? unsplitMean(k);
        if (typeof cv === 'number' && Number.isFinite(cv)) {
          return { value: cv, provenance: 'cv_mean' };
        }
      }
      return { value: null, provenance: 'missing' };
    };

    return {
      model_id: modelId,
      model,
      wflow_id,
      group,
      formula,

      // Train metrics - recompute from outputs only when real actuals exist;
      // otherwise fall back to the backend-reported stat of this model/group
      // (UX-1). Missing stays undefined (shown as a dash), not 0.
      train_rmse: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'rmse') : getStatValue('rmse', 'train', 'own'),
      train_mae: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'mae') : getStatValue('mae', 'train', 'own'),
      train_mape: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'mape') : getStatValue('mape', 'train', 'own'),
      train_smape: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'smape') : getStatValue('smape', 'train', 'own'),
      train_rsq: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'rsq') : (getStatValue('rsq', 'train', 'own') ?? getStatValue('r_squared', 'train', 'own')),
      train_mda: (hasOutputs && hasRealTrainActuals) ? calculateMetric(trainActuals, trainFitted, 'mda') : getStatValue('mda', 'train', 'own'),

      // Test/CV metrics - prefer server split='test' stats, then recompute from
      // real test actuals, then any non-split stat (see preferServerTestMetric).
      // For prediction-only splits (forecast/global-fit with null actuals) the
      // recompute is skipped so coerced zeros never distort ranking (UX-1).
      ...(() => {
        const rmse = preferServerTestMetric(['rmse'], 'rmse');
        const mae = preferServerTestMetric(['mae'], 'mae');
        const mape = preferServerTestMetric(['mape'], 'mape');
        const smape = preferServerTestMetric(['smape'], 'smape');
        const rsq = preferServerTestMetric(['rsq', 'r_squared'], 'rsq');
        const mda = preferServerTestMetric(['mda'], 'mda');
        return {
          test_rmse: rmse.provenance === 'cv_mean' ? null : rmse.value,
          test_mae: mae.provenance === 'cv_mean' ? null : mae.value,
          test_mape: mape.provenance === 'cv_mean' ? null : mape.value,
          test_smape: smape.provenance === 'cv_mean' ? null : smape.value,
          test_rsq: rsq.provenance === 'cv_mean' ? null : rsq.value,
          test_mda: mda.provenance === 'cv_mean' ? null : mda.value,
          test_rmse_provenance: rmse.provenance,
          test_mae_provenance: mae.provenance,
          test_mape_provenance: mape.provenance,
          test_smape_provenance: smape.provenance,
          test_rsq_provenance: rsq.provenance,
          test_mda_provenance: mda.provenance,
          cv_rmse: getStatValue('rmse', 'cv') ?? (rmse.provenance === 'cv_mean' ? rmse.value ?? undefined : undefined),
          cv_mae: getStatValue('mae', 'cv') ?? (mae.provenance === 'cv_mean' ? mae.value ?? undefined : undefined),
          cv_mape: getStatValue('mape', 'cv') ?? (mape.provenance === 'cv_mean' ? mape.value ?? undefined : undefined),
          cv_smape: getStatValue('smape', 'cv') ?? (smape.provenance === 'cv_mean' ? smape.value ?? undefined : undefined),
          cv_rsq: getStatValue('rsq', 'cv') || getStatValue('r_squared', 'cv') || (rsq.provenance === 'cv_mean' ? rsq.value ?? undefined : undefined),
          cv_mda: getStatValue('mda', 'cv') ?? (mda.provenance === 'cv_mean' ? mda.value ?? undefined : undefined),
        };
      })(),

      // Diagnostics from stats
      durbin_watson: getStatValue('durbin_watson'),
      ljung_box_pvalue: getStatValue('ljung_box_p'),
      jarque_bera_pvalue: getStatValue('jarque_bera_p'),
      shapiro_wilk_p: getStatValue('shapiro_wilk_p'),
      breusch_pagan_p: getStatValue('breusch_pagan_p'),
      aic: getStatValue('aic'),
      bic: getStatValue('bic'),

      // Model fit diagnostics
      adj_rsq: getStatValue('adj_rsq') || getStatValue('rsq_adj'),
      rse: getStatValue('rse'),

      // Coefficient stats
      max_p_value: pValues.length > 0 ? Math.max(...pValues) : undefined,
      min_p_value: pValues.length > 0 ? Math.min(...pValues) : undefined,
      mean_p_value: pValues.length > 0 ? pValues.reduce((a, b) => a + b, 0) / pValues.length : undefined,
      max_vif: vifValues.length > 0 ? Math.max(...vifValues) : undefined,
      mean_vif: vifValues.length > 0 ? vifValues.reduce((a, b) => a + b, 0) / vifValues.length : undefined,
      num_significant_coefs: pValues.filter((p) => p < 0.05).length,

      // Sample sizes
      n_obs_train: trainOutputs.length,
      n_obs_test: testOutputs.length,
      n_params: modelCoefs.length,

      // Hyperparameters from hyperparam_* stat rows
      parameters: (() => {
        const hpStats = modelStats.filter(s => s.metric?.startsWith('hyperparam_'));
        if (hpStats.length === 0) return undefined;
        const params: Record<string, unknown> = {};
        for (const hp of hpStats) {
          const key = hp.metric.replace('hyperparam_', '');
          params[key] = hp.value;
        }
        return JSON.stringify(params);
      })(),

      // Engine from stats
      engine: (() => {
        const engineStat = modelStats.find(s => s.metric === 'engine');
        return typeof engineStat?.value === 'string' ? engineStat.value : undefined;
      })(),
      model_type: model,
    };
  });
}

/**
 * Weighted composite of sMAPE, R², Durbin-Watson and the largest coefficient
 * p-value, each scored 0 to 1. A component the model has no value for is left
 * out of both the weighted sum and the total weight, so a missing diagnostic
 * is never scored as a perfect one. NaN when no weighted component has a
 * value. This is not the default rank: see `rankModels`.
 */
export function calculateRankScore(
  stats: ModelStats,
  weights: RankingWeights
): number {
  const holdout = (provenance?: string) =>
    provenance === 'holdout' || provenance === 'recomputed_holdout';
  const real = (v: number | null | undefined): v is number =>
    typeof v === 'number' && Number.isFinite(v);
  if (weights.test_smape > 0 && !holdout(stats.test_smape_provenance)) return Number.NaN;
  if (weights.test_rsq > 0 && !holdout(stats.test_rsq_provenance)) return Number.NaN;

  const components: Array<{ weight: number; score: number | null }> = [
    {
      weight: weights.test_smape,
      score: real(stats.test_smape) ? 1 - Math.min(stats.test_smape / 20, 1) : null,
    },
    { weight: weights.test_rsq, score: real(stats.test_rsq) ? Math.max(0, stats.test_rsq) : null },
    {
      weight: weights.durbin_watson,
      score: real(stats.durbin_watson)
        ? 1 - Math.min(Math.abs(stats.durbin_watson - 2), 2) / 2
        : null,
    },
    {
      weight: weights.max_p_value,
      score: real(stats.max_p_value) ? 1 - Math.min(Math.max(stats.max_p_value, 0), 1) : null,
    },
  ];

  let weighted = 0;
  let totalWeight = 0;
  for (const { weight, score } of components) {
    if (weight <= 0 || score === null) continue;
    weighted += score * weight;
    totalWeight += weight;
  }
  return totalWeight === 0 ? Number.NaN : weighted / totalWeight;
}

/**
 * Rank models on the default rule: the equal-weight mean of each model's
 * normalised ranks on RMSE, MAE and MAPE, from test rows (then CV, then
 * train, when no model has the earlier ones). One rule for the podium,
 * Summary Statistics, the heatmap, the leaderboard's default and the What-If /
 * Optimise default model. See `utils/modelRanking.ts`.
 */
export function rankModels(modelStats: ModelStats[]): RankedModel[] {
  return rankModelsComposite(modelStats).ranked;
}

/**
 * Compute group outliers for a result.
 * Returns group names where test RMSE > median + 2 * SD.
 */
export function computeGroupOutliers(modelStats: ModelStats[]): { outliers: string[]; median: number; sd: number } {
  // Only consider stats that have a group and a valid test_rmse
  const groupedStats = modelStats.filter(
    (s) => s.group && typeof s.test_rmse === 'number' && s.test_rmse > 0
  );

  if (groupedStats.length < 3) {
    return { outliers: [], median: 0, sd: 0 };
  }

  const rmseValues = groupedStats.map((s) => s.test_rmse as number);
  const sorted = [...rmseValues].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  const mean = rmseValues.reduce((a, b) => a + b, 0) / rmseValues.length;
  const variance = rmseValues.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / rmseValues.length;
  const sd = Math.sqrt(variance);

  const threshold = median + 2 * sd;
  const outliers = groupedStats
    .filter((s) => (s.test_rmse as number) > threshold)
    .map((s) => s.group as string);

  return { outliers, median, sd };
}

// ============================================
// Store Interface
// ============================================

export interface ResultsState {
  // Results data
  results: WorkflowResult[];
  activeResultId: string | null;

  // Hydration state (Task 1: Results persistence)
  hydrated: boolean;
  restoredJobCount: number;
  /** Stored runs that could not be restored, each with the reason. */
  unrestoredRuns: UnrestoredRun[];

  // Group outlier detection (Task 4)
  groupOutliers: Record<string, string[]>;

  // Persisted filter state
  savedFilters: ModelFilters;
  savedBestN: BestNConfig;

  // Actions
  addResult: (result: WorkflowResult) => void;
  removeResult: (id: string) => void;
  setActiveResult: (id: string | null) => void;
  clearResults: () => void;
  setSavedFilters: (filters: ModelFilters) => void;
  setSavedBestN: (config: BestNConfig) => void;

  // Import results from JSON file (or CSV bundle records with optional jobId)
  importResultFromJSON: (
    json: unknown,
    options?: { jobId?: string; name?: string }
  ) => WorkflowResult | null;

  // Hydration (Task 1)
  hydrateFromHistory: () => Promise<void>;
  /**
   * Fetch a run hydration left out again. Resolves true when the run is now
   * in `results`; on failure the run stays listed and is reported again.
   */
  retryRestoreRun: (jobId: string) => Promise<boolean>;
  /** Stop listing a run that was not restored. */
  dismissUnrestoredRun: (jobId: string) => void;

  // Group outlier detection (Task 4)
  getGroupOutliers: (resultId: string) => string[];
  getGroupOutlierDetail: (resultId: string, groupName: string) => { rmse: number; median: number; pctAbove: number } | null;

  // Computed
  getActiveResult: () => WorkflowResult | undefined;
  getFilteredOutputs: (filters: Partial<ModelFilters>) => OutputRow[];
  getFilteredStats: (filters: Partial<ModelFilters>) => ModelStats[];
  getRankedModels: (filters: Partial<ModelFilters>) => RankedModel[];
  getFilterOptions: () => WorkflowResult['filterOptions'] | null;
  getCascadedFilterOptions: (filters: Partial<ModelFilters>) => WorkflowResult['filterOptions'] | null;

  // Metric slicer ranges
  getMetricSlicerRanges: (metrics: string[]) => MetricSlicerRange[];
  filterByMetricSlicers: (
    modelStats: ModelStats[],
    slicers: MetricSlicerRange[]
  ) => ModelStats[];

  // Aggregation
  /**
   * Per-period metric for each model. Keyed by `model_id`, or by
   * `${model_id}::${group}` when the output rows carry a real group (a nested
   * run), so each series of a model keeps its own row instead of being pooled.
   * Rows already averaged across groups (Grouped Analysis) carry no group and
   * give one key per model.
   */
  aggregateByPeriod: (
    outputs: OutputRow[],
    level: AggregationLevel,
    metric: string
  ) => Record<string, Record<string, number>>;
}

// ============================================
// Default Values
// ============================================

const defaultFilters: ModelFilters = {
  workflows: [],
  groups: [],
  models: [],
  modelTypes: [],
  modelGroups: [],
  splits: [],
  years: [],
  months: [],
  selectedVariables: [],
  excludeVariables: [],
  variableFilterMode: 'ANY',
  includeContains: '',
  excludeContains: '',
};

const defaultBestN: BestNConfig = {
  n: 5,
  metric: 'test_rmse',
  enabled: false,
  split: 'test',
};

// ============================================
// Store Implementation
// ============================================

// P2: race-safe guard against StrictMode double-invoke. The store's `hydrated`
// flag is only set after async work completes, so two simultaneous callers
// can both pass the `state.hydrated` check before either sets it. We track
// the in-flight hydration here at module scope so the second call short-
// circuits to the same Promise.
let _hydrationPromise: Promise<void> | null = null;

// ============================================
// Imported-result persistence (H-P1-46)
// ============================================
//
// Results added through Import JSON have no backend job to re-fetch, so a
// full-page switch between the Classic shell and the Spatial Hub used to lose
// them. They are mirrored into IndexedDB (too large for localStorage) and
// restored on hydration. Every call fails open: with no IndexedDB (private
// window, tests) or a quota error, imported results simply behave as before.

const IMPORTED_DB = 'results-imported';
const IMPORTED_STORE = 'imported';

function openImportedDb(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') {
        resolve(null);
        return;
      }
      const req = indexedDB.open(IMPORTED_DB, 1);
      req.onupgradeneeded = () => {
        req.result.createObjectStore(IMPORTED_STORE, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function withImportedStore<T>(
  mode: IDBTransactionMode,
  run: (store: IDBObjectStore) => IDBRequest<T> | void,
): Promise<T | undefined> {
  const db = await openImportedDb();
  if (!db) return undefined;
  return new Promise<T | undefined>((resolve) => {
    try {
      const tx = db.transaction(IMPORTED_STORE, mode);
      const req = run(tx.objectStore(IMPORTED_STORE));
      tx.oncomplete = () => {
        db.close();
        resolve(req ? (req.result as T) : undefined);
      };
      tx.onerror = () => {
        db.close();
        resolve(undefined);
      };
      tx.onabort = () => {
        db.close();
        resolve(undefined);
      };
    } catch {
      db.close();
      resolve(undefined);
    }
  });
}

function persistImportedResult(result: WorkflowResult): void {
  void withImportedStore('readwrite', (store) => {
    store.put(result);
  }).catch(() => undefined);
}

function forgetImportedResult(id: string): void {
  void withImportedStore('readwrite', (store) => {
    store.delete(id);
  }).catch(() => undefined);
}

function forgetAllImportedResults(): void {
  void withImportedStore('readwrite', (store) => {
    store.clear();
  }).catch(() => undefined);
}

async function loadImportedResults(): Promise<WorkflowResult[]> {
  const rows = await withImportedStore<WorkflowResult[]>('readonly', (store) => store.getAll());
  return Array.isArray(rows) ? rows : [];
}

/** What hydration and a retry need to know about a stored run. */
export interface StoredRunRef {
  id: string;
  name?: string;
  timestamp: Date | string;
  tuningMethod?: string;
  primaryMetric?: string;
}

/**
 * A stored run that could not be restored. The dashboard does not show a run
 * in part, so the run is left out; it is listed here, and reported through a
 * notification, until a retry restores it or the user dismisses it.
 */
export interface UnrestoredRun extends StoredRunRef {
  /** The run's display name. */
  name: string;
  /** Why it was not restored, in words a user can act on. */
  reason: string;
}

// A 404 means the result is genuinely gone server-side — retrying with
// backoff is pointless and produces console noise. The HTTP status is carried
// on the thrown error so a caller can tell "gone" (terminal, prune) from a
// transient failure (retry).
class HydrationFetchError extends Error {
  status: number;
  constructor(status: number) {
    super(String(status));
    this.status = status;
  }
}

const fetchJson = (url: string) =>
  apiFetch(url).then((r) => {
    if (!r.ok) throw new HydrationFetchError(r.status);
    return r.json();
  });

/** The name a stored run with no name of its own is listed under. */
function unnamedRunName(timestamp: StoredRunRef['timestamp']): string {
  return `Run ${new Date(timestamp).toLocaleString()}`;
}

function storedRunName(job: StoredRunRef): string {
  return job.name || unnamedRunName(job.timestamp);
}

/**
 * Title of the "not restored" notification. A run the user named is quoted;
 * one known only by its time is described by that time, without the word
 * "Run" twice.
 */
export function notRestoredTitle(run: { name: string; timestamp: StoredRunRef['timestamp'] }): string {
  if (!run.name || run.name === unnamedRunName(run.timestamp)) {
    return `The run from ${new Date(run.timestamp).toLocaleString()} was not restored`;
  }
  return `Run "${run.name}" was not restored`;
}

/** Whether the server said the run's results no longer exist. */
function isGone(error: unknown): boolean {
  const status = (error as { status?: number })?.status;
  return status === 404 || status === 410;
}

/** Why a stored run could not be fetched, for the notification. */
function restoreFailureReason(error: unknown): string {
  if (error instanceof IncompleteOutputsError) return error.message;
  const status = (error as { status?: number })?.status;
  if (status === 0) {
    return 'The server could not be reached when asked for its results. Check the connection and try again.';
  }
  if (typeof status === 'number') {
    return `The server answered HTTP ${status} when asked for its results. Try again.`;
  }
  const detail = error instanceof Error && error.message ? error.message : String(error);
  return `Its results could not be fetched (${detail}). Check the connection and try again.`;
}

/**
 * Fetch one stored run whole: every output row, coefficients, stats, errors
 * and selected features. Throws when any required part cannot be fetched; an
 * `IncompleteOutputsError` when only some output pages arrived.
 */
async function fetchStoredRun(
  job: StoredRunRef,
): Promise<{ result: WorkflowResult; outliers: string[] }> {
  const jobId = job.id;
  // Outputs are paged until the run's `total` rows are loaded.
  const [outputs, coefficients, stats, workflowErrors] = await Promise.all([
    loadAllOutputs<OutputRow>((offset, limit) =>
      fetchJson(
        `${API_BASE_URL}/results/${jobId}/outputs?limit=${limit}${offset > 0 ? `&offset=${offset}` : ''}`,
      ),
    ),
    fetchJson(`${API_BASE_URL}/results/${jobId}/coefficients`),
    fetchJson(`${API_BASE_URL}/results/${jobId}/stats`),
    fetchJson(`${API_BASE_URL}/results/${jobId}/errors`).catch(() => []),
  ]);
  let selectedFeatures: WorkflowResult['selectedFeatures'];
  try {
    const sfResp = await fetchJson(
      `${API_BASE_URL}/results/${jobId}/selected-features`
    );
    const raw = (sfResp as { selected_features?: unknown })?.selected_features ?? sfResp;
    if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
      selectedFeatures = raw as WorkflowResult['selectedFeatures'];
    }
  } catch {
    selectedFeatures = undefined;
  }

  const mappedOutputs = outputs.map((o) => ({
    ...o,
    split: o.split as 'train' | 'test' | 'forecast' | 'resample',
  }));
  const mappedCoefficients = (coefficients as CoefficientRow[]).map((c) => ({
    ...c,
    coefficient: c.estimate ?? c.coefficient,
  }));
  const mappedStats = (stats as StatRow[]).map((s) => ({
    ...s,
    split: s.split as 'train' | 'test' | 'cv' | 'resample' | undefined,
  }));

  // Aggregate model stats
  const modelStats = aggregateModelStats(mappedOutputs, mappedStats, mappedCoefficients);

  // Build filter options
  const workflows = [...new Set(mappedOutputs.map((o) => o.wflow_id))];
  const groups = [...new Set(mappedOutputs.map((o) => o.group).filter((g): g is string => !!g))];
  const modelNames = [...new Set(mappedOutputs.map((o) => o.model))];
  const splits = [...new Set(mappedOutputs.map((o) => o.split))];
  const years = [...new Set(mappedOutputs.filter((o) => o.date).map((o) => new Date(o.date!).getFullYear()))];
  const months = [...new Set(mappedOutputs.filter((o) => o.date).map((o) => new Date(o.date!).getMonth() + 1))];

  const result: WorkflowResult = {
    id: jobId,
    name: storedRunName(job),
    jobId,
    timestamp: new Date(job.timestamp),
    ...(job.primaryMetric ? { primaryMetric: job.primaryMetric } : {}),
    outputs: mappedOutputs,
    coefficients: mappedCoefficients,
    stats: mappedStats,
    selectedFeatures,
    modelStats,
    workflowErrors: Array.isArray(workflowErrors) ? workflowErrors : [],
    // A1: the live run stamps 'provenance-v1'; the backend never
    // sends it. Restore it only when the stored stats carry
    // server-computed holdout (split='test') scores, so jobs saved
    // before the contract still show the rerun banner.
    ...(modelStats.some((m) => m.test_rmse_provenance === 'holdout')
      ? { rankingContract: 'provenance-v1' as const }
      : {}),
    groupColumns: groups.length > 0 ? ['group'] : undefined,
    config: {
      cvFolds: 5,
      tuningMethod: job.tuningMethod || 'grid',
      metrics: ['rmse', 'rsq', 'mae'],
    },
    filterOptions: {
      workflows,
      groups,
      models: modelNames,
      modelTypes: [],
      modelGroups: [],
      splits,
      years: years.sort((a, b) => a - b),
      months: months.sort((a, b) => a - b),
    },
  };

  return { result, outliers: computeGroupOutliers(modelStats).outliers };
}

/**
 * Tell the user a stored run was not restored: which run, why, and a Retry.
 * It is an error notification, so it stays until it is dismissed.
 */
function notifyNotRestored(run: UnrestoredRun): void {
  toast.error(notRestoredTitle(run), run.reason, {
    label: 'Retry',
    onClick: () => {
      void useResultsStore.getState().retryRestoreRun(run.id);
    },
  });
}

/** Reset hydration state between tests. Call in afterEach/afterAll in test files that exercise hydrateFromHistory. */
export function _resetHydrationStateForTests(): void {
  _hydrationPromise = null;
  _rankedModelsCache = null;
}

// ============================================
// getRankedModels memo cache
// ============================================
//
// PERF: getRankedModels() runs getFilteredStats() (a filter pass over
// result.modelStats) followed by rankModels() (a `.map` clone + `.sort` +
// rank-assignment). It is called on every render of ModelComparisonTabNew /
// WhatIfPanel. The underlying aggregation is already memoized once per result
// (result.modelStats is built at addResult / hydrate / import time), but the
// filter + sort + rank pass re-runs every call and returns a fresh array each
// time, defeating the downstream useMemo identity checks.
//
// We cache the ranked output keyed by the active result id, a stable signature
// of the applied filters. As long as
// neither changes, getRankedModels() returns the SAME array reference,
// so a sort click or unrelated parent re-render does not re-sort from scratch.
interface RankedModelsCacheEntry {
  resultId: string | null;
  filtersKey: string;
  value: RankedModel[];
}

let _rankedModelsCache: RankedModelsCacheEntry | null = null;

/**
 * Build a stable, order-independent signature for a partial ModelFilters object.
 * Only the fields that getFilteredStats actually reads are included; array
 * fields are sorted so that equivalent selections collapse to the same key.
 */
function rankedFiltersSignature(filters: Partial<ModelFilters>): string {
  const norm = (arr: unknown): string => {
    if (!Array.isArray(arr) || arr.length === 0) return '';
    return [...(arr as (string | number)[])].map(String).sort().join('|');
  };
  return [
    norm(filters.workflows),
    norm(filters.groups),
    norm(filters.models),
    norm(filters.modelGroups),
    // Variable filters change which models pass getFilteredStats.
    norm(filters.selectedVariables),
    norm(filters.excludeVariables),
    filters.variableFilterMode ?? '',
    filters.includeContains ?? '',
    filters.excludeContains ?? '',
  ].join('::');
}

/** Reset the ranked-models memo cache. Call in tests that mutate store results. */
export function _resetRankedModelsCacheForTests(): void {
  _rankedModelsCache = null;
}

export const useResultsStore = create<ResultsState>()(
  persist(
    (set, get) => ({
      // State
      results: [],
      activeResultId: null,
      hydrated: false,
      restoredJobCount: 0,
      unrestoredRuns: [],
      groupOutliers: {},
      savedFilters: defaultFilters,
      savedBestN: defaultBestN,

      // Actions
      setSavedFilters: (filters) => {
        set({ savedFilters: filters });
      },

      setSavedBestN: (config) => {
        set({ savedBestN: config });
      },

      addResult: (result) => {
        // PERF: a new result invalidates any cached ranked-models array even if
        // it reuses an id (e.g. re-run with the same job id).
        _rankedModelsCache = null;
        // Compute group outliers for this result
        const { outliers } = computeGroupOutliers(result.modelStats);

        // Auto-detect groupColumns from group values in model stats and outputs
        if (!result.groupColumns) {
          const groups = result.filterOptions?.groups || [];
          if (groups.length > 0) {
            // Infer group columns from the output data keys that contain group-like info
            // The primary group column is 'group' in the OutputRow interface
            result.groupColumns = ['group'];
          }
        }

        if (result.isImported) persistImportedResult(result);
        set((state) => ({
          results: [...state.results, result],
          activeResultId: result.id,
          groupOutliers: { ...state.groupOutliers, [result.id]: outliers },
          // Reset variable filters from previous runs to prevent stale filters
          // from hiding all outputs when variable names differ between runs
          savedFilters: {
            ...state.savedFilters,
            selectedVariables: [],
            excludeVariables: [],
            includeContains: '',
            excludeContains: '',
          },
        }));
      },

      removeResult: (id) => {
        _rankedModelsCache = null;
        forgetImportedResult(id);
        set((state) => {
          const { [id]: _, ...remainingOutliers } = state.groupOutliers;
          return {
            results: state.results.filter((r) => r.id !== id),
            activeResultId: state.activeResultId === id ? null : state.activeResultId,
            groupOutliers: remainingOutliers,
          };
        });
      },

      setActiveResult: (id) => {
        set((state) => ({
          activeResultId: id,
          // Reset variable filters when switching results to prevent stale
          // variable names from a different run filtering out all outputs
          savedFilters: {
            ...state.savedFilters,
            selectedVariables: [],
            excludeVariables: [],
            includeContains: '',
            excludeContains: '',
          },
        }));
      },

      clearResults: () => {
        _rankedModelsCache = null;
        forgetAllImportedResults();
        set({ results: [], activeResultId: null, groupOutliers: {}, unrestoredRuns: [] });
      },

      importResultFromJSON: (
        json: unknown,
        options?: { jobId?: string; name?: string }
      ): WorkflowResult | null => {
        try {
          // Accept either { outputs, stats, coefficients } or { metadata, data: { outputs, stats, coefficients } }
          // Also accept { data: [...] } from per-item exports
          const raw = json as Record<string, unknown>;
          let outputs: OutputRow[] = [];
          let stats: StatRow[] = [];
          let coefficients: CoefficientRow[] = [];

          // Detect format
          if (raw.outputs && Array.isArray(raw.outputs)) {
            // Direct format: { outputs, stats, coefficients }
            outputs = raw.outputs as OutputRow[];
            stats = (raw.stats as StatRow[]) || [];
            coefficients = (raw.coefficients as CoefficientRow[]) || [];
          } else if (raw.data && typeof raw.data === 'object' && !Array.isArray(raw.data)) {
            // Wrapped format: { metadata, data: { outputs, stats, coefficients } }
            const data = raw.data as Record<string, unknown>;
            outputs = (data.outputs as OutputRow[]) || [];
            stats = (data.stats as StatRow[]) || [];
            coefficients = (data.coefficients as CoefficientRow[]) || [];
          } else if (raw.data && Array.isArray(raw.data)) {
            // Single-item export: { metadata, data: [...rows] }
            // Try to detect if it's outputs, stats, or coefficients
            const rows = raw.data as Record<string, unknown>[];
            if (rows.length > 0) {
              const keys = Object.keys(rows[0]);
              if (keys.includes('.pred') || keys.includes('actuals') || keys.includes('fitted')) {
                outputs = rows as unknown as OutputRow[];
              } else if (keys.includes('metric') && keys.includes('value')) {
                stats = rows as unknown as StatRow[];
              } else if (keys.includes('term') || keys.includes('variable') || keys.includes('coefficient')) {
                coefficients = rows as unknown as CoefficientRow[];
              }
            }
          }

          if (outputs.length === 0 && stats.length === 0) {
            logger.warn('importResultFromJSON: No outputs or stats found in imported data');
            return null;
          }

          // Build filter options
          const modelIds = [...new Set([
            ...outputs.map(o => o.model_id).filter(Boolean),
            ...stats.map(s => s.model_id || s.model).filter(Boolean),
          ])];
          const groups = [...new Set(outputs.map(o => o.group).filter(Boolean))] as string[];
          const splits = [...new Set(outputs.map(o => o.split).filter(Boolean))] as string[];
          const workflows = [...new Set([
            ...outputs.map(o => (o as Record<string, unknown>).wflow_id as string).filter(Boolean),
            ...stats.map(s => (s as Record<string, unknown>).wflow_id as string).filter(Boolean),
          ])];

          const modelStats = aggregateModelStats(outputs, stats, coefficients);

          const importName = (raw.metadata as Record<string, unknown>)?.workflowName as string
            || `Imported ${new Date().toLocaleDateString()}`;

          const result: WorkflowResult = {
            id: options?.jobId || `import_${Date.now()}`,
            name: options?.name || importName,
            timestamp: new Date(),
            // BR1: imported results have NO backend job — leave jobId undefined
            // and flag isImported so server-dependent features (SHAP/PDP/
            // interactions/What-If/HTML-PDF export) are gated off with an
            // explicit message instead of firing requests that 404.
            // R-L05 CSV bundles posted to /import-bundle pass jobId so SHAP
            // and other server features can resolve the stored job.
            jobId: options?.jobId,
            isImported: !options?.jobId,
            outputs,
            stats,
            coefficients,
            modelStats,
            config: {
              cvFolds: 0,
              tuningMethod: 'none',
              metrics: ['rmse', 'mae', 'rsq'],
            },
            filterOptions: {
              workflows: workflows.length > 0 ? workflows : [importName],
              groups,
              models: modelIds,
              modelTypes: modelIds,
              modelGroups: [...new Set(modelIds.map(id => deriveModelGroup(id)))],
              splits,
            },
          };

          get().addResult(result);
          return result;
        } catch (err) {
          logger.error('importResultFromJSON failed:', err);
          return null;
        }
      },

      // Hydration: re-fetch results from backend on page refresh (Task 1)
      hydrateFromHistory: async () => {
        const state = get();
        // Don't hydrate if we already have results or already hydrated
        if (state.results.length > 0 || state.hydrated) {
          set({ hydrated: true });
          return;
        }
        // P2: if a hydration is already in flight (e.g. StrictMode double
        // invoke), reuse the existing Promise instead of starting a second
        // round of fetches.
        if (_hydrationPromise) {
          return _hydrationPromise;
        }

        _hydrationPromise = (async () => {

        // Import workflowStore state directly (avoid circular import via getState)
        const { useWorkflowStore } = await import('./workflowStore');
        const workflowHistory = useWorkflowStore.getState().workflowHistory;

        // H-P1-46: results imported from JSON have no job to re-fetch; restore
        // them from IndexedDB so a shell switch does not drop them.
        const importedResults = await loadImportedResults();
        const importedOutliers: Record<string, string[]> = {};
        for (const imp of importedResults) {
          importedOutliers[imp.id] = computeGroupOutliers(imp.modelStats).outliers;
        }

        // Hydration awaits several fetches. A run reopened, imported or
        // finished in the meantime is already in the store, so the fetched
        // results are merged into the store as it is now, not written over it:
        // a result already there is kept (and wins over a fetched copy with
        // the same id), and the active result is only chosen here when none
        // of the results that arrived meanwhile is active.
        const finishHydration = (
          restored: WorkflowResult[],
          restoredOutliers: Record<string, string[]>,
          restoredJobCount: number,
          // With no run to restore the persisted id is left alone; after the
          // history was fetched, an id that matches nothing is cleared.
          clearUnmatchedActive: boolean,
        ) => {
          _rankedModelsCache = null;
          set((live) => {
            const liveIds = new Set(live.results.map((r) => r.id));
            const fetched = [...importedResults, ...restored].filter((r) => !liveIds.has(r.id));
            const fetchedOutliers: Record<string, string[]> = {};
            for (const r of fetched) {
              fetchedOutliers[r.id] = restoredOutliers[r.id] ?? importedOutliers[r.id] ?? [];
            }

            let activeResultId = live.activeResultId;
            if (!(activeResultId && liveIds.has(activeResultId))) {
              // The persisted id is kept when its run was restored; otherwise
              // the newest restored run, then the last imported result.
              activeResultId =
                activeResultId && restored.some((r) => r.id === activeResultId)
                  ? activeResultId
                  : restored.length > 0
                    ? restored[0].id
                    : importedResults.length > 0
                      ? importedResults[importedResults.length - 1].id
                      : clearUnmatchedActive
                        ? null
                        : activeResultId;
            }

            return {
              hydrated: true,
              restoredJobCount,
              ...(fetched.length > 0
                ? {
                    results: [...fetched, ...live.results],
                    groupOutliers: { ...live.groupOutliers, ...fetchedOutliers },
                  }
                : {}),
              activeResultId,
            };
          });
        };

        if (!workflowHistory || workflowHistory.length === 0) {
          finishHydration([], {}, 0, false);
          return;
        }

        // Take the 5 most recent completed jobs
        const recentJobs = workflowHistory
          .filter((entry) => entry.status === 'completed')
          .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())
          .slice(0, 5);

        if (recentJobs.length === 0) {
          finishHydration([], {}, 0, false);
          return;
        }

        let restoredCount = 0;
        const restoredResults: WorkflowResult[] = [];
        const outlierMap: Record<string, string[]> = {};
        // HYDRATE: job ids whose backend results are gone (HTTP 404). These are
        // pruned from workflowHistory after the loop so subsequent refreshes
        // don't re-request them and re-spam the console.
        const goneJobIds: string[] = [];
        // Runs left out because their results could not be fetched whole.
        const notRestored: UnrestoredRun[] = [];
        const leaveOut = (job: StoredRunRef, error: unknown) => {
          notRestored.push({
            id: job.id,
            name: storedRunName(job),
            timestamp: job.timestamp,
            tuningMethod: job.tuningMethod,
            reason: restoreFailureReason(error),
          });
        };

        for (const job of recentJobs) {
          const jobId = job.id;
          let attempt = 0;
          const maxAttempts = 3;
          let success = false;
          let gone = false;

          while (attempt < maxAttempts && !success && !gone) {
            try {
              const { result, outliers } = await fetchStoredRun(job);
              restoredResults.push(result);
              outlierMap[jobId] = outliers;

              restoredCount++;
              success = true;
            } catch (error) {
              // HYDRATE: a 404 (or 410 Gone) means the result no longer exists
              // server-side. Don't retry — flag the job for pruning and move on
              // quietly so we stop re-fetching it on every refresh.
              // A run whose later output pages could not be fetched is not
              // restored in part. Its pages were already retried, so the
              // job is left out and the failure is reported.
              if (error instanceof IncompleteOutputsError) {
                logger.warn(`Did not restore results for job ${jobId}: ${error.message}`);
                leaveOut(job, error);
                break;
              }
              if (isGone(error)) {
                gone = true;
                goneJobIds.push(jobId);
                logger.info(`Skipping job ${jobId}: backend results gone; pruning from history.`);
                break;
              }
              attempt++;
              if (attempt < maxAttempts) {
                // Exponential backoff: 500ms, 1000ms, 2000ms
                await new Promise((resolve) => setTimeout(resolve, 500 * Math.pow(2, attempt)));
              } else {
                logger.warn(`Failed to restore results for job ${jobId} after ${maxAttempts} attempts:`, error);
                leaveOut(job, error);
              }
            }
          }
        }

        // HYDRATE: prune history entries whose backend results are gone so they
        // are never re-requested (stops the 404 spam on every page load).
        if (goneJobIds.length > 0) {
          try {
            const pruneFn = useWorkflowStore.getState().pruneWorkflowHistory;
            if (typeof pruneFn === 'function') {
              pruneFn(goneJobIds);
            }
          } catch (e) {
            logger.warn('Failed to prune stale workflow history entries:', e);
          }
        }

        // PERF: finishHydration also drops the ranked-models cache, so a
        // preserved activeResultId cannot return ranked rows from before the
        // data was fetched.
        finishHydration(restoredResults, outlierMap, restoredCount, true);

        // A run that was left out is named to the user, with the reason and a
        // way to try again; it is never dropped with only a console line.
        if (notRestored.length > 0) {
          const heldIds = new Set(get().results.map((r) => r.id));
          const missing = notRestored.filter((run) => !heldIds.has(run.id));
          set({ unrestoredRuns: missing });
          for (const run of missing) notifyNotRestored(run);
        }

        if (restoredCount > 0) {
          logger.info(`Hydrated ${restoredCount} results from workflow history`);
        }
        })();

        try {
          await _hydrationPromise;
        } finally {
          // Clear the in-flight Promise once done so future explicit calls
          // (e.g. after a manual results clear) can re-run hydration.
          _hydrationPromise = null;
        }
      },

      retryRestoreRun: async (jobId) => {
        const run = get().unrestoredRuns.find((r) => r.id === jobId);
        if (!run) return get().results.some((r) => r.id === jobId);
        try {
          const { result, outliers } = await fetchStoredRun(run);
          _rankedModelsCache = null;
          set((live) => {
            // A run reopened or finished meanwhile is kept as it is.
            const held = live.results.some((r) => r.id === result.id);
            return {
              unrestoredRuns: live.unrestoredRuns.filter((r) => r.id !== jobId),
              ...(held
                ? {}
                : {
                    results: [...live.results, result],
                    groupOutliers: { ...live.groupOutliers, [result.id]: outliers },
                    restoredJobCount: live.restoredJobCount + 1,
                    activeResultId: live.activeResultId ?? result.id,
                  }),
            };
          });
          toast.success('Run restored', `"${run.name}" is loaded.`);
          return true;
        } catch (error) {
          if (isGone(error)) {
            // The results no longer exist: there is nothing left to retry.
            set((live) => ({ unrestoredRuns: live.unrestoredRuns.filter((r) => r.id !== jobId) }));
            try {
              const { useWorkflowStore } = await import('./workflowStore');
              useWorkflowStore.getState().pruneWorkflowHistory?.([jobId]);
            } catch (e) {
              logger.warn('Failed to prune stale workflow history entries:', e);
            }
            toast.error(
              notRestoredTitle(run),
              'Its results no longer exist on the server, so it was removed from the history.',
            );
            return false;
          }
          const failed: UnrestoredRun = { ...run, reason: restoreFailureReason(error) };
          logger.warn(`Retry did not restore results for job ${jobId}: ${failed.reason}`);
          set((live) => ({
            unrestoredRuns: live.unrestoredRuns.map((r) => (r.id === jobId ? failed : r)),
          }));
          notifyNotRestored(failed);
          return false;
        }
      },

      dismissUnrestoredRun: (jobId) => {
        set((live) => ({ unrestoredRuns: live.unrestoredRuns.filter((r) => r.id !== jobId) }));
      },

      // Group outlier detection (Task 4)
      getGroupOutliers: (resultId) => {
        return get().groupOutliers[resultId] || [];
      },

      getGroupOutlierDetail: (resultId, groupName) => {
        const result = get().results.find((r) => r.id === resultId);
        if (!result) return null;

        const groupStats = result.modelStats.filter(
          (s) => s.group && typeof s.test_rmse === 'number' && s.test_rmse > 0
        );
        if (groupStats.length < 3) return null;

        const rmseValues = groupStats.map((s) => s.test_rmse as number);
        const sorted = [...rmseValues].sort((a, b) => a - b);
        const mid = Math.floor(sorted.length / 2);
        const median = sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;

        const groupStat = groupStats.find((s) => s.group === groupName);
        if (!groupStat || typeof groupStat.test_rmse !== 'number') return null;

        const pctAbove = median > 0 ? Math.round(((groupStat.test_rmse - median) / median) * 100) : 0;
        return { rmse: groupStat.test_rmse, median, pctAbove };
      },

      // Computed
      getActiveResult: () => {
        const state = get();
        return state.results.find((r) => r.id === state.activeResultId);
      },

      getFilteredOutputs: (filters) => {
        const result = get().getActiveResult();
        if (!result) return [];

        let outputs = filterOutputs(result.outputs, filters);

        // Apply variable filters to outputs (filter by model_id)
        const varFiltersActive = hasVariableFilters(filters);
        if (varFiltersActive) {
          const variablesByModel = buildVariablesByModel(result.coefficients);
          outputs = outputs.filter((row) =>
            modelPassesVariableFilter(row.model_id, variablesByModel, filters)
          );
        }

        return outputs;
      },

      getFilteredStats: (filters) => {
        const result = get().getActiveResult();
        if (!result) return [];

        // Build variable index if variable filters are active
        const varFiltersActive = hasVariableFilters(filters);
        const variablesByModel = varFiltersActive
          ? buildVariablesByModel(result.coefficients)
          : {};

        // Filter model stats by criteria
        return result.modelStats.filter((stats) => {
          if (filters.workflows?.length && !filters.workflows.includes(stats.wflow_id)) return false;
          if (filters.groups?.length) {
            // For grouped data: exclude entries that have a group not in the filter,
            // AND exclude entries without a group (they should be associated via model_id)
            if (!stats.group || !filters.groups.includes(stats.group)) return false;
          }
          if (filters.models?.length && !filters.models.includes(stats.model)) return false;
          if (filters.modelGroups?.length && !filters.modelGroups.includes(deriveModelGroup(stats.model_id))) return false;

          // Variable filter
          if (varFiltersActive && !modelPassesVariableFilter(stats.model_id, variablesByModel, filters)) return false;

          return true;
        });
      },

      getRankedModels: (filters) => {
        // PERF: return a cached, stable array reference when the active result
        // and the applied filters are unchanged. This avoids the filter + sort
        // + rank pass (and the array re-allocation that breaks downstream
        // useMemo identity) on every render / sort click.
        const resultId = get().activeResultId;
        const filtersKey = rankedFiltersSignature(filters);
        const cached = _rankedModelsCache;
        if (cached && cached.resultId === resultId && cached.filtersKey === filtersKey) {
          return cached.value;
        }

        const filteredStats = get().getFilteredStats(filters);
        const value = rankModels(filteredStats);
        _rankedModelsCache = { resultId, filtersKey, value };
        return value;
      },

      getFilterOptions: () => {
        const result = get().getActiveResult();
        return result?.filterOptions || null;
      },

      getCascadedFilterOptions: (currentFilters) => {
        const result = get().getActiveResult();
        if (!result) return null;

        // Apply all filters EXCEPT the one we're computing options for
        // This gives us cascading: when you select a workflow, only valid models remain
        const { outputs, modelStats } = result;

        // Helper: filter stats by all criteria except the excluded field
        const filterStatsExcept = (excludeField: keyof ModelFilters) => {
          return modelStats.filter((stats) => {
            if (excludeField !== 'workflows' && currentFilters.workflows?.length && !currentFilters.workflows.includes(stats.wflow_id)) return false;
            if (excludeField !== 'groups' && currentFilters.groups?.length && stats.group && !currentFilters.groups.includes(stats.group)) return false;
            if (excludeField !== 'models' && currentFilters.models?.length && !currentFilters.models.includes(stats.model)) return false;
            if (excludeField !== 'modelGroups' && currentFilters.modelGroups?.length && !currentFilters.modelGroups.includes(deriveModelGroup(stats.model_id))) return false;
            return true;
          });
        };

        // Helper: filter outputs by all criteria except the excluded field
        const filterOutputsExcept = (excludeField: keyof ModelFilters) => {
          return outputs.filter((row) => {
            if (excludeField !== 'workflows' && currentFilters.workflows?.length && !currentFilters.workflows.includes(row.wflow_id)) return false;
            if (excludeField !== 'groups' && currentFilters.groups?.length && row.group && !currentFilters.groups.includes(row.group)) return false;
            if (excludeField !== 'models' && currentFilters.models?.length && !currentFilters.models.includes(row.model)) return false;
            if (excludeField !== 'modelGroups' && currentFilters.modelGroups?.length && !currentFilters.modelGroups.includes(deriveModelGroup(row.model_id))) return false;
            if (excludeField !== 'splits' && currentFilters.splits?.length && !currentFilters.splits.includes(row.split)) return false;
            if (excludeField !== 'years' && currentFilters.years?.length && row.date) {
              const year = new Date(row.date).getFullYear();
              if (!currentFilters.years.includes(year)) return false;
            }
            if (excludeField !== 'months' && currentFilters.months?.length && row.date) {
              const month = new Date(row.date).getMonth() + 1;
              if (!currentFilters.months.includes(month)) return false;
            }
            return true;
          });
        };

        // Compute available options for each filter based on other active filters
        const workflowStats = filterStatsExcept('workflows');
        const groupStats = filterStatsExcept('groups');
        const modelStats2 = filterStatsExcept('models');
        const modelGroupStats = filterStatsExcept('modelGroups');
        const splitOutputs = filterOutputsExcept('splits');
        const yearOutputs = filterOutputsExcept('years');
        const monthOutputs = filterOutputsExcept('months');

        return {
          workflows: [...new Set(workflowStats.map((s) => s.wflow_id).filter(Boolean))].sort(),
          groups: [...new Set(groupStats.map((s) => s.group).filter((g): g is string => !!g))].sort(),
          models: [...new Set(modelStats2.map((s) => s.model).filter(Boolean))].sort(),
          modelTypes: result.filterOptions?.modelTypes || [],
          modelGroups: [...new Set(modelGroupStats.map((s) => deriveModelGroup(s.model_id)))].sort(),
          splits: [...new Set(splitOutputs.map((o) => o.split).filter(Boolean))].sort() as string[],
          years: [...new Set(yearOutputs.filter((o) => o.date).map((o) => new Date(o.date!).getFullYear()))].sort(),
          months: [...new Set(monthOutputs.filter((o) => o.date).map((o) => new Date(o.date!).getMonth() + 1))].sort(),
        };
      },

      getMetricSlicerRanges: (metrics) => {
        const result = get().getActiveResult();
        if (!result) return [];

        return metrics.map((metric) => {
          const values = result.modelStats
            .map((s) => (s as unknown as Record<string, unknown>)[metric])
            .filter((v): v is number => typeof v === 'number' && !isNaN(v));

          if (values.length === 0) {
            return { metric, min: 0, max: 1, currentMin: 0, currentMax: 1 };
          }

          const min = Math.min(...values);
          const max = Math.max(...values);

          return { metric, min, max, currentMin: min, currentMax: max };
        });
      },

      filterByMetricSlicers: (modelStats, slicers) => {
        return modelStats.filter((stats) => {
          return slicers.every((slicer) => {
            const value = (stats as unknown as Record<string, unknown>)[slicer.metric];
            if (typeof value !== 'number') return true;
            return value >= slicer.currentMin && value <= slicer.currentMax;
          });
        });
      },

      aggregateByPeriod: (outputs, level, metric) => {
        const result: Record<string, Record<string, number>> = {};

        // Group by model_id, and by group when the row belongs to a real
        // panel group (the global aliases "-"/"global" are not groups).
        const byModel: Record<string, OutputRow[]> = {};
        outputs.forEach((row) => {
          const group = row.group?.trim();
          const hasGroup = !!group && group !== '-' && group.toLowerCase() !== 'global';
          const key = hasGroup ? `${row.model_id}::${row.group}` : row.model_id;
          if (!byModel[key]) byModel[key] = [];
          byModel[key].push(row);
        });

        // For each model, group by period and calculate metric
        Object.entries(byModel).forEach(([modelId, rows]) => {
          result[modelId] = {};

          // Group by period
          const byPeriod: Record<string, OutputRow[]> = {};
          rows.forEach((row) => {
            if (!row.date) return;

            const date = new Date(row.date);
            const hierarchy = addDateHierarchy(date);

            let periodKey: string;
            switch (level) {
              case 'split':
                periodKey = row.split;
                break;
              case 'year':
                periodKey = String(hierarchy.year);
                break;
              case 'quarter':
                periodKey = `Q${hierarchy.quarter}`;
                break;
              case 'month':
                periodKey = String(hierarchy.month).padStart(2, '0');
                break;
              case 'week':
                periodKey = `W${String(hierarchy.week).padStart(2, '0')}`;
                break;
              case 'season':
                periodKey = hierarchy.season;
                break;
              case 'month_name':
                periodKey = hierarchy.monthName;
                break;
              default:
                periodKey = 'all';
            }

            if (!byPeriod[periodKey]) byPeriod[periodKey] = [];
            byPeriod[periodKey].push(row);
          });

          // Calculate metric for each period
          Object.entries(byPeriod).forEach(([period, periodRows]) => {
            const actuals = periodRows.map((r) => r.actuals);
            const fitted = periodRows.map((r) => r.fitted);
            result[modelId][period] = calculateMetric(actuals, fitted, metric as MetricName);
          });
        });

        return result;
      },
    }),
    {
      name: 'results-storage',
      // Persist activeResultId and filter state, NOT the full results data
      // Results can be very large (thousands of rows) and exceed localStorage quota
      partialize: (state) => ({
        activeResultId: state.activeResultId,
        savedFilters: state.savedFilters,
        savedBestN: state.savedBestN,
        // Don't persist results - they're regenerated from workflow execution
      }),
    }
  )
);

