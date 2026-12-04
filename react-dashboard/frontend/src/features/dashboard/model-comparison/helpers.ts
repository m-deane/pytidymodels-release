/**
 * Shared helper functions and constants for Model Comparison components.
 */

// ============================================
// Constants
// ============================================

export const METRICS = [
  { value: 'rmse', label: 'RMSE' },
  { value: 'mae', label: 'MAE' },
  { value: 'mape', label: 'MAPE' },
  { value: 'smape', label: 'SMAPE' },
  { value: 'rsq', label: 'R\u00B2' },
  { value: 'mda', label: 'MDA' },
];

export const AGGREGATION_LEVELS: { value: AggregationLevel; label: string }[] = [
  { value: 'split', label: 'Split' },
  { value: 'year', label: 'Year' },
  { value: 'quarter', label: 'Quarter' },
  { value: 'month', label: 'Month' },
  { value: 'week', label: 'Week' },
  { value: 'season', label: 'Season' },
  { value: 'month_name', label: 'Month Name' },
];

// CD-1: model series colours now come from the shared colour-blind-safe
// Okabe-Ito palette (`SERIES_COLORWAY`) instead of a bespoke colour-only list.
// Kept as a named export for the existing consumers; the canonical encoding
// (colour + dash + marker) lives in `components/charts/plotTheme`.
import { SERIES_COLORWAY } from '../../../components/charts/plotTheme';

export const MODEL_COLORS = [...SERIES_COLORWAY];

/** Time aggregation levels for the time series plot */
export type PlotAggregation = 'raw' | 'daily' | 'weekly' | 'monthly' | 'quarterly' | 'yearly';

export const PLOT_AGGREGATION_OPTIONS: { value: PlotAggregation; label: string }[] = [
  { value: 'raw', label: 'Raw' },
  { value: 'daily', label: 'Daily' },
  { value: 'weekly', label: 'Weekly' },
  { value: 'monthly', label: 'Monthly' },
  { value: 'quarterly', label: 'Quarterly' },
  { value: 'yearly', label: 'Yearly' },
];

import type { AggregationLevel } from '../../../types/modelResults';
import { getDecimalPrecision } from '../../../utils/numberFormat';
import { formatMda, isMdaMetric } from '../../../utils/metricCalculations';
import { STATUS_TEXT } from '../../../utils/statusColors';

// ============================================
// Helper Functions
// ============================================

/** Original absolute-threshold color (used for standalone/fallback) */
export function getMetricColor(value: number | undefined, metric: string, _isDark: boolean): string {
  if (value === undefined) return 'var(--text-faint)';

  if (metric.includes('rsq')) {
    if (value >= 0.9) return STATUS_TEXT.good;
    if (value >= 0.7) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  // MDA is a fraction in [0, 1]; 0.5 is a coin toss.
  if (isMdaMetric(metric)) {
    if (value > 0.6) return STATUS_TEXT.good;
    if (value > 0.5) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  if (metric.includes('rmse') || metric.includes('mae') || metric.includes('smape') || metric.includes('mape')) {
    if (value <= 5) return STATUS_TEXT.good;
    if (value <= 15) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  if (metric === 'durbin_watson') {
    const diff = Math.abs(value - 2);
    if (diff <= 0.3) return STATUS_TEXT.good;
    if (diff <= 0.7) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  if (metric.includes('p_value')) {
    if (value < 0.05) return STATUS_TEXT.good;
    if (value < 0.1) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  if (metric.includes('vif')) {
    if (value < 5) return STATUS_TEXT.good;
    if (value < 10) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  // Diagnostic p-values: higher = better (no violation)
  if (metric === 'ljung_box_pvalue' || metric === 'shapiro_wilk_p' || metric === 'jarque_bera_pvalue') {
    if (value >= 0.05) return STATUS_TEXT.good;
    if (value >= 0.01) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  // Adjusted R² (same thresholds as R²)
  if (metric === 'adj_rsq') {
    if (value >= 0.9) return STATUS_TEXT.good;
    if (value >= 0.7) return STATUS_TEXT.fair;
    return STATUS_TEXT.poor;
  }

  return 'var(--on-surface)';
}

// ============================================
// Per-column normalized gradient coloring (H2)
// ============================================

/** Whether a metric is "lower is better" */
function isLowerBetter(metric: string): boolean | null {
  if (metric.includes('rmse') || metric.includes('mae') || metric.includes('smape') ||
      metric.includes('mape') || metric.includes('p_value') || metric.includes('vif') ||
      metric === 'rse' || metric === 'mase' || metric === 'aic' || metric === 'bic') {
    return true;
  }
  if (
    metric.includes('rsq') ||
    metric.includes('adj_rsq') ||
    metric.includes('mda') ||
    metric === 'rank_score' ||
    metric === 'composite_score'
  ) {
    return false;
  }
  if (metric === 'durbin_watson') {
    return null; // target-based
  }
  // Diagnostic p-values: higher is better (no violation)
  if (metric === 'ljung_box_pvalue' || metric === 'shapiro_wilk_p' || metric === 'jarque_bera_pvalue') {
    return false;
  }
  return true; // default lower is better
}

/** 4-color gradient: emerald(0) -> yellow(0.33) -> amber(0.66) -> red(1) */
const GRADIENT_STOPS = [
  { pos: 0,    r: 16,  g: 185, b: 129 }, // emerald #10b981
  { pos: 0.33, r: 234, g: 179, b: 8   }, // yellow  #eab308
  { pos: 0.66, r: 245, g: 158, b: 11  }, // amber   #f59e0b
  { pos: 1,    r: 239, g: 68,  b: 68  }, // red     #ef4444
];

function interpolateGradient(t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  // Find the two stops to interpolate between
  for (let i = 0; i < GRADIENT_STOPS.length - 1; i++) {
    const a = GRADIENT_STOPS[i];
    const b = GRADIENT_STOPS[i + 1];
    if (clamped >= a.pos && clamped <= b.pos) {
      const localT = (clamped - a.pos) / (b.pos - a.pos);
      const r = Math.round(a.r + (b.r - a.r) * localT);
      const g = Math.round(a.g + (b.g - a.g) * localT);
      const bl = Math.round(a.b + (b.b - a.b) * localT);
      return `rgb(${r}, ${g}, ${bl})`;
    }
  }
  return `rgb(${GRADIENT_STOPS[GRADIENT_STOPS.length - 1].r}, ${GRADIENT_STOPS[GRADIENT_STOPS.length - 1].g}, ${GRADIENT_STOPS[GRADIENT_STOPS.length - 1].b})`;
}

export interface ColumnRange {
  min: number;
  max: number;
}

/**
 * Build per-column min/max ranges from an array of values for a specific metric column.
 */
export function buildColumnRanges(
  values: (number | undefined)[],
): ColumnRange | null {
  const defined = values.filter((v): v is number => v !== undefined && !isNaN(v));
  if (defined.length === 0) return null;
  return { min: Math.min(...defined), max: Math.max(...defined) };
}

/**
 * Get a per-column normalized color for a metric value.
 * Maps value to a 0-1 position within the column's range, then maps to a 4-color gradient.
 * "Lower is better" metrics map low values -> green, high -> red.
 * "Higher is better" metrics map high values -> green, low -> red.
 * "Target" metrics (e.g. Durbin-Watson -> 2) map distance from target.
 */
export function getGradientColor(
  value: number | undefined,
  metric: string,
  range: ColumnRange | null,
): string | null {
  if (value === undefined || isNaN(value) || !range) return null;

  const { min, max } = range;
  const span = max - min;

  let t: number; // 0 = best (green), 1 = worst (red)

  if (span === 0) {
    t = 0; // all values are the same -> green
  } else if (metric === 'durbin_watson') {
    // Target-based: closest to 2 is best
    const maxDist = Math.max(Math.abs(max - 2), Math.abs(min - 2));
    t = maxDist === 0 ? 0 : Math.abs(value - 2) / maxDist;
  } else {
    const lower = isLowerBetter(metric);
    const normalized = (value - min) / span;
    t = lower ? normalized : 1 - normalized;
  }

  return interpolateGradient(t);
}

// ============================================
// 10-shade percentile gradient (for aggregation tables)
// ============================================

const PERCENTILE_COLORS = [
  '#10b981', // 0-10% (best)
  '#34d399', // 10-20%
  '#6ee7b7', // 20-30%
  '#a7f3d0', // 30-40%
  '#fef08a', // 40-50%
  '#fde047', // 50-60%
  '#fbbf24', // 60-70%
  '#f59e0b', // 70-80%
  '#f97316', // 80-90%
  '#ef4444', // 90-100% (worst)
];

/**
 * Get a percentile-based color from a 10-shade gradient.
 * Uses bisect ranking: value's position among all column values determines its shade.
 */
export function getPercentileColor(
  value: number | undefined,
  metric: string,
  allValues: number[],
): string | null {
  if (value === undefined || isNaN(value) || allValues.length === 0) return null;

  const sorted = [...allValues].sort((a, b) => a - b);
  const rank = sorted.filter((v) => v <= value).length;
  let percentile = (rank - 1) / Math.max(sorted.length - 1, 1); // 0..1

  // For "higher is better" metrics, invert percentile
  const lower = isLowerBetter(metric);
  if (lower === false) {
    percentile = 1 - percentile;
  } else if (lower === null && metric === 'durbin_watson') {
    // Target-based: sort by distance from 2
    const distances = allValues.map((v) => Math.abs(v - 2));
    const sortedDist = [...distances].sort((a, b) => a - b);
    const dist = Math.abs(value - 2);
    const distRank = sortedDist.filter((d) => d <= dist).length;
    percentile = (distRank - 1) / Math.max(sortedDist.length - 1, 1);
  }

  const idx = Math.min(Math.floor(percentile * 10), 9);
  return PERCENTILE_COLORS[idx];
}

export function formatMetricValue(value: number | null | undefined, metric: string): string {
  if (value === null || value === undefined) return '-';

  const d = getDecimalPrecision();

  if (metric.includes('rsq')) {
    return value.toFixed(d);
  }

  // MDA is held as a fraction; formatMda is the one place it becomes a percentage.
  if (isMdaMetric(metric)) return formatMda(value);

  if (metric.includes('smape') || metric.includes('mape')) {
    return `${value.toFixed(d)}%`;
  }

  if (metric.includes('p_value') || metric === 'ljung_box_pvalue' || metric === 'shapiro_wilk_p' || metric === 'jarque_bera_pvalue') {
    return value < 0.001 ? '<0.001' : value.toFixed(Math.max(d, 3));
  }

  return value.toFixed(d);
}

// ============================================
// Time Series Aggregation Helper (C1)
// ============================================

import type { OutputRow, RankedModel } from '../../../types/modelResults';
import { outputDay, outputTimestamp, storedLocalDate } from '../../../utils/outputDates';

// ============================================
// Composite Score (Metric Weighted Model Ranking)
// ============================================

export interface MetricWeight {
  metric: string;
  weight: number;
}

/**
 * Whether a metric is "lower is better" for composite scoring and the summary
 * table's best value. The ranking score and the composite score are
 * higher-is-better (rank 1 has the highest score).
 */
/** Durbin-Watson has a target, not a direction: 2 means no residual autocorrelation. */
export const DURBIN_WATSON_TARGET = 2;

/**
 * The number a metric is ranked on. For Durbin-Watson it is the distance from
 * 2, so a statistic of 0.3 and one of 3.7 are equally poor and 2.0 is best;
 * every other metric is ranked on its own value. Read it together with
 * `isMetricLowerBetter`, which is true for Durbin-Watson: the smaller distance
 * is the better one.
 */
export function metricRankingValue(metric: string, value: number): number {
  return metric === 'durbin_watson' ? Math.abs(value - DURBIN_WATSON_TARGET) : value;
}

export function isMetricLowerBetter(metric: string): boolean {
  if (metric.includes('rsq') || metric.includes('mda') || metric === 'adj_rsq') return false;
  if (metric === 'rank_score' || metric === 'composite_score') return false;
  return true; // rmse, mae, mape, smape, etc. are lower-is-better
}

/**
 * Header of the composite column: what the composite is made of, for example
 * "Composite: 60% Test RMSE, 40% Test R²". Weights are shown as shares of
 * their total; a zero-weight metric is left out.
 */
export function describeCompositeWeights(weights: MetricWeight[]): string {
  const total = weights.reduce((sum, w) => sum + w.weight, 0);
  if (total <= 0) return 'Composite';
  const parts = weights
    .filter((w) => w.weight > 0)
    .map((w) => `${Math.round((w.weight / total) * 100)}% ${COMPOSITE_METRIC_OPTIONS.find((o) => o.value === w.metric)?.label ?? w.metric}`);
  return `Composite: ${parts.join(', ')}`;
}

/**
 * Compute composite score for each model based on weighted normalized metrics.
 * Pure function: no side effects.
 *
 * For each metric:
 *  - Normalize to [0,1] across models using min-max scaling
 *  - For lower-is-better metrics, invert so higher = better
 *  - Durbin-Watson is scored by its distance from 2 (lower is better)
 *  - Weighted mean of the normalized scores of the metrics the model has a
 *    value for; a missing metric is dropped from the sum and from the weight
 *
 * Returns a map of model_id -> composite score (0-100 scale)
 */
export function computeCompositeScores(
  models: RankedModel[],
  weights: MetricWeight[],
): Record<string, number> {
  if (models.length === 0 || weights.length === 0) return {};

  const totalWeight = weights.reduce((s, w) => s + w.weight, 0);
  if (totalWeight === 0) return {};

  // Normalize weights to sum to 1
  const normalizedWeights = weights.map((w) => ({
    metric: w.metric,
    weight: w.weight / totalWeight,
  }));

  // For each metric, find min/max across all models
  const metricRanges: Record<string, { min: number; max: number }> = {};
  for (const w of normalizedWeights) {
    const values = models
      .map((m) => (m as unknown as Record<string, unknown>)[w.metric])
      .filter((v): v is number => typeof v === 'number' && !isNaN(v))
      .map((v) => metricRankingValue(w.metric, v));
    if (values.length === 0) {
      metricRanges[w.metric] = { min: 0, max: 0 };
    } else {
      metricRanges[w.metric] = { min: Math.min(...values), max: Math.max(...values) };
    }
  }

  const scores: Record<string, number> = {};
  for (const model of models) {
    let compositeScore = 0;
    // Weight of the components this model has a value for. A missing component
    // is left out of the sum and of this total, so it is scored neither as the
    // best value nor as the worst.
    let presentWeight = 0;
    for (const w of normalizedWeights) {
      const stored = (model as unknown as Record<string, unknown>)[w.metric];
      if (typeof stored !== 'number' || isNaN(stored)) continue;
      presentWeight += w.weight;
      const raw = metricRankingValue(w.metric, stored);

      const { min, max } = metricRanges[w.metric];
      const span = max - min;
      let normalized = span === 0 ? 0.5 : (raw - min) / span;

      // Invert for lower-is-better so that 1 = best
      if (isMetricLowerBetter(w.metric)) {
        normalized = 1 - normalized;
      }

      compositeScore += normalized * w.weight;
    }
    // A model with none of the weighted metrics has no composite score.
    if (presentWeight === 0) continue;
    scores[model.model_id] = Math.round((compositeScore / presentWeight) * 10000) / 100; // 0-100 with 2 decimals
  }

  return scores;
}

// ============================================
// 1-SE Rule (select_by_one_std_err)
// ============================================

export interface TuningCandidate {
  model_id: string;
  cv_metric: number;
  cv_std?: number;
  n_params?: number;
}

/**
 * Apply the 1-SE rule: select the simplest model whose CV metric is within
 * 1 standard error of the best model's metric.
 *
 * For lower-is-better metrics: best = lowest; acceptable if metric <= best + 1 SE
 * For higher-is-better metrics: best = highest; acceptable if metric >= best - 1 SE
 *
 * Among acceptable models, picks the one with fewest parameters (simplest).
 * Returns the model_id of the selected model, or null if insufficient data.
 */
export function selectByOneStdErr(
  candidates: TuningCandidate[],
  lowerIsBetter: boolean,
): string | null {
  if (candidates.length === 0) return null;

  // Find best model
  const sorted = [...candidates].sort((a, b) =>
    lowerIsBetter ? a.cv_metric - b.cv_metric : b.cv_metric - a.cv_metric,
  );
  const best = sorted[0];

  // Default SE: use the population std of all CV metrics if individual SE not available
  const defaultSE =
    best.cv_std ??
    (() => {
      const vals = candidates.map((c) => c.cv_metric);
      const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
      return Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length);
    })();

  // Filter to models within 1 SE of the best
  const acceptable = candidates.filter((c) => {
    const se = c.cv_std ?? defaultSE;
    if (lowerIsBetter) {
      return c.cv_metric <= best.cv_metric + se;
    } else {
      return c.cv_metric >= best.cv_metric - se;
    }
  });

  if (acceptable.length === 0) return best.model_id;

  // Among acceptable, pick the simplest (fewest params)
  const simplest = acceptable.reduce((a, b) =>
    (a.n_params ?? Infinity) <= (b.n_params ?? Infinity) ? a : b,
  );

  return simplest.model_id;
}

// ============================================
// Available Metric Options for Composite Scoring
// ============================================

export const COMPOSITE_METRIC_OPTIONS = [
  { value: 'test_rmse', label: 'Test RMSE' },
  { value: 'test_mae', label: 'Test MAE' },
  { value: 'test_smape', label: 'Test SMAPE' },
  { value: 'test_mape', label: 'Test MAPE' },
  { value: 'test_rsq', label: 'Test R\u00B2' },
  { value: 'test_mda', label: 'Test MDA' },
  { value: 'cv_rmse', label: 'CV RMSE' },
  { value: 'cv_rsq', label: 'CV R\u00B2' },
  { value: 'cv_smape', label: 'CV SMAPE' },
  { value: 'train_rmse', label: 'Train RMSE' },
  { value: 'train_rsq', label: 'Train R\u00B2' },
  { value: 'durbin_watson', label: 'Durbin-Watson' },
  { value: 'max_p_value', label: 'Max P-Value' },
  { value: 'max_vif', label: 'Max VIF' },
];

// ============================================
// Time Series Aggregation Helper (C1)
// ============================================

/**
 * Aggregate output data by time period.
 * Groups data points by the selected period and averages their values.
 */
export function aggregateOutputsByPeriod(
  outputs: OutputRow[],
  aggregation: PlotAggregation,
): OutputRow[] {
  if (aggregation === 'raw' || outputs.length === 0) return outputs;

  // Group by model_id + period key
  const groups = new Map<string, OutputRow[]>();

  for (const row of outputs) {
    if (!row.date) continue;
    // A Date whose local fields are the stored calendar day, so every period
    // key below is the stored day in any time zone.
    const date = storedLocalDate(row.date);
    if (!date) continue;

    let periodKey: string;
    switch (aggregation) {
      case 'daily':
        periodKey = outputDay(date) ?? '';
        break;
      case 'weekly': {
        const d = new Date(date);
        d.setDate(d.getDate() - d.getDay());
        periodKey = outputDay(d) ?? '';
        break;
      }
      case 'monthly':
        periodKey = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-15`;
        break;
      case 'quarterly': {
        const q = Math.ceil((date.getMonth() + 1) / 3);
        const midMonth = (q - 1) * 3 + 2;
        periodKey = `${date.getFullYear()}-${String(midMonth).padStart(2, '0')}-15`;
        break;
      }
      case 'yearly':
        periodKey = `${date.getFullYear()}-07-01`;
        break;
      default:
        periodKey = outputTimestamp(date) ?? '';
    }

    const key = `${row.model_id}::${periodKey}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(row);
  }

  // Average each group
  const result: OutputRow[] = [];
  for (const [key, rows] of groups) {
    const [modelId, periodKey] = key.split('::');
    const avgActuals = rows.reduce((s, r) => s + r.actuals, 0) / rows.length;
    const avgFitted = rows.reduce((s, r) => s + r.fitted, 0) / rows.length;
    const avgResiduals = rows.reduce((s, r) => s + r.residuals, 0) / rows.length;

    result.push({
      ...rows[0],
      model_id: modelId,
      date: periodKey,
      actuals: avgActuals,
      fitted: avgFitted,
      residuals: avgResiduals,
    });
  }

  return result;
}
