/**
 * Metric calculation utilities for model evaluation.
 * Matches the Python implementation in py_visualize/dash/utils/metrics.py
 */

/**
 * Available metrics with metadata
 */
export const AVAILABLE_METRICS = {
  rmse: {
    name: 'RMSE',
    description: 'Root Mean Squared Error',
    lowerIsBetter: true,
  },
  mae: {
    name: 'MAE',
    description: 'Mean Absolute Error',
    lowerIsBetter: true,
  },
  mape: {
    name: 'MAPE',
    description: 'Mean Absolute Percentage Error',
    lowerIsBetter: true,
  },
  smape: {
    name: 'SMAPE',
    description: 'Symmetric Mean Absolute Percentage Error',
    lowerIsBetter: true,
  },
  rsq: {
    name: 'R²',
    description: 'Coefficient of Determination',
    lowerIsBetter: false,
  },
  mda: {
    name: 'MDA',
    description: 'Mean Directional Accuracy',
    lowerIsBetter: false,
  },
} as const;

export type MetricName = keyof typeof AVAILABLE_METRICS;

/**
 * Whether a pair can be scored. Stored results carry a missing value as null,
 * and `isNaN(null)` is false, so a plain NaN test would score a missing
 * prediction as 0.
 */
function isPair(actual: unknown, fitted: unknown): boolean {
  return (
    typeof actual === 'number' && !Number.isNaN(actual) &&
    typeof fitted === 'number' && !Number.isNaN(fitted)
  );
}

/**
 * Calculate Root Mean Squared Error.
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns RMSE value
 */
function calculateRMSE(actuals: number[], fitted: number[]): number {
  if (actuals.length === 0 || fitted.length === 0 || actuals.length !== fitted.length) {
    return NaN;
  }

  let sumSquaredError = 0;
  let count = 0;

  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i])) {
      const error = actuals[i] - fitted[i];
      sumSquaredError += error * error;
      count++;
    }
  }

  if (count === 0) return NaN;
  return Math.sqrt(sumSquaredError / count);
}

/**
 * Calculate Mean Absolute Error.
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns MAE value
 */
function calculateMAE(actuals: number[], fitted: number[]): number {
  if (actuals.length === 0 || fitted.length === 0 || actuals.length !== fitted.length) {
    return NaN;
  }

  let sumAbsError = 0;
  let count = 0;

  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i])) {
      sumAbsError += Math.abs(actuals[i] - fitted[i]);
      count++;
    }
  }

  if (count === 0) return NaN;
  return sumAbsError / count;
}

/**
 * Calculate Mean Absolute Percentage Error.
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns MAPE value (as percentage)
 */
function calculateMAPE(actuals: number[], fitted: number[]): number {
  if (actuals.length === 0 || fitted.length === 0 || actuals.length !== fitted.length) {
    return NaN;
  }

  let sumPercentError = 0;
  let count = 0;

  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i]) && actuals[i] !== 0) {
      sumPercentError += Math.abs((actuals[i] - fitted[i]) / actuals[i]);
      count++;
    }
  }

  if (count === 0) return NaN;
  return 100 * (sumPercentError / count);
}

/**
 * Calculate Symmetric Mean Absolute Percentage Error.
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns SMAPE value (as percentage)
 */
function calculateSMAPE(actuals: number[], fitted: number[]): number {
  if (actuals.length === 0 || fitted.length === 0 || actuals.length !== fitted.length) {
    return NaN;
  }

  let sumPercentError = 0;
  let count = 0;

  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i])) {
      const denominator = Math.abs(actuals[i]) + Math.abs(fitted[i]);
      // Avoid division by zero
      const denom = denominator === 0 ? 1e-10 : denominator;
      sumPercentError += 2 * Math.abs(actuals[i] - fitted[i]) / denom;
      count++;
    }
  }

  if (count === 0) return NaN;
  return 100 * (sumPercentError / count);
}

/**
 * Calculate R-squared (coefficient of determination).
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns R² value
 */
function calculateRSQ(actuals: number[], fitted: number[]): number {
  if (actuals.length === 0 || fitted.length === 0 || actuals.length !== fitted.length) {
    return NaN;
  }

  // Filter out NaN values
  const validPairs: Array<[number, number]> = [];
  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i])) {
      validPairs.push([actuals[i], fitted[i]]);
    }
  }

  if (validPairs.length === 0) return NaN;

  // Calculate mean of actuals
  const meanActual = validPairs.reduce((sum, pair) => sum + pair[0], 0) / validPairs.length;

  // Calculate SS_res and SS_tot
  let ssRes = 0;
  let ssTot = 0;

  for (const [actual, fit] of validPairs) {
    ssRes += (actual - fit) ** 2;
    ssTot += (actual - meanActual) ** 2;
  }

  if (ssTot === 0) return NaN;
  return 1 - (ssRes / ssTot);
}

/**
 * MDA (mean directional accuracy) has one unit in the dashboard: a fraction
 * in [0, 1]. `calculateMetric(..., 'mda')` returns a fraction, the stores hold
 * fractions, and thresholds are written as fractions. The percent sign is
 * added in one place, `formatMda`.
 */

/** Whether a metric key (`mda`, `test_mda`, `cv_mda`, ...) names an MDA. */
export function isMdaMetric(metric: string): boolean {
  return /(^|_)mda$/.test(metric.toLowerCase());
}

/** An MDA fraction on the 0 to 100 scale, for a chart axis or an export. */
export function mdaAsPercent(fraction: number): number {
  return fraction * 100;
}

/**
 * The text every MDA is shown as: a fraction of 0.62 is "62.0%", one of
 * 0.008 is "0.8%". A missing value is a dash.
 */
export function formatMda(fraction: number | null | undefined, decimals: number = 1): string {
  if (fraction === null || fraction === undefined || !Number.isFinite(fraction)) return '-';
  return `${mdaAsPercent(fraction).toFixed(decimals)}%`;
}

/**
 * Calculate Mean Directional Accuracy.
 *
 * @param actuals - Actual values
 * @param fitted - Fitted/predicted values
 * @returns MDA as a fraction in [0, 1]
 */
function calculateMDA(actuals: number[], fitted: number[]): number {
  if (actuals.length < 2 || fitted.length < 2 || actuals.length !== fitted.length) {
    return NaN;
  }

  // Filter out NaN values
  const validPairs: Array<[number, number]> = [];
  for (let i = 0; i < actuals.length; i++) {
    if (isPair(actuals[i], fitted[i])) {
      validPairs.push([actuals[i], fitted[i]]);
    }
  }

  if (validPairs.length < 2) return NaN;

  // Calculate differences
  let correctDirections = 0;
  let totalDirections = 0;

  for (let i = 1; i < validPairs.length; i++) {
    const actualDiff = validPairs[i][0] - validPairs[i - 1][0];
    const fittedDiff = validPairs[i][1] - validPairs[i - 1][1];

    const actualSign = Math.sign(actualDiff);
    const fittedSign = Math.sign(fittedDiff);

    if (actualSign === fittedSign) {
      correctDirections++;
    }
    totalDirections++;
  }

  if (totalDirections === 0) return NaN;
  return correctDirections / totalDirections;
}

/**
 * Calculate a specific metric on raw observations.
 *
 * IMPORTANT: Calculates metrics on RAW OBSERVATIONS, not on aggregated sums.
 * This ensures correct SMAPE, R², and other metric calculations.
 *
 * @param actuals - Array of actual values
 * @param fitted - Array of fitted/predicted values
 * @param metricName - Name of metric to calculate
 * @returns Calculated metric value
 *
 * @example
 * const actuals = [10, 20, 30];
 * const fitted = [12, 19, 31];
 * const rmse = calculateMetric(actuals, fitted, 'rmse');
 * // Returns: 1.41...
 */
export function calculateMetric(
  actuals: number[],
  fitted: number[],
  metricName: MetricName
): number {
  switch (metricName) {
    case 'rmse':
      return calculateRMSE(actuals, fitted);
    case 'mae':
      return calculateMAE(actuals, fitted);
    case 'mape':
      return calculateMAPE(actuals, fitted);
    case 'smape':
      return calculateSMAPE(actuals, fitted);
    case 'rsq':
      return calculateRSQ(actuals, fitted);
    case 'mda':
      return calculateMDA(actuals, fitted);
    default:
      return NaN;
  }
}

/**
 * Get metric metadata.
 *
 * @param metricName - Name of metric
 * @returns Metric metadata
 */
export function getMetricInfo(metricName: MetricName) {
  return AVAILABLE_METRICS[metricName];
}

/**
 * Check if a metric is "lower is better".
 *
 * @param metricName - Name of metric
 * @returns True if lower values are better
 */
export function isLowerBetter(metricName: MetricName): boolean {
  return AVAILABLE_METRICS[metricName]?.lowerIsBetter ?? true;
}

// ============================================================================
// Enh 5: Classification-first UX defaults
// ============================================================================

/** Light-weight view of a column's metadata. Matches the ColumnInfo-like
 *  shape returned by the backend's column-analysis endpoints, but we
 *  re-declare a narrower shape here so the helper is usable from any
 *  caller without an extra import. */
export interface TaskTypeColumnInfo {
  /** pandas dtype string, e.g. 'object', 'int64', 'float64', 'category'. */
  dtype?: string;
  /** Distinct-value count the backend reports for the column. */
  unique_count?: number;
}

export type TaskType = 'regression' | 'classification';

/** Regression metric defaults — keep in sync with the code-gen emitter. */
export const DEFAULT_REGRESSION_METRICS: readonly string[] = [
  'rmse',
  'mae',
  'rsq',
] as const;

/** Classification metric defaults — surface when the target looks categorical. */
export const DEFAULT_CLASSIFICATION_METRICS: readonly string[] = [
  'accuracy',
  'precision',
  'recall',
  'f1',
] as const;

/**
 * Decide whether the uploaded fixture looks like a classification target.
 *
 * Heuristics (Enh 5):
 *  - dtype `object` / `category` / `bool`  → classification.
 *  - unique_count < 20 (and not obviously float continuous) → classification.
 *  - Otherwise → regression (default).
 */
export function inferTaskType(column: TaskTypeColumnInfo | null | undefined): TaskType {
  if (!column) return 'regression';
  const dtype = (column.dtype ?? '').toLowerCase();

  const categoricalDtypes = ['object', 'category', 'string', 'bool', 'boolean'];
  if (categoricalDtypes.some((d) => dtype.includes(d))) {
    return 'classification';
  }

  // Int-like or unknown dtype with a small distinct-value count is almost
  // certainly a classification target. Skip the floating-point case since
  // floats with < 20 uniques are usually still regression (just clipped).
  const nUnique = column.unique_count;
  if (typeof nUnique === 'number' && nUnique > 0 && nUnique < 20) {
    if (!dtype.includes('float')) {
      return 'classification';
    }
  }

  return 'regression';
}

/** Return the default metric set for a given task type. */
export function defaultMetricsForTask(task: TaskType): string[] {
  return task === 'classification'
    ? [...DEFAULT_CLASSIFICATION_METRICS]
    : [...DEFAULT_REGRESSION_METRICS];
}
