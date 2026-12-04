/**
 * Metric Color Coding Utility
 * Provides context-aware color coding for model evaluation metrics.
 *
 * - Higher-is-better metrics (R², adjusted R²): green > 0.8, yellow > 0.5, red < 0.5
 * - Percentage error metrics (MAPE, SMAPE): green < 10%, yellow < 20%, red > 20%
 * - Scale-dependent error metrics (RMSE, MAE, MSE): neutral gray (no universal threshold)
 * - Other metrics: neutral gray
 */

import { NEUTRAL_TEXT, STATUS_TEXT, type StatusRating } from './statusColors';

/** Text colour of a good metric value (a theme token mix, never a fixed hex). */
const COLOR_GOOD = STATUS_TEXT.good;
/** Text colour of an acceptable metric value. */
const COLOR_WARNING = STATUS_TEXT.fair;
/** Text colour of a poor metric value. */
const COLOR_BAD = STATUS_TEXT.poor;
/** Text colour when no universal threshold applies: the body text colour. */
const COLOR_NEUTRAL = NEUTRAL_TEXT;

type MetricDirection = 'higher_is_better' | 'lower_is_better' | 'neutral';

interface MetricThresholdConfig {
  direction: MetricDirection;
  /** For higher_is_better: green above this; for lower_is_better: green below this */
  greenThreshold?: number;
  /** For higher_is_better: yellow above this; for lower_is_better: yellow below this */
  yellowThreshold?: number;
}

const METRIC_THRESHOLDS: Record<string, MetricThresholdConfig> = {
  // Higher-is-better metrics
  'rsq': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  'r²': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  'r_squared': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  'adjusted_rsq': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  'adj_rsq': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  'adjusted_r²': { direction: 'higher_is_better', greenThreshold: 0.8, yellowThreshold: 0.5 },
  // MDA is a fraction in [0, 1]; 0.5 is a coin toss.
  'mda': { direction: 'higher_is_better', greenThreshold: 0.6, yellowThreshold: 0.5 },

  // Percentage error metrics (lower is better, has universal thresholds)
  'mape': { direction: 'lower_is_better', greenThreshold: 10, yellowThreshold: 20 },
  'smape': { direction: 'lower_is_better', greenThreshold: 10, yellowThreshold: 20 },

  // Percentage error metrics (lower is better, has universal thresholds)
  'wape': { direction: 'lower_is_better', greenThreshold: 10, yellowThreshold: 20 },

  // Scale-dependent error metrics (lower is better, no universal threshold)
  'rmse': { direction: 'neutral' },
  'rmsse': { direction: 'neutral' },
  'mae': { direction: 'neutral' },
  'mse': { direction: 'neutral' },
  'rse': { direction: 'neutral' },
  'mase': { direction: 'neutral' },

  // Information criteria (lower is better, no universal threshold)
  'aic': { direction: 'neutral' },
  'bic': { direction: 'neutral' },
  'hqic': { direction: 'neutral' },

  // Diagnostic tests (neutral - depends on context)
  'durbin_watson': { direction: 'neutral' },
  'ljung_box': { direction: 'neutral' },
};

/**
 * Judge a metric value against its universal thresholds: good, fair or poor.
 * Null when the metric has none (RMSE, MAE and other scale-dependent errors)
 * or the value is missing.
 *
 * @param metricName - Name of the metric (case-insensitive, with common aliases)
 * @param value - The metric value
 */
export function getMetricRating(metricName: string, value: number): StatusRating | null {
  if (value === null || value === undefined || isNaN(value)) return null;

  const key = metricName.toLowerCase().replace(/\s+/g, '_');

  // Check for train_/test_/cv_ prefixed versions
  const baseKey = key.replace(/^(train_|test_|cv_)/, '');

  const config = METRIC_THRESHOLDS[key] || METRIC_THRESHOLDS[baseKey];

  if (!config || config.direction === 'neutral') return null;

  if (config.direction === 'higher_is_better') {
    if (config.greenThreshold !== undefined && value > config.greenThreshold) return 'good';
    if (config.yellowThreshold !== undefined && value > config.yellowThreshold) return 'fair';
    return 'poor';
  }

  if (config.direction === 'lower_is_better') {
    if (config.greenThreshold !== undefined && value < config.greenThreshold) return 'good';
    if (config.yellowThreshold !== undefined && value < config.yellowThreshold) return 'fair';
    return 'poor';
  }

  return null;
}

/**
 * Text colour for a metric value: a CSS colour built from theme tokens, which
 * passes 4.5:1 in every theme. The body text colour when there is no judgement.
 */
export function getMetricColor(metricName: string, value: number): string {
  const rating = getMetricRating(metricName, value);
  if (rating === 'good') return COLOR_GOOD;
  if (rating === 'fair') return COLOR_WARNING;
  if (rating === 'poor') return COLOR_BAD;
  return COLOR_NEUTRAL;
}

/**
 * Check if a metric has a known direction (for sorting purposes).
 */
export function isHigherBetter(metricName: string): boolean | null {
  const key = metricName.toLowerCase().replace(/\s+/g, '_').replace(/^(train_|test_|cv_)/, '');
  const config = METRIC_THRESHOLDS[key];
  if (!config || config.direction === 'neutral') return null;
  return config.direction === 'higher_is_better';
}

// ---------------------------------------------------------------
// H4: evaluateGroupR2Regime — regime-shift detector for per-group test R²
// ---------------------------------------------------------------

export interface GroupR2 {
  group: string;
  testR2: number;
}

export interface GroupR2Eval {
  severity: 'ok' | 'warn' | 'critical';
  /** Fraction of groups with test R² < 0 (0.0 .. 1.0). */
  negativeFraction: number;
  /** Names of the offending groups. */
  negativeGroups: string[];
}

/**
 * Evaluate whether a set of per-group test R² values signal a regime shift.
 *
 * - ok: every group's test R² is >= 0.
 * - warn: at least one group is negative but <= 50% are.
 * - critical: more than 50% of groups have negative test R² — typically
 *   means the held-out window hit a structural break (e.g. 2020 COVID
 *   shock) and the model should be re-scoped (shorter test window,
 *   regime-aware recipe, etc.).
 */
export function evaluateGroupR2Regime(rows: GroupR2[]): GroupR2Eval {
  const valid = rows.filter(
    r => typeof r.testR2 === 'number' && !isNaN(r.testR2)
  );
  const negativeGroups = valid.filter(r => r.testR2 < 0).map(r => r.group);
  const negativeFraction =
    valid.length === 0 ? 0 : negativeGroups.length / valid.length;
  let severity: GroupR2Eval['severity'] = 'ok';
  if (negativeFraction > 0.5) severity = 'critical';
  else if (negativeFraction > 0) severity = 'warn';
  return { severity, negativeFraction, negativeGroups };
}

// ---------------------------------------------------------------
// H5: classifyVif — multicollinearity severity for coefficient tables
// ---------------------------------------------------------------

export type VifSeverity = 'ok' | 'warn' | 'critical';

/**
 * Classify a VIF value:
 *   - VIF <= 10 or NaN: ok
 *   - 10 < VIF <= 30: warn (multicollinearity worth flagging)
 *   - VIF > 30 or Infinity: critical (near-perfect collinearity)
 */
export function classifyVif(vif: number): VifSeverity {
  if (vif === null || vif === undefined || isNaN(vif)) return 'ok';
  if (!isFinite(vif) || vif > 30) return 'critical';
  if (vif > 10) return 'warn';
  return 'ok';
}
