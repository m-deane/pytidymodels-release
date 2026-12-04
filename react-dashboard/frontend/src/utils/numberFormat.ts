/**
 * Number Formatting Utility
 * Provides consistent decimal precision across the dashboard
 */

const STORAGE_KEY = 'dashboard-decimal-precision';
const DEFAULT_PRECISION = 2;

/**
 * Get the current decimal precision from localStorage
 */
export function getDecimalPrecision(): number {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored !== null) {
      const val = parseInt(stored, 10);
      if (val >= 0 && val <= 4) return val;
    }
  } catch {
    // localStorage unavailable
  }
  return DEFAULT_PRECISION;
}

/**
 * Set the decimal precision in localStorage
 */
export function setDecimalPrecision(precision: number): void {
  try {
    localStorage.setItem(STORAGE_KEY, String(precision));
  } catch {
    // localStorage unavailable
  }
}

/**
 * Format a number to the given decimal precision
 * Handles undefined/NaN gracefully
 */
export function formatNumber(
  value: number | undefined | null,
  decimals?: number,
  options?: { fallback?: string; suffix?: string; prefix?: string }
): string {
  const fallback = options?.fallback ?? '-';
  const suffix = options?.suffix ?? '';
  const prefix = options?.prefix ?? '';

  if (value === undefined || value === null || isNaN(value)) return fallback;

  const d = decimals ?? getDecimalPrecision();
  return `${prefix}${value.toFixed(d)}${suffix}`;
}

/**
 * Format a metric value with metric-aware defaults
 * Uses the global precision setting but respects metric-specific formatting
 */
export function formatMetricWithPrecision(
  value: number | undefined,
  metric: string,
  decimals?: number
): string {
  if (value === undefined) return '-';

  const d = decimals ?? getDecimalPrecision();

  if (metric.includes('smape') || metric.includes('mape')) {
    return `${value.toFixed(d)}%`;
  }

  if (metric.includes('p_value')) {
    if (value < 0.001) return '<0.001';
    return value.toFixed(Math.max(d, 3)); // p-values need at least 3 decimals
  }

  return value.toFixed(d);
}

// ---------------------------------------------------------------------------
// Canonical metric formatter (roadmap Phase 3, CD-7)
//
// Single source of truth that every table, chart tooltip and KPI feeds from.
// Replaces the three divergent formatters (Details `formatMetric`, Leaderboard
// locale-vs-fixed branch, Tuning exponential branch) so a column never mixes
// `1,234.5` and `0.0123`. Honours the global decimal-precision store.
// ---------------------------------------------------------------------------

export interface FormatMetricOptions {
  /** Metric key — drives %-suffix, p-value floor, etc. Optional. */
  metric?: string;
  /** Override the global decimal precision. */
  precision?: number;
  /** Returned when the value is null/undefined/NaN (default '-'). */
  fallback?: string;
  /** Group thousands with locale separators (default true). */
  grouping?: boolean;
}

/** Whether a metric key (`mda`, `test_mda`, `cv_mda`, ...) names an MDA. */
function isMdaKey(metric: string): boolean {
  return /(^|_)mda$/.test(metric);
}

/**
 * Format a metric value consistently across the whole dashboard.
 *
 *  - percentage metrics (smape/mape) get a trailing `%`
 *  - p-values floor at `<0.001` and keep ≥3 decimals
 *  - very small magnitudes (<1e-3, non-zero) use exponential notation so the
 *    value is not rendered as a misleading `0.0000`
 *  - everything else uses fixed precision with optional thousands grouping
 *
 * Two call forms:
 *
 *  - `formatMetric(name, value)`: the metric named first. The name decides the
 *    unit: SMAPE and MAPE get `%`; MDA, which the dashboard holds as a
 *    fraction in [0, 1], is shown as a percentage (0.62 is `62.00%`). The
 *    precision is the stored Decimals setting, a missing value is `-`, and
 *    thousands are not grouped (as in the Model Comparison table).
 *  - `formatMetric(value, options)`: the value first, for callers that set
 *    their own precision, grouping or fallback. MDA is not converted here.
 */
export function formatMetric(
  name: string,
  value: number | undefined | null,
  options?: Omit<FormatMetricOptions, 'metric'>
): string;
export function formatMetric(
  value: number | undefined | null,
  options?: FormatMetricOptions
): string;
export function formatMetric(
  first: string | number | undefined | null,
  second?: number | null | FormatMetricOptions,
  third?: Omit<FormatMetricOptions, 'metric'>
): string {
  if (typeof first === 'string') {
    const name = first.toLowerCase();
    const named = second as number | undefined | null;
    const opts: FormatMetricOptions = { grouping: false, ...third, metric: name };
    if (isMdaKey(name)) {
      if (named === undefined || named === null || !Number.isFinite(named)) {
        return opts.fallback ?? '-';
      }
      return `${(named * 100).toFixed(opts.precision ?? getDecimalPrecision())}%`;
    }
    return formatMetricValueWith(named, opts);
  }
  return formatMetricValueWith(first, (second as FormatMetricOptions | undefined) ?? {});
}

function formatMetricValueWith(
  value: number | undefined | null,
  options: FormatMetricOptions
): string {
  const { metric, fallback = '-', grouping = true } = options;
  if (value === undefined || value === null || !Number.isFinite(value)) {
    return fallback;
  }

  const d = options.precision ?? getDecimalPrecision();
  const m = metric ?? '';

  // Percentage metrics
  if (m.includes('smape') || m.includes('mape')) {
    return `${value.toFixed(d)}%`;
  }

  // p-values (model + diagnostic) — floor + extra precision
  if (
    m.includes('p_value') ||
    m === 'ljung_box_pvalue' ||
    m === 'shapiro_wilk_p' ||
    m === 'jarque_bera_pvalue'
  ) {
    if (Math.abs(value) < 0.001 && value !== 0) return '<0.001';
    return value.toFixed(Math.max(d, 3));
  }

  // Very small non-zero magnitudes would print as 0.0000 at default precision —
  // fall back to exponential so the figure stays informative.
  if (value !== 0 && Math.abs(value) < Math.pow(10, -d)) {
    return value.toExponential(Math.max(d, 1));
  }

  if (grouping && Math.abs(value) >= 1000) {
    return value.toLocaleString(undefined, {
      minimumFractionDigits: d,
      maximumFractionDigits: d,
    });
  }

  return value.toFixed(d);
}
