import { metricTitle } from '../../utils/metricLabels';

/**
 * Format metric name for display (train_smape → Train SMAPE). The names are
 * the shared ones in utils/metricLabels.
 */
export function formatMetricName(metric: string): string {
  return metricTitle(metric);
}

/**
 * Calculate robust min/max range using percentile clipping to handle outliers
 */
export function calculateRobustRange(
  values: number[],
  clipPercentile: number = 2.0,
): [number, number] {
  if (values.length === 0) {
    return [0, 1];
  }

  const cleanValues = values.filter((v) => !isNaN(v) && isFinite(v));
  if (cleanValues.length === 0) {
    return [0, 1];
  }

  const sorted = [...cleanValues].sort((a, b) => a - b);
  const n = sorted.length;

  const lowerIdx = Math.floor((clipPercentile / 100) * n);
  const upperIdx = Math.ceil(((100 - clipPercentile) / 100) * n) - 1;

  let robustMin = sorted[Math.max(0, lowerIdx)];
  let robustMax = sorted[Math.min(n - 1, upperIdx)];

  if (robustMin === robustMax) {
    const epsilon = Math.abs(robustMin) * 0.1 || 0.1;
    robustMin -= epsilon;
    robustMax += epsilon;
  }

  return [robustMin, robustMax];
}
