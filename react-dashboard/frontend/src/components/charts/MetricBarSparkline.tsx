/**
 * MetricBarSparkline - Mini SVG bar chart showing a single model's metric
 * relative to all other models. Color-coded: green (best), red (worst), gray (middle).
 * Suitable for embedding in table cells.
 */

interface MetricBarSparklineProps {
  /** The metric value for this model */
  value: number | undefined;
  /** All metric values across models (for normalization) */
  allValues: number[];
  /** Width of the SVG */
  width?: number;
  /** Height of the SVG */
  height?: number;
  /** Whether lower values are better (true for RMSE, MAE; false for R-squared, MDA) */
  lowerIsBetter?: boolean;
}

/**
 * Rank colour from worst -> middle -> best. The pass/warn/fail meaning is
 * semantically required, so this keeps the diverging encoding but reads it from
 * the active palette's status tokens (`--success`/`--warning`/`--destructive`/
 * `--muted`) — each tuned for AA contrast on every palette (light included) —
 * instead of fixed hex that would clash off the emerald palette.
 */
function getBarColor(percentile: number): string {
  // percentile: 0 = worst, 1 = best
  if (percentile >= 0.8) return 'var(--success)'; // best
  if (percentile >= 0.6) return 'var(--status-pass, var(--success))'; // good
  if (percentile >= 0.4) return 'var(--muted)'; // middle
  if (percentile >= 0.2) return 'var(--warning)'; // weak
  return 'var(--destructive)'; // worst
}

export function MetricBarSparkline({
  value,
  allValues,
  width = 50,
  height = 16,
  lowerIsBetter = true,
}: MetricBarSparklineProps) {
  if (value === undefined || allValues.length === 0) {
    return (
      <svg width={width} height={height} className="inline-block align-middle">
        <rect x={0} y={0} width={width} height={height} rx={2} fill="var(--bg-tertiary, #1e293b)" />
      </svg>
    );
  }

  const defined = allValues.filter((v) => v !== undefined && !isNaN(v));
  if (defined.length === 0) return null;

  const min = Math.min(...defined);
  const max = Math.max(...defined);
  const range = max - min;

  // Normalized position 0..1 within the range
  const normalized = range === 0 ? 0.5 : (value - min) / range;
  // For lower-is-better, invert so that lower value = higher percentile (better)
  const percentile = lowerIsBetter ? 1 - normalized : normalized;

  // Visually, "best" should be the longest bar. Use percentile for width.
  const fillWidth = Math.max(4, percentile * (width - 4) + 2);

  const color = getBarColor(percentile);

  return (
    <svg width={width} height={height} className="inline-block align-middle">
      {/* Background track */}
      <rect x={0} y={0} width={width} height={height} rx={2} fill="var(--bg-tertiary, #1e293b)" opacity={0.5} />
      {/* Filled bar */}
      <rect x={0} y={0} width={fillWidth} height={height} rx={2} fill={color} opacity={0.85} />
    </svg>
  );
}
