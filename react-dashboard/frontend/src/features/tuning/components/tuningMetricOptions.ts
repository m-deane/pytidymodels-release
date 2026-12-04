/**
 * Which metrics the Tuning page can show.
 *
 * The landscape lists every metric the run computed, but its rows may carry
 * one of them only (the metric that was tuned on). A metric with no rows has
 * nothing to plot, so it is not offered: choosing it would empty the page.
 */

/** Metrics that occur on at least one row, in first-seen order. */
export function metricsWithRows(combinations: ReadonlyArray<{ metric?: string | null }>): string[] {
  const seen: string[] = [];
  for (const combo of combinations) {
    const metric = combo.metric;
    if (typeof metric === 'string' && metric.length > 0 && !seen.includes(metric)) {
      seen.push(metric);
    }
  }
  return seen;
}

/**
 * The metric the page shows: the user's choice while it still has rows,
 * otherwise the tuned metric (the metric of the first row, which is the one
 * the Best Configuration card reports).
 */
export function activeTuningMetric(chosen: string, options: readonly string[]): string {
  return options.includes(chosen) ? chosen : (options[0] ?? '');
}
