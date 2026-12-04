/**
 * Grouped Analysis for Model Comparison: average a nested run's per-group
 * output rows into one series per model.
 */
import type { OutputRow } from '../../../types/modelResults';

/**
 * Average output rows across groups, one row per (model_id, date, split).
 *
 * `actuals`, `fitted` and `residuals` are the plain mean over the groups that
 * have a row for that date and split, and `group` is cleared. The row keeps its
 * `model_id`, the same id the ranked model list uses, so every panel that
 * matches outputs to ranked models by `model_id` still finds them.
 */
export function averageOutputsAcrossGroups(rows: OutputRow[]): OutputRow[] {
  const buckets = new Map<string, OutputRow[]>();
  for (const row of rows) {
    const key = `${row.model_id}::${String(row.date ?? 'none')}::${row.split}`;
    const bucket = buckets.get(key);
    if (bucket) bucket.push(row);
    else buckets.set(key, [row]);
  }
  const mean = (values: number[]) => values.reduce((s, v) => s + v, 0) / values.length;
  const out: OutputRow[] = [];
  for (const bucket of buckets.values()) {
    out.push({
      ...bucket[0],
      group: undefined,
      actuals: mean(bucket.map((r) => r.actuals)),
      fitted: mean(bucket.map((r) => r.fitted)),
      residuals: mean(bucket.map((r) => r.residuals)),
    });
  }
  return out;
}
