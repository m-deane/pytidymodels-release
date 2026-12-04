/**
 * Pick the default target (outcome) column for a freshly loaded dataset.
 *
 * Candidates are numeric columns (int64 / float64) whose names do not contain
 * year, month or day. Among them, in order:
 *   1. a column named exactly y, target, outcome, response or label (any case);
 *   2. a name containing sales, target, value, revenue, count or amount;
 *   3. the first candidate.
 * Returns null when there is no numeric candidate.
 *
 * Step 1 exists because `date, x1, y` used to default to `x1`
 * (report 08, finding 6); steps 2-3 are the previous rule, unchanged.
 */
const CONVENTIONAL_OUTCOME_NAMES = new Set(['y', 'target', 'outcome', 'response', 'label']);
const PREFERRED_OUTCOME_PATTERN = /sales|target|value|revenue|count|amount/i;
const DATE_PART_PATTERN = /year|month|day/i;

export function pickOutcomeColumn(columnInfo: ReadonlyArray<{ name: string; dtype: string }>): string | null {
  const numeric = columnInfo.filter(
    (c) => (c.dtype === 'int64' || c.dtype === 'float64') && !DATE_PART_PATTERN.test(c.name),
  );
  const pick =
    numeric.find((c) => CONVENTIONAL_OUTCOME_NAMES.has(c.name.toLowerCase())) ??
    numeric.find((c) => PREFERRED_OUTCOME_PATTERN.test(c.name)) ??
    numeric[0];
  return pick?.name ?? null;
}
