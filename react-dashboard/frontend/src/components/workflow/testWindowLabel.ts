/**
 * The "≈ N months of test data" note beside the train proportion.
 *
 * The test rows are a share of the file's rows. On grouped data the split runs
 * within each group, so the window is the rows of one group, not of the file:
 * rows are divided by the number of groups and the note says "per group"
 * (an average; groups of different lengths differ). A random split has no
 * contiguous test window, so it gets no note.
 */
import type { FrequencyResult } from '../../utils/frequencyDetection';

export interface TestWindowOptions {
  /** Number of series the rows are divided between; 1 or less means ungrouped. */
  groupCount?: number | null;
  /** True for a shuffled split, which has no test window in time. */
  randomSplit?: boolean;
}

/** Distinct values of the group column: full-file stats first, then the column profile, then the rows. */
export function countGroups(
  parsedData:
    | {
        groupStats?: Record<string, Array<{ group: string }>>;
        columnInfo?: Array<{ name: string; uniqueCount?: number }>;
        data?: Array<Record<string, unknown>>;
      }
    | null
    | undefined,
  groupColumn: string | null | undefined,
): number {
  if (!parsedData || !groupColumn) return 1;
  const fromStats = parsedData.groupStats?.[groupColumn]?.length;
  if (fromStats && fromStats > 0) return fromStats;
  const fromProfile = parsedData.columnInfo?.find((column) => column.name === groupColumn)?.uniqueCount;
  if (fromProfile && fromProfile > 0) return fromProfile;
  const seen = new Set<string>();
  for (const row of parsedData.data ?? []) {
    const value = row[groupColumn];
    if (value !== null && value !== undefined && value !== '') seen.add(String(value));
  }
  return Math.max(seen.size, 1);
}

function plural(count: number, unit: string): string {
  return `${count} ${unit}${count !== 1 ? 's' : ''}`;
}

function windowLength(raw: FrequencyResult['rawFrequency'], testRows: number): string {
  if (raw === 'daily' || raw === 'business-daily') {
    const months = Math.round(testRows / 30);
    return months <= 0 ? plural(testRows, 'day') : plural(months, 'month');
  }
  if (raw === 'weekly' || raw === 'bi-weekly') {
    const weeks = raw === 'weekly' ? testRows : testRows * 2;
    const months = Math.round(weeks / 4.3);
    return months <= 0 ? plural(weeks, 'week') : plural(months, 'month');
  }
  if (raw === 'monthly') return plural(testRows, 'month');
  if (raw === 'quarterly') return plural(testRows * 3, 'month');
  if (raw === 'yearly') return plural(testRows, 'year');
  return plural(testRows, 'row');
}

/**
 * e.g. "≈ 3 months of test data", or "About 38 months of test data per group"
 * on grouped data. Null when no frequency is known, the split is random, or
 * the test share rounds to no rows.
 */
export function deriveTestWindowLabel(
  freq: FrequencyResult | undefined,
  trainProp: number,
  totalRows: number | undefined,
  options: TestWindowOptions = {},
): string | null {
  if (options.randomSplit) return null;
  if (!freq || !totalRows || totalRows <= 0) return null;
  const groups = options.groupCount && options.groupCount > 1 ? options.groupCount : 1;
  const testRows = Math.round(((1 - trainProp) * totalRows) / groups);
  if (testRows <= 0) return null;
  const length = windowLength(freq.rawFrequency, testRows);
  return groups > 1 ? `About ${length} of test data per group` : `≈ ${length} of test data`;
}
