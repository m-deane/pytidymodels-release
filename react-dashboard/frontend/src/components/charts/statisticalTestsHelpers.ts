/**
 * Pure rules of the Statistical Tests panel: the response shape, how a
 * p-value and a category tile are worded, which group the panel starts on and
 * when a stacked-groups run needs a warning.
 */

export interface TestResult {
  category: string;
  test: string;
  statistic: number | null;
  p_value: number | null;
  color: 'green' | 'yellow' | 'red' | 'gray';
  interpretation: string;
}

/** One tile of the summary row, as the statistical-tests route sends it. */
export interface CategorySummary {
  category: string;
  /** Worst colour across the category's tests. */
  color: string;
  pass_count: number;
  fail_count: number;
  total: number;
}

export interface VIFResult {
  feature: string;
  vif: number | null;
  interpretation: string;
  color: string;
}

export interface StatisticalTestsResponse {
  results: TestResult[];
  summary: CategorySummary[];
  vif_all: VIFResult[] | null;
}

/** Categories whose tests read the rows as one ordered series. */
export const SERIES_CATEGORIES: readonly string[] = ['stationarity', 'autocorrelation'];

/** Smallest p-value printed in full; anything below prints as "<0.0001". */
export const MIN_PRINTED_P = 0.0001;

export function formatStatistic(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '--';
  return val.toFixed(4);
}

/** A p-value to four decimals; one that would round to 0.0000 prints as "<0.0001". */
export function formatPValue(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return '--';
  if (p < MIN_PRINTED_P) return '<0.0001';
  return p.toFixed(4);
}

/** Tile text: how many of the category's tests passed. */
export function categoryTileText(cat: Pick<CategorySummary, 'pass_count' | 'total'>): string {
  return `${cat.pass_count} of ${cat.total} pass`;
}

/**
 * The group the panel tests: the user's choice, else the first group when the
 * data has groups, else '' (every row). '' is also the stacked choice.
 */
export function resolveGroupValue(
  choice: string | null,
  groupColumn: string | null | undefined,
  availableGroups: string[],
): string {
  if (choice !== null) return choice;
  return groupColumn && availableGroups.length > 0 ? availableGroups[0] : '';
}

/**
 * Warning for a run on every group stacked in one series, or null. Only the
 * stationarity and autocorrelation tests are affected; distribution and
 * relationship tests on all rows are valid.
 */
export function stackedGroupsWarning(input: {
  groupColumn: string | null | undefined;
  nGroups: number;
  groupVal: string;
  categories: Iterable<string>;
}): string | null {
  if (!input.groupColumn || input.nGroups < 2 || input.groupVal !== '') return null;
  const affected = [...input.categories].filter((c) => SERIES_CATEGORIES.includes(c));
  if (affected.length === 0) return null;
  const names = affected.length === 2 ? 'Stationarity and autocorrelation' : affected[0][0].toUpperCase() + affected[0].slice(1);
  return (
    `${names} tests on all ${input.nGroups} groups stacked in one series are not valid: ` +
    'the rows of different groups are interleaved. Choose one group to test a single series. ' +
    'Distribution and relationship tests are not affected.'
  );
}
