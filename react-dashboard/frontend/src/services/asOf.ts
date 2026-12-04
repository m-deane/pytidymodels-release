/**
 * One as-of snapshot for every dashboard surface (R9).
 *
 * The Data tab stores it. Preview, explore, recipes, auto_ml, the workflow
 * run, what-if, and backtest send the same spec. Absent vintage column or
 * date means the request omits as_of and the backend keeps every row.
 */

export type AsOfSelection = 'latest' | 'exact';

export interface AsOfConfig {
  vintageColumn: string | null;
  asOfDate: string | null;
  selection: AsOfSelection;
}

export const EMPTY_AS_OF: AsOfConfig = {
  vintageColumn: null,
  asOfDate: null,
  selection: 'latest',
};

const EXACT_VINTAGE_NAME = /^(as_of_date|realtime_start|vintage|vintage_date)$/i;
const LOOSE_VINTAGE_NAME = /as_of|vintage|realtime_start/i;

export function suggestVintageColumn(columns: string[]): string | null {
  const exact = columns.find((column) => EXACT_VINTAGE_NAME.test(column));
  if (exact) return exact;
  return columns.find((column) => LOOSE_VINTAGE_NAME.test(column)) ?? null;
}

/** File columns in file order, then any role-assigned column the file list lacks. */
export function allFileColumns(
  columnInfo: Array<{ name: string }> | null | undefined,
  columnRoles: Array<{ column: string }>,
): string[] {
  const names = (columnInfo ?? []).map((column) => column.name);
  const seen = new Set(names);
  for (const entry of columnRoles) {
    if (!seen.has(entry.column)) {
      seen.add(entry.column);
      names.push(entry.column);
    }
  }
  return names;
}

/**
 * The observation-date column of a table that also has a vintage column: the
 * first datetime column other than the vintage column, else the first other
 * column with a parsed date range, else null.
 */
export function observationDateColumn(
  columnInfo: Array<{ name: string; dtype: string }> | null | undefined,
  dateRanges: Record<string, unknown> | null | undefined,
  vintageColumn: string | null | undefined,
): string | null {
  const datetime = (columnInfo ?? []).find(
    (column) => column.dtype === 'datetime64[ns]' && column.name !== vintageColumn,
  );
  if (datetime) return datetime.name;
  return Object.keys(dateRanges ?? {}).find((name) => name !== vintageColumn) ?? null;
}

export function asOfIsActive(asOf: AsOfConfig | null | undefined): boolean {
  return Boolean(asOf?.vintageColumn && asOf.asOfDate);
}

export interface AsOfRequestBody {
  as_of: {
    vintage_column: string;
    as_of_date: string;
    selection: AsOfSelection;
  };
  date_column?: string;
  group_column?: string;
}

export function asOfBody(
  asOf: AsOfConfig | null | undefined,
  dateColumn: string | null | undefined,
  groupColumn: string | null | undefined,
): AsOfRequestBody | undefined {
  if (!asOf?.vintageColumn || !asOf.asOfDate) return undefined;
  const body: AsOfRequestBody = {
    as_of: {
      vintage_column: asOf.vintageColumn,
      as_of_date: asOf.asOfDate,
      selection: asOf.selection || 'latest',
    },
  };
  if (dateColumn) body.date_column = dateColumn;
  if (groupColumn) body.group_column = groupColumn;
  return body;
}

export function appendAsOfParams(
  params: URLSearchParams,
  asOf: AsOfConfig | null | undefined,
  dateColumn: string | null | undefined,
  groupColumn: string | null | undefined,
): void {
  const body = asOfBody(asOf, dateColumn, groupColumn);
  if (!body) return;
  params.set('vintage_column', body.as_of.vintage_column);
  params.set('as_of_date', body.as_of.as_of_date);
  params.set('as_of_selection', body.as_of.selection);
  if (body.date_column) params.set('date_column', body.date_column);
  if (body.group_column) params.set('group_column', body.group_column);
}

/** Preview path, including the as-of query when a snapshot is active. */
export function previewPath(
  fileId: string,
  rows: number,
  data: {
    asOf?: AsOfConfig | null;
    dateColumn?: string | null;
    groupColumn?: string | null;
  },
): string {
  const params = new URLSearchParams({ rows: String(rows) });
  appendAsOfParams(params, data.asOf, data.dateColumn, data.groupColumn);
  return `/data/preview/${fileId}?${params.toString()}`;
}

export function mixedAsOfWarning(dates: Array<string | null | undefined>): string | null {
  const unique = new Set(dates.filter((date): date is string => Boolean(date)));
  if (unique.size > 1) return 'Compared runs used different as-of snapshots.';
  return null;
}

/** Inclusive calendar bounds for an as-of date input. */
export function vintageBounds(values: unknown[]): { min: string; max: string } | null {
  const dates = values
    .map((value) => String(value).slice(0, 10))
    .filter((value) => /^\d{4}-\d{2}-\d{2}$/.test(value))
    .sort();
  if (dates.length === 0) return null;
  return { min: dates[0], max: dates[dates.length - 1] };
}
