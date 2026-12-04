/**
 * CV row-requirement pre-flight (ultra review 2026-06-10, finding 04 H6/U2).
 *
 * py_rsample.time_series_cv hard-fails with "Not enough data to create any
 * splits. Need at least {initial + lag + assess} rows" when the configured
 * windows exceed the dataset. Before this util, that failure only surfaced at
 * RUN time as a clipped toast. This module mirrors the backend's
 * `parse_period` conversion (py_rsample/period_parser.py) so the builder can
 * validate the CV config against the uploaded dataset's row count BEFORE the
 * run is submitted and show a clear inline message.
 *
 * Conversion contract (must stay in sync with period_parser.py):
 *   - integer "rows" values are used directly
 *   - period strings use approximate day equivalents:
 *       month = 30 days, year = 365 days, week = 7 days
 *   - rows = round(period_days * rows_per_day), min 1, where
 *       rows_per_day = (n_rows - 1) / span_days   (span = last - first date)
 *   - a split needs `initial + lag + assess` rows; the dashboard never sends
 *     `lag`, so the minimum is `initial + assess`.
 */

export type CvWindowUnit = 'days' | 'weeks' | 'months' | 'years' | 'rows';

/** Subset of TimeSeriesSplitConfig the pre-flight needs. */
export interface CvPreflightConfig {
  cvEnabled: boolean;
  initial: number;
  assess: number;
  skip: number;
  slices: number;
  windowUnit: CvWindowUnit;
  initialUnit?: CvWindowUnit;
  assessUnit?: CvWindowUnit;
  skipUnit?: CvWindowUnit;
}

export interface CvPreflightResult {
  /** True when the dataset can produce at least one CV fold. */
  ok: boolean;
  /** Minimum rows time_series_cv needs for one fold (initial + assess). */
  requiredRows: number;
  availableRows: number;
  initialRows: number;
  assessRows: number;
  /** Estimated achievable folds (capped at the requested slice count). */
  estimatedSlices: number;
  requestedSlices: number;
  /** Human-readable problem statement; null when ok and folds are satisfied. */
  message: string | null;
}

const MS_PER_DAY = 86_400_000;

const DAYS_PER_UNIT: Record<Exclude<CvWindowUnit, 'rows'>, number> = {
  days: 1,
  weeks: 7,
  months: 30, // parse_period: month ≈ 30 days
  years: 365, // parse_period: year ≈ 365 days
};

/** Extract valid Date objects for a column from parsed-CSV row objects. */
export function extractColumnDates(
  rows: Array<Record<string, unknown>> | undefined | null,
  dateColumn: string | null | undefined,
): Date[] {
  if (!rows || !dateColumn) return [];
  const dates: Date[] = [];
  for (const row of rows) {
    const val = row[dateColumn];
    if (val === null || val === undefined || val === '') continue;
    const parsed = new Date(val as string);
    if (!isNaN(parsed.getTime())) dates.push(parsed);
  }
  return dates;
}

function periodToRows(
  value: number,
  unit: CvWindowUnit,
  rowsPerDay: number | null,
): number | null {
  if (!Number.isFinite(value) || value < 0) return null;
  if (unit === 'rows') return Math.round(value);
  if (rowsPerDay === null) return null;
  const days = value * DAYS_PER_UNIT[unit];
  // Mirror parse_period: max(1, round(...)) — every non-row period maps to >= 1 row.
  return Math.max(1, Math.round(days * rowsPerDay));
}

/**
 * Validate a time-series CV configuration against the dataset size.
 *
 * Returns `null` when the pre-flight cannot be computed reliably (CV
 * disabled, no data, or period units configured but no usable date column) —
 * callers should treat `null` as "no opinion", never as a failure.
 */
export function computeCvPreflight(
  config: CvPreflightConfig | null | undefined,
  availableRows: number | null | undefined,
  dates: Date[] | null | undefined,
): CvPreflightResult | null {
  if (!config || !config.cvEnabled) return null;
  if (!availableRows || availableRows < 2) return null;

  const iUnit = config.initialUnit || config.windowUnit;
  const aUnit = config.assessUnit || config.windowUnit;
  const sUnit = config.skipUnit || config.windowUnit;

  // rows-per-day is only needed when at least one window is period-based.
  let rowsPerDay: number | null = null;
  if (iUnit !== 'rows' || aUnit !== 'rows' || sUnit !== 'rows') {
    if (!dates || dates.length < 2) return null;
    const times = dates.map((d) => d.getTime());
    const spanDays = (Math.max(...times) - Math.min(...times)) / MS_PER_DAY;
    if (spanDays <= 0) return null;
    // parse_period uses the dataset's own density: (n_rows - 1) / span.
    rowsPerDay = (dates.length - 1) / spanDays;
  }

  const initialRows = periodToRows(config.initial, iUnit, rowsPerDay);
  const assessRows = periodToRows(config.assess, aUnit, rowsPerDay);
  const skipRows = periodToRows(config.skip, sUnit, rowsPerDay) ?? 0;
  if (initialRows === null || assessRows === null) return null;

  const requiredRows = initialRows + assessRows;
  const ok = availableRows >= requiredRows;

  const requestedSlices = Math.max(1, config.slices || 1);
  const stride = Math.max(1, skipRows + assessRows);
  const estimatedSlices = ok
    ? Math.min(
        requestedSlices,
        Math.floor((availableRows - requiredRows) / stride) + 1,
      )
    : 0;

  let message: string | null = null;
  if (!ok) {
    const fmtWindow = (value: number, unit: CvWindowUnit, rows: number) =>
      unit === 'rows' ? `${rows} rows` : `${value} ${unit} ≈ ${rows} rows`;
    message =
      `Time-series CV cannot create any folds with this dataset: it needs at least ` +
      `${requiredRows} rows — initial window (${fmtWindow(config.initial, iUnit, initialRows)}) + ` +
      `assessment window (${fmtWindow(config.assess, aUnit, assessRows)}) — but the dataset has ` +
      `${availableRows} rows. Reduce the initial/assessment windows, switch the window unit, ` +
      `or disable cross-validation.`;
  } else if (estimatedSlices < requestedSlices) {
    message =
      `Dataset supports approximately ${estimatedSlices} of the ${requestedSlices} requested ` +
      `CV folds. The run will proceed with fewer folds; reduce the windows for more.`;
  }

  return {
    ok,
    requiredRows,
    availableRows,
    initialRows,
    assessRows,
    estimatedSlices,
    requestedSlices,
    message,
  };
}
