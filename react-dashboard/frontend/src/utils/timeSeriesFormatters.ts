/**
 * Time-series window formatters.
 *
 * Shared between the run payload bridge (`services/workflowExecutionService.ts`)
 * and the generated-code preview (`utils/codeGenerator.ts`) so the Python the
 * dashboard *shows* matches the payload it actually *sends* to the backend.
 *
 * `py_rsample.time_series_cv` accepts `initial`/`assess`/`skip` as
 * `Union[str, int, pd.Timedelta]`:
 *   - a bare integer means a *row count* window;
 *   - a string like "2 years" / "3 months" means a *period* window.
 *
 * `formatTimeSeriesValue` mirrors that: 'rows' stays a raw number, every other
 * unit becomes a `"<value> <unit>"` string. This is the single source of truth
 * for that mapping — do not re-inline it.
 */

/** Window unit accepted by the time-series split panel. */
export type TimeSeriesWindowUnit = 'days' | 'weeks' | 'months' | 'years' | 'rows';

/**
 * Format a time-series window value for the backend / generated code.
 *
 * @param value numeric window size (e.g. 2, 12, 30)
 * @param unit  one of 'rows' | 'days' | 'weeks' | 'months' | 'years'
 * @returns the raw `value` when `unit === 'rows'`, otherwise `"<value> <unit>"`
 */
export function formatTimeSeriesValue(value: number, unit: string): string | number {
  if (unit === 'rows') return value;
  return `${value} ${unit}`;
}
