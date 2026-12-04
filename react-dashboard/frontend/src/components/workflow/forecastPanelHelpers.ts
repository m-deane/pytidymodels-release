/**
 * Pure rules of the Forecast panel: the values table and its CSV, the labels
 * of the result chips, the future-predictors template and the rows sent for
 * "hold each predictor at its last value".
 */
import type { ForecastInputs, ForecastResult } from '../../types';
import { objectsToCSV } from '../../utils/csvExport';
import { outputTimestamp } from '../../utils/outputDates';

export interface ForecastTableRow {
  date: string;
  forecast: number | null;
  lower: number | null;
  upper: number | null;
}

function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** A forecast date as shown and exported: the day, with the time only when it has one. */
export function forecastDateLabel(value: string): string {
  return outputTimestamp(value) ?? value;
}

/** True when the forecast carries a lower and an upper bound for every date. */
export function hasInterval(result: ForecastResult): boolean {
  return (
    Array.isArray(result.lower) &&
    Array.isArray(result.upper) &&
    result.lower.length === result.predictions.length &&
    result.upper.length === result.predictions.length
  );
}

/** One row per forecast date. A missing number is null, never 0. */
export function forecastTableRows(result: ForecastResult): ForecastTableRow[] {
  const interval = hasInterval(result);
  return result.predictions.map((prediction, index) => ({
    date: forecastDateLabel(result.dates[index] ?? String(index + 1)),
    forecast: finite(prediction),
    lower: interval ? finite(result.lower?.[index]) : null,
    upper: interval ? finite(result.upper?.[index]) : null,
  }));
}

/**
 * Text as a spreadsheet will keep it. A cell that starts with `=`, `+`, `-`,
 * `@`, a tab or a carriage return is read as a formula by spreadsheet
 * programs, so it gets a leading apostrophe. Numbers are never passed here.
 */
export function spreadsheetSafeText(text: string): string {
  return /^[=+\-@\t\r]/.test(text) ? `'${text}` : text;
}

/** The table as CSV text. Interval columns appear only when the forecast has them. */
export function forecastCsv(result: ForecastResult, delimiter = ','): string {
  const interval = hasInterval(result);
  const rows = forecastTableRows(result).map((row) => {
    const record: Record<string, unknown> = {
      date: spreadsheetSafeText(row.date),
      forecast: row.forecast,
    };
    if (interval) {
      record.lower = row.lower;
      record.upper = row.upper;
    }
    return record;
  });
  return objectsToCSV(rows, { delimiter });
}

/** 0.95 as "95%"; 0.925 as "92.5%". */
export function coverageLabel(coverage: number): string {
  return `${Number((coverage * 100).toFixed(2))}%`;
}

const FREQUENCY_NAMES: Record<string, string> = {
  D: 'Daily',
  B: 'Business daily',
  W: 'Weekly',
  MS: 'Monthly (month start)',
  M: 'Monthly (month end)',
  ME: 'Monthly (month end)',
  QS: 'Quarterly (quarter start)',
  Q: 'Quarterly (quarter end)',
  QE: 'Quarterly (quarter end)',
  YS: 'Yearly (year start)',
  AS: 'Yearly (year start)',
  Y: 'Yearly (year end)',
  YE: 'Yearly (year end)',
  A: 'Yearly (year end)',
  H: 'Hourly',
  h: 'Hourly',
  T: 'Every minute',
  min: 'Every minute',
  S: 'Every second',
  s: 'Every second',
};

/**
 * A frequency code in words. "auto" means the server could not tell the
 * frequency from the dates, so it is reported as not detected.
 */
export function frequencyLabel(code: string): string {
  if (!code || code === 'auto') return 'Not detected';
  const base = code.split('-', 1)[0];
  return FREQUENCY_NAMES[code] ?? FREQUENCY_NAMES[base] ?? code;
}

/** Number of future values the analyst has to supply: predictors times dates. */
export function futureValueCount(inputs: ForecastInputs): number {
  return inputs.predictors.length * inputs.steps;
}

/** Sentence shown before a run when the model reads predictors. */
export function futureInputsSentence(inputs: ForecastInputs): string {
  const count = inputs.predictors.length;
  const predictors = `${count} predictor${count === 1 ? '' : 's'}`;
  const dates = `${inputs.steps} forecast date${inputs.steps === 1 ? '' : 's'}`;
  const each = count === 1 ? 'it' : 'each';
  return (
    `This model needs future values of ${predictors} (${inputs.predictors.join(', ')}): ` +
    `one value of ${each} for each of the ${dates}, ${futureValueCount(inputs)} in all.`
  );
}

function templateColumns(inputs: ForecastInputs): string[] {
  const columns = [inputs.date_column];
  if (inputs.group_column) columns.push(inputs.group_column);
  return [...columns, ...inputs.predictors];
}

/**
 * The template the analyst fills in: the date column, the group column of a
 * grouped fit, and the model's own predictors, with one row per future date
 * and the predictor cells left empty.
 */
export function templateCsv(inputs: ForecastInputs): string {
  const columns = templateColumns(inputs);
  const dates = inputs.future_dates.length > 0 ? inputs.future_dates : [''];
  const rows = dates.map((date) => {
    const record: Record<string, unknown> = {};
    for (const column of columns) record[column] = '';
    record[inputs.date_column] = spreadsheetSafeText(date);
    if (inputs.group_column) record[inputs.group_column] = spreadsheetSafeText(inputs.group ?? '');
    return record;
  });
  return objectsToCSV(rows);
}

/** Why "hold at last value" cannot be used, or null when it can. */
export function holdLastBlockedReason(inputs: ForecastInputs): string | null {
  if (inputs.future_dates.length === 0) {
    return 'The dates after the fitted data could not be worked out, so the rows cannot be built. Upload a file instead.';
  }
  const missing = inputs.predictors.filter(
    (name) => inputs.last_values[name] === null || inputs.last_values[name] === undefined,
  );
  if (missing.length > 0) {
    return `No last value is known for ${missing.join(', ')}. Upload a file instead.`;
  }
  return null;
}

/** The future rows with every predictor at its last observed value. */
export function holdLastRows(inputs: ForecastInputs): Array<Record<string, unknown>> {
  return inputs.future_dates.map((date) => {
    const row: Record<string, unknown> = { [inputs.date_column]: date };
    if (inputs.group_column) row[inputs.group_column] = inputs.group ?? '';
    for (const name of inputs.predictors) row[name] = inputs.last_values[name];
    return row;
  });
}

/** Chart and table note for a forecast made with predictors held at their last value. */
export function heldScenarioNote(lastDate?: string | null): string {
  const when = lastDate ? ` (${lastDate})` : '';
  return (
    `Scenario: every predictor is held at its last observed value${when}. ` +
    'This is not a forecast of the predictors themselves.'
  );
}

/**
 * The refusal for a model that reads predictors, in the panel's own words.
 * The server names the predictors in the first parentheses of its message.
 */
export function isMissingPredictorsError(message: string): boolean {
  return /exogenous predictors/i.test(message);
}

/** True when history ends before the forecast starts, so a joining line makes sense. */
export function historyLeadsIntoForecast(result: ForecastResult): boolean {
  const dates = result.historical_dates;
  if (!dates || dates.length === 0 || result.dates.length === 0) return false;
  const last = outputTimestamp(dates[dates.length - 1]);
  const first = outputTimestamp(result.dates[0]);
  return last !== null && first !== null && last < first;
}
