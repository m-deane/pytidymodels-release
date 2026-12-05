/**
 * Pure rules of the Forecast panel: the values table and its CSV, the labels
 * of the result chips, the future-predictors template and the rows sent for
 * "hold each predictor at its last value".
 */
import type { ForecastInputs, ForecastResult } from '../../types';
import { objectsToCSV } from '../../utils/csvExport';
import { outputDay, outputTimestamp } from '../../utils/outputDates';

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

function isKnown(value: unknown): boolean {
  return value !== null && value !== undefined;
}

/** The values the run's held-back test rows record on one future date, if any. */
function recordedOn(inputs: ForecastInputs, date: string): Record<string, unknown> {
  return inputs.recorded_values?.[date] ?? {};
}

/** The last future date whose predictor values the file records, or null. */
export function recordedThrough(inputs: ForecastInputs): string | null {
  const recorded = inputs.future_dates.filter(
    (date) => Object.keys(recordedOn(inputs, date)).length > 0,
  );
  return recorded.length > 0 ? recorded[recorded.length - 1] : null;
}

/**
 * The template the analyst fills in: the date column, the group column of a
 * grouped fit, and the model's own predictors, with one row per future date.
 * Values the file already records for a date (held-back test rows) are
 * filled in; every other predictor cell is left empty.
 */
export function templateCsv(inputs: ForecastInputs): string {
  const columns = templateColumns(inputs);
  const dates = inputs.future_dates.length > 0 ? inputs.future_dates : [''];
  const rows = dates.map((date) => {
    const record: Record<string, unknown> = {};
    for (const column of columns) record[column] = '';
    record[inputs.date_column] = spreadsheetSafeText(date);
    if (inputs.group_column) record[inputs.group_column] = spreadsheetSafeText(inputs.group ?? '');
    const recorded = recordedOn(inputs, date);
    for (const name of inputs.predictors) {
      const value = recorded[name];
      if (typeof value === 'number') record[name] = value;
      else if (typeof value === 'string') record[name] = spreadsheetSafeText(value);
      else if (typeof value === 'boolean') record[name] = value;
    }
    return record;
  });
  return objectsToCSV(rows);
}

/**
 * The future rows of the "hold at last value" scenario. A predictor takes the
 * value the file records on a date (held-back test rows) and, after that, is
 * held at the last value known: recorded, else the last fitted one.
 */
export function holdLastRows(inputs: ForecastInputs): Array<Record<string, unknown>> {
  const current: Record<string, unknown> = { ...inputs.last_values };
  return inputs.future_dates.map((date) => {
    const recorded = recordedOn(inputs, date);
    const row: Record<string, unknown> = { [inputs.date_column]: date };
    if (inputs.group_column) row[inputs.group_column] = inputs.group ?? '';
    for (const name of inputs.predictors) {
      if (isKnown(recorded[name])) current[name] = recorded[name];
      row[name] = current[name];
    }
    return row;
  });
}

/** Why "hold at last value" cannot be used, or null when it can. */
export function holdLastBlockedReason(inputs: ForecastInputs): string | null {
  if (inputs.future_dates.length === 0) {
    return 'The dates after the fitted data could not be worked out, so the rows cannot be built. Upload a file instead.';
  }
  const rows = holdLastRows(inputs);
  const missing = inputs.predictors.filter((name) => rows.some((row) => !isKnown(row[name])));
  if (missing.length > 0) {
    return `No last value is known for ${missing.join(', ')}. Upload a file instead.`;
  }
  return null;
}

/**
 * Chart and table note for a forecast made with predictors held at their last
 * value. ``recordedTo`` is the last date whose values came from the file.
 */
export function heldScenarioNote(lastDate?: string | null, recordedTo?: string | null): string {
  if (recordedTo) {
    return (
      `Scenario: each predictor takes the value the file records through ${recordedTo}, ` +
      'then is held at its last recorded value. ' +
      'This is not a forecast of the predictors themselves.'
    );
  }
  const when = lastDate ? ` (${lastDate})` : '';
  return (
    `Scenario: every predictor is held at its last observed value${when}. ` +
    'This is not a forecast of the predictors themselves.'
  );
}

/**
 * Where the forecast starts against the observed data, or null when it starts
 * after the last observed date. A run that held rows back for testing fits on
 * the training rows only, so its forecast starts at the end of training and
 * its first dates are ones the file has already observed.
 */
export function forecastOverlapNote(
  dates: string[],
  fittedEnd?: string | null,
  observedEnd?: string | null,
): string | null {
  if (!observedEnd || dates.length === 0) return null;
  const first = outputDay(dates[0]);
  const last = outputDay(dates[dates.length - 1]);
  const observed = outputDay(observedEnd);
  if (!first || !last || !observed || first > observed) return null;
  const fitted = fittedEnd ? outputDay(fittedEnd) : null;
  const start = fitted
    ? `This model was fitted on data ending ${fitted}, so the forecast starts after that date, not after the last observed one. `
    : 'The forecast starts at the end of the data this model was fitted on, not after the last observed date. ';
  const overlapEnd = last < observed ? last : observed;
  const overlap =
    `The run held later rows back for testing, so the forecast dates from ${first} to ` +
    `${overlapEnd} already have observed values (the data runs to ${observed}); ` +
    'compare them with the actuals. ';
  const beyond =
    last > observed
      ? `Only the dates after ${observed} go beyond the data.`
      : `No forecast date goes beyond the data; choose a longer horizon to forecast past ${observed}.`;
  return start + overlap + beyond;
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
